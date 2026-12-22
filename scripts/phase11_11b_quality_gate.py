#!/usr/bin/env python3
"""Track 11B-1 hard quality gate: held-out PPL <= 5.67, MTP acc >= 0.675, qwen4_q10 == 10/10, 2x64K <= 32,300 MiB."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

CAND = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S-SparseW2-11B.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
PPL_BIN = str(REPO_ROOT / "build-vk/bin/llama-perplexity")
BENCH_BIN = str(REPO_ROOT / "build-vk/bin/llama-bench")
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
EVAL_TXT = "/tmp/phase6_6d_heldout_eval.txt"
OUT_JSON = REPO_ROOT / "runs/phase11/track11b/11b1_quality_gate.json"
KILL = "GGML_VK_DISABLE_SPARSE_W2"


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return v
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def run_ppl(tag, disable=False):
    wait_idle()
    env = os.environ.copy()
    if disable:
        env[KILL] = "1"
    else:
        env.pop(KILL, None)
    cmd = [PPL_BIN, "-m", CAND, "-ngl", "99", "-dev", "Vulkan1", "-fa", "on",
           "-c", "512", "--chunks", "25", "-f", EVAL_TXT]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    txt = p.stdout + "\n" + p.stderr
    if p.returncode != 0:
        raise RuntimeError(f"PPL {tag} failed: {txt[-1200:]}")
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    assert m, f"PPL parse failed for {tag}: {txt[-600:]}"
    rec = {"ppl": float(m.group(1)), "se": float(m.group(2)), "idle_after_mib": round(wait_idle() / 1048576.0, 1)}
    print(f"[PPL {tag}] {rec}", flush=True)
    return rec


def run_server_check(tag, disable=False, ctx=16384, np=1, dmax=2, do_q10=False):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable:
        env[KILL] = "1"
    args = [
        "-m", CAND, "--device", "Vulkan1", "-ngl", "999",
        "-c", str(ctx), "-np", str(np), "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling",
    ]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp",
                 "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p11b_{tag}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    rec = {}
    texts = {}
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        tgs, dn, da = [], 0, 0
        for pn, msgs in PROMPTS:
            r = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts[pn] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
            tim = r.get("timings", {}) or {}
            tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
            dn += int(tim.get("draft_n", 0) or 0)
            da += int(tim.get("draft_n_accepted", 0) or 0)
        rec["mean_tg_tps"] = round(sum(tgs) / len(tgs), 2)
        rec["per_prompt_tps"] = [round(x, 2) for x in tgs]
        rec["acc_rate"] = round(da / dn, 4) if dn else None
        rec["draft_n"] = dn
        rec["draft_acc"] = da
        if do_q10:
            qout = REPO_ROOT / "runs/phase11/track11b/11b1_qwen4_q10.json"
            subprocess.run([sys.executable, WRAPPER, "--suite", "q10", "--port", "18080", "--label", "11b1_cand", "--out-json", str(qout)], check=True)
            qd = json.loads(qout.read_text())
            rec["qwen4_q10"] = f"{qd.get('passed')}/{qd.get('total')}"
    finally:
        srv.stop()
    lp.unlink(missing_ok=True)
    rec["peak_vram_mib"] = round(srv.peak_vram_mib, 1)
    rec["peak_swap_delta_mib"] = round(srv.peak_swap_delta_mib, 1)
    rec["idle_after_mib"] = round(wait_idle() / 1048576.0, 1)
    print(f"[{tag}] {rec}", flush=True)
    return rec, texts


def main():
    res = {"candidate": CAND, "plan": "24 IQ2_S + 4 IQ3_XXS (blk.3,4,5,7), +-1e-7f dither, col_norm2 imatrix", "baseline_bf16": {"ppl": 5.6578, "acc_rate": 0.6782, "canon5_d2_tps": 186.46}}
    # 1. Held-out PPL FIRST (fast fail!)
    res["ppl_sparse"] = run_ppl("sparse_on", False)
    if res["ppl_sparse"]["ppl"] > 5.70:
        res["quality_gate_passed"] = False
        res["reason"] = f"PPL {res['ppl_sparse']['ppl']} > 5.70 (target <= 5.67)"
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
        print(f"QUALITY GATE FAILED EARLY: {res['reason']}", flush=True)
        return

    # 2. canon5 d2 + qwen4_q10 + parity vs dense + d0 + 2x64K VRAM
    res["canon5_d2_sparse"], t_on = run_server_check("d2_sparse", False, 16384, 1, 2, do_q10=True)
    res["canon5_d2_dense"], t_off = run_server_check("d2_dense", True, 16384, 1, 2, do_q10=False)
    res["parity_d2"] = f"{sum(1 for p,_ in PROMPTS if t_on[p]==t_off[p])}/5"
    res["canon5_d0_sparse"], _ = run_server_check("d0_sparse", False, 16384, 1, 0, do_q10=False)
    res["vram_2x64k"], _ = run_server_check("2x64k", False, 131072, 2, 2, do_q10=False)

    ppl_ok = res["ppl_sparse"]["ppl"] <= 5.67
    acc_ok = (res["canon5_d2_sparse"]["acc_rate"] or 0.0) >= 0.675
    q10_ok = res["canon5_d2_sparse"].get("qwen4_q10") == "10/10"
    vram_ok = res["vram_2x64k"]["peak_vram_mib"] <= 32300.0 and res["vram_2x64k"]["peak_swap_delta_mib"] == 0.0
    res["gates"] = {"ppl<=5.67": ppl_ok, "acc>=0.675": acc_ok, "qwen4_q10==10/10": q10_ok, "vram<=32300": vram_ok}
    res["quality_gate_passed"] = ppl_ok and acc_ok and q10_ok and vram_ok
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print("RESULT:", json.dumps(res["gates"]), "passed=", res["quality_gate_passed"], flush=True)


if __name__ == "__main__":
    main()
