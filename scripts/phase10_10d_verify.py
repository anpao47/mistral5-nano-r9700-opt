#!/usr/bin/env python3
"""Track 10D verification: PPL, kill-switch parity, perf logger, llama-bench prefill, warm ABBA, 2x64K VRAM, qwen4_q10."""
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

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
BF16 = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
SPARSE = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S-SparseW2.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
PPL_BIN = str(REPO_ROOT / "build-vk/bin/llama-perplexity")
BENCH_BIN = str(REPO_ROOT / "build-vk/bin/llama-bench")
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
EVAL_TXT = "/tmp/phase6_6d_heldout_eval.txt"
OUT_JSON = REPO_ROOT / "runs/phase10/track10d/10d_verify.json"
KILL = "GGML_VK_DISABLE_SPARSE_W2"


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return v
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def server_args(model_path, dmax, ctx=16384, np=1):
    args = [
        "-m", model_path, "--device", "Vulkan1", "-ngl", "999",
        "-c", str(ctx), "-np", str(np), "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling",
    ]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp",
                 "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    return args


def run_ppl(model_path, tag):
    wait_idle()
    cmd = [PPL_BIN, "-m", model_path, "-ngl", "99", "-dev", "Vulkan1", "-fa", "on",
           "-c", "512", "--chunks", "25", "-f", EVAL_TXT]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    txt = p.stdout + "\n" + p.stderr
    if p.returncode != 0:
        raise RuntimeError(f"PPL {tag} failed: {txt[-800:]}")
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    assert m, f"PPL parse failed for {tag}: {txt[-600:]}"
    rec = {"ppl": float(m.group(1)), "se": float(m.group(2)), "idle_after_mib": round(wait_idle() / 1048576.0, 1)}
    print(f"[PPL {tag}] {rec}", flush=True)
    return rec


def run_bench(model_path, tag, disable_sparse=False):
    wait_idle()
    env = os.environ.copy()
    if disable_sparse:
        env[KILL] = "1"
    else:
        env.pop(KILL, None)
    cmd = [BENCH_BIN, "-m", model_path, "--device", "Vulkan1", "-ngl", "999",
           "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "1024", "-ub", "1024",
           "-p", "512,1024,2048", "-n", "128", "-r", "3", "-o", "json"]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise RuntimeError(f"bench {tag} failed: {p.stderr[-800:]}")
    rows = json.loads(p.stdout)
    out = {}
    for r in rows:
        k = f"pp{r['n_prompt']}" if r["n_prompt"] > 0 else f"tg{r['n_gen']}"
        out[k] = round(float(r["avg_ts"]), 2)
    print(f"[BENCH {tag}] {out}", flush=True)
    return out


def run_canon5(model_path, dmax, disable_sparse, tag, max_tokens=512, perf=False, prompts=None):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable_sparse:
        env[KILL] = "1"
    if perf:
        env["GGML_VK_PERF_LOGGER"] = "1"
    log_p = Path(f"/tmp/phase10_10d_{tag}.log")
    log_p.unlink(missing_ok=True)
    srv = start_server("vk", server_args(model_path, dmax), log_p, port=18080, extra_env=env, wait_timeout=240)
    tgs, texts, dn, da = [], {}, 0, 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in (prompts if prompts is not None else PROMPTS):
            r = srv.chat(msgs, max_tokens=max_tokens, temperature=0.0, seed=42, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts[pname] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
            tim = r.get("timings", {}) or {}
            tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
            dn += int(tim.get("draft_n", 0) or 0)
            da += int(tim.get("draft_n_accepted", 0) or 0)
    finally:
        srv.stop()
    log_txt = log_p.read_text(errors="replace") if log_p.exists() else ""
    log_p.unlink(missing_ok=True)
    rec = {
        "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
        "per_prompt_tps": [round(x, 2) for x in tgs],
        "draft_n": dn,
        "draft_acc": da,
        "acc_rate": round(da / dn, 4) if dn else 0.0,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
        "idle_after_mib": round(wait_idle() / 1048576.0, 1),
    }
    print(f"[c5 {tag}] {rec}", flush=True)
    return rec, texts, log_txt


def parse_moe_down_us(txt):
    groups = {}
    for ln in txt.splitlines():
        if "MOE_DOWN_SUM" in ln:
            s = ln.strip()
            m = re.search(r"batch=(\d+):\s*(\d+)\s*x\s*([0-9.]+)\s*us\s*=\s*([0-9.]+)\s*us", s)
            if m:
                b = f"batch={m.group(1)}"
                groups.setdefault(b, []).append(float(m.group(4)))
    return {k: {"n": len(v), "mean_total_us": round(sum(v)/len(v), 2)} for k, v in groups.items()}


def run_2x64k_vram(model_path, tag):
    wait_idle()
    log_p = Path(f"/tmp/phase10_10d_vram_{tag}.log")
    log_p.unlink(missing_ok=True)
    args = server_args(model_path, 2, ctx=131072, np=2) + ["--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32"]
    srv = start_server("vk", args, log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=240)
    try:
        r = srv.chat([{"role": "user", "content": "Reply OK."}], max_tokens=32, temperature=0.0, seed=42, timeout_s=120)
        ok = bool(r["choices"][0]["message"].get("content") or r["choices"][0]["message"].get("reasoning_content"))
    finally:
        srv.stop()
        log_p.unlink(missing_ok=True)
    rec = {
        "ok": ok,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
        "under_32300": srv.peak_vram_mib < 32300.0,
        "idle_after_mib": round(wait_idle() / 1048576.0, 1),
    }
    print(f"[VRAM 2x64K {tag}] {rec}", flush=True)
    return rec


def run_q10(model_path, tag):
    wait_idle()
    log_p = Path(f"/tmp/phase10_10d_q10_{tag}.log")
    out_p = Path(f"/tmp/phase10_10d_q10_{tag}.json")
    log_p.unlink(missing_ok=True)
    out_p.unlink(missing_ok=True)
    srv = start_server("vk", server_args(model_path, 2, ctx=32768, np=1), log_p, port=18080,
                       extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=240)
    try:
        p = subprocess.run([sys.executable, WRAPPER, "--suite", "q10", "--port", "18080", "--label", tag, "--out-json", str(out_p)],
                           capture_output=True, text=True, timeout=600)
        if p.returncode != 0:
            raise RuntimeError(f"q10 failed: {p.stdout}\n{p.stderr}")
        last = p.stdout.strip().splitlines()[-1]
        print(f"[Q10 {tag}] {last}", flush=True)
        d = json.loads(out_p.read_text())
    finally:
        srv.stop()
        log_p.unlink(missing_ok=True)
        out_p.unlink(missing_ok=True)
    return {"summary": d.get("summary") or last, "passed": d.get("passed"), "total": d.get("total")}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}

    if mode in ("all", "ppl"):
        res["ppl_sparse"] = run_ppl(SPARSE, "sparse_w2")
        res["ppl_bf16_baseline_ref"] = 5.6578
        res["ppl_delta_vs_bf16"] = round(res["ppl_sparse"]["ppl"] - 5.6578, 4)

    if mode in ("all", "perf"):
        r_on, _, txt_on = run_canon5(SPARSE, 2, False, "perf_sparse_on", max_tokens=64, perf=True, prompts=PROMPTS[:1])
        r_off, _, txt_off = run_canon5(SPARSE, 2, True, "perf_sparse_off", max_tokens=64, perf=True, prompts=PROMPTS[:1])
        res["perf_moe_down"] = {
            "sparse_on": parse_moe_down_us(txt_on),
            "sparse_off": parse_moe_down_us(txt_off),
            "sample_on": [ln.strip() for ln in txt_on.splitlines() if "MOE_DOWN_SUM" in ln][-10:],
        }
        print("[PERF MOE_DOWN]", json.dumps(res["perf_moe_down"], indent=2), flush=True)

    if mode in ("all", "bench"):
        res["bench_sparse_on"] = run_bench(SPARSE, "sparse_on", False)
        res["bench_sparse_off"] = run_bench(SPARSE, "sparse_off", True)
        res["bench_bf16"] = run_bench(BF16, "bf16", False)

    if mode in ("all", "abba"):
        for dmax in [0, 2]:
            key = f"sparse_d{dmax}"
            r_a1, t_a1, _ = run_canon5(SPARSE, dmax, True,  f"{key}_off1")
            r_b1, t_b1, _ = run_canon5(SPARSE, dmax, False, f"{key}_on1")
            r_b2, t_b2, _ = run_canon5(SPARSE, dmax, False, f"{key}_on2")
            r_a2, t_a2, _ = run_canon5(SPARSE, dmax, True,  f"{key}_off2")
            ex = sum(1 for p, _ in PROMPTS if t_a1[p] == t_b1[p])
            off_m = round((r_a1["mean_tg_tps"] + r_a2["mean_tg_tps"]) / 2.0, 2)
            on_m  = round((r_b1["mean_tg_tps"] + r_b2["mean_tg_tps"]) / 2.0, 2)
            res[f"abba_{key}"] = {
                "off_mean": off_m, "on_mean": on_m,
                "delta_pct": round((on_m / off_m - 1.0) * 100.0, 2),
                "parity_vs_off": f"{ex}/5",
                "off": [r_a1, r_a2], "on": [r_b1, r_b2],
            }
            print(f"[ABBA {key}] OFF={off_m} ON={on_m} ({(on_m/off_m-1)*100:+.2f}%) parity={ex}/5", flush=True)

    if mode in ("all", "vram"):
        res["vram_2x64k_sparse"] = run_2x64k_vram(SPARSE, "sparse_w2")
        res["vram_2x64k_bf16"] = run_2x64k_vram(BF16, "bf16")

    if mode in ("all", "q10"):
        res["q10_sparse"] = run_q10(SPARSE, "sparse_w2")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(f"WROTE {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
