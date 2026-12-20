#!/usr/bin/env python3
"""Track 5C-1 (HC_WRITE_MIX_READ_RMS_NORM): warm ABBA llama-bench + canon5 MTP + 5/5 parity."""
import json, os, re, subprocess, sys
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

MODEL = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BENCH = str(REPO_ROOT / "build-vk/bin/llama-bench")
OUT_DIR = REPO_ROOT / "runs/phase5/track5c"
OUT_DIR.mkdir(parents=True, exist_ok=True)

import time
def check_idle():
    for _ in range(40):
        vram = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if vram < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {vram} bytes")

def run_bench(tag, disable=False):
    check_idle()
    env = os.environ.copy()
    if disable:
        env["GGML_VK_DISABLE_HC_CHAIN"] = "1"
    else:
        env.pop("GGML_VK_DISABLE_HC_CHAIN", None)
    cmd = [BENCH, "-m", MODEL, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1",
           "-p", "1024,2048", "-n", "128", "-r", "3", "-o", "json"]
    # Run pp1024, pp2048, tg128 cleanly
    res = {}
    for flag, val, key in [("-p", "1024", "pp1024"), ("-p", "2048", "pp2048"), ("-n", "128", "tg128")]:
        c = [BENCH, "-m", MODEL, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-r", "3", "-o", "json"]
        if key.startswith("pp"):
            c += ["-b", "1024", "-ub", "1024", "-p", val, "-n", "0"]
        else:
            c += ["-p", "0", "-n", val]
        p = subprocess.run(c, env=env, capture_output=True, text=True, check=True)
        rows = json.loads(p.stdout)
        res[key] = round(float(rows[0]["avg_ts"]), 2)
    print(f"  [bench {tag}] pp1024={res['pp1024']:.2f}  pp2048={res['pp2048']:.2f}  tg128={res['tg128']:.2f}", flush=True)
    return res

def run_canon5(tag, disable=False, return_texts=False):
    check_idle()
    log_path = OUT_DIR / f"5c1_{tag}.log"
    extra_env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable:
        extra_env["GGML_VK_DISABLE_HC_CHAIN"] = "1"
    args = [
        "-m", MODEL, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "512", "-ub", "512",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
    ]
    srv = start_server("vk", args, log_path, port=18080, extra_env=extra_env, wait_timeout=240)
    rec = {"tag": tag, "disable": disable, "prompts": {}}
    texts = {}
    tgs = []
    tot_dn = tot_da = tot_pred = 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=32, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in PROMPTS:
            res = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=240)
            tim = res.get("timings", {})
            msg = res["choices"][0]["message"]
            txt = (msg.get("reasoning_content") or "") + "\n<<CONTENT>>\n" + (msg.get("content") or "")
            texts[pname] = txt
            tg = float(tim.get("predicted_per_second", 0.0) or 0.0)
            dn = int(tim.get("draft_n", 0) or 0)
            da = int(tim.get("draft_n_accepted", 0) or 0)
            pn = int(tim.get("predicted_n", 0) or 0)
            tot_dn += dn; tot_da += da; tot_pred += pn
            tgs.append(tg)
            rec["prompts"][pname] = {"pred_n": pn, "tg_tps": round(tg, 2), "draft_acc": da, "draft_n": dn}
    finally:
        srv.stop()
    rec['mean_tg_tps'] = round(sum(tgs) / len(tgs), 2)
    rec['acc_rate'] = round(tot_da / tot_dn, 4) if tot_dn else None
    rec["total_pred_n"] = tot_pred
    rec['peak_vram_mib'] = round(srv.peak_vram_mib, 1)
    rec['peak_swap_delta_mib'] = round(srv.peak_swap_delta_mib, 1)
    print(f"  [canon5 {tag}] mean_tg={rec['mean_tg_tps']:.2f} t/s  acc={rec['acc_rate']}  vram={rec['peak_vram_mib']} MiB  swap_d={rec['peak_swap_delta_mib']}", flush=True)
    return (rec, texts) if return_texts else rec

print("=== 5C-1 llama-bench warm ABBA ===", flush=True)
ba1 = run_bench("A1_OFF", True)
bb1 = run_bench("B1_ON", False)
bb2 = run_bench("B2_ON", False)
ba2 = run_bench("A2_OFF", True)
bench_summary = {}
for k in ("pp1024", "pp2048", "tg128"):
    off = round((ba1[k] + ba2[k]) / 2.0, 2)
    on = round((bb1[k] + bb2[k]) / 2.0, 2)
    bench_summary[k] = {"off": off, "on": on, "delta_pct": round(100.0 * (on - off) / off, 2)}
    print(f"  => {k}: OFF={off:.2f}  ON={on:.2f}  delta={bench_summary[k]['delta_pct']:+.2f}%", flush=True)
(OUT_DIR / "5c1_bench_abba.json").write_text(json.dumps({"summary": bench_summary, "runs": {"A1_OFF": ba1, "B1_ON": bb1, "B2_ON": bb2, "A2_OFF": ba2}}, indent=2) + "\n")

print("\n=== 5C-1 canon5 warm ABBA + parity ===", flush=True)
ca1, ta1 = run_canon5("A1_OFF", True, True)
cb1, tb1 = run_canon5("B1_ON", False, True)
cb2 = run_canon5("B2_ON", False)
ca2 = run_canon5("A2_OFF", True)
off_c = round((ca1["mean_tg_tps"] + ca2["mean_tg_tps"]) / 2.0, 2)
on_c = round((cb1["mean_tg_tps"] + cb2["mean_tg_tps"]) / 2.0, 2)
exact = {p: (ta1[p] == tb1[p]) for p, _ in PROMPTS}
exact_n = sum(exact.values())
canon_out = {
    "off_mean_tg_tps": off_c,
    "on_mean_tg_tps": on_c,
    "delta_tps": round(on_c - off_c, 2),
    "delta_pct": round(100.0 * (on_c - off_c) / off_c, 2),
    "parity_exact_n": exact_n,
    "parity_total": len(PROMPTS),
    "parity_by_prompt": exact,
    "runs": {"A1_OFF": ca1, "B1_ON": cb1, "B2_ON": cb2, "A2_OFF": ca2},
}
(OUT_DIR / "5c1_canon5_abba.json").write_text(json.dumps(canon_out, indent=2) + "\n")
print(f"  => canon5: OFF={off_c:.2f}  ON={on_c:.2f}  delta={canon_out['delta_pct']:+.2f}%  parity={exact_n}/{len(PROMPTS)} {exact}", flush=True)
