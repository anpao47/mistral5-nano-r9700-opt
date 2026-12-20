#!/usr/bin/env python3
"""Track 6E Gate 3: certified suite on promoted BF16NoIQ1S & stock UD-IQ2_XXS."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/harness")
sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BENCH = str(REPO_ROOT / "build-vk/bin/llama-bench")
ITL_PY = "/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_concurrent_itl.py"
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
OUT_DIR = REPO_ROOT / "runs/phase6/track6e"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def bench_model(tag: str, mpath: str) -> dict:
    res = {}
    for d in (0, 8192):
        for flag_p, flag_n, key in [
            ("512", "0", f"d{d}_pp512"),
            ("1024", "0", f"d{d}_pp1024"),
            ("2048", "0", f"d{d}_pp2048"),
            ("0", "128", f"d{d}_tg128"),
        ]:
            wait_idle()
            cmd = [BENCH, "-m", mpath, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-r", "5", "-o", "json"]
            if flag_p != "0":
                cmd += ["-b", "1024", "-ub", "1024", "-p", flag_p, "-n", "0"]
            else:
                cmd += ["-p", "0", "-n", flag_n]
            if d > 0:
                cmd += ["-d", str(d)]
            p = subprocess.run(cmd, capture_output=True, text=True, check=True)
            rows = json.loads(p.stdout)
            res[key] = round(float(rows[0]["avg_ts"]), 2)
    print(f"  [bench {tag}] {res}", flush=True)
    return res


def srv_2x64_args(mpath: str, min_chunk: int = 64) -> list[str]:
    return [
        "-m", mpath, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0", "--slot-prompt-similarity", "0.50",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--spec-draft-longctx-pos", "24576", "--spec-draft-longctx-n", "2",
        "--spec-draft-batch-slots", "1", "--spec-draft-batch-n", "2",
        "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "28",
        "--prefill-itl-target-ms", "100", "--prefill-itl-min-chunk", str(min_chunk),
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]


def stamp_telem(jpath: Path, srv):
    d = json.loads(jpath.read_text())
    d["server_telemetry"] = {
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_rss_gib": round(srv.peak_rss_gib, 2),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
    }
    jpath.write_text(json.dumps(d, indent=2) + "\n")


def run_canon5(tag: str, mpath: str) -> dict:
    wait_idle()
    args = [
        "-m", mpath, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
    ]
    srv = start_server("vk", args, OUT_DIR / f"g3_c5_{tag}.log", port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=240)
    tgs = []; tot_dn = tot_da = 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in PROMPTS:
            res = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=240)
            tim = res.get("timings", {})
            tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
            tot_dn += int(tim.get("draft_n", 0) or 0)
            tot_da += int(tim.get("draft_n_accepted", 0) or 0)
    finally:
        srv.stop()
    rec = {
        "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
        "per_prompt_tps": [round(x, 2) for x in tgs],
        "acc_rate": round(tot_da / tot_dn, 4) if tot_dn else None,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
    }
    print(f"  [canon5 {tag}] {rec}", flush=True)
    return rec


print("=== [1/4] llama-bench r=5 (d=0, d=8192) ===", flush=True)
bench_out = {
    "stock_ud_iq2xxs": bench_model("stock", STOCK),
    "bf16_noiq1s": bench_model("promoted", PROMOTED),
}
(OUT_DIR / "gate3_llama_bench.json").write_text(json.dumps(bench_out, indent=2) + "\n")

print("=== [2/4] canon5 warm MTP (dmax=2, -np 1) ===", flush=True)
c5_out = {
    "stock_ud_iq2xxs": run_canon5("stock", STOCK),
    "bf16_noiq1s": run_canon5("promoted", PROMOTED),
}
(OUT_DIR / "gate3_canon5.json").write_text(json.dumps(c5_out, indent=2) + "\n")

print("=== [3/4] Stock 2x64K (mc=64: itl, ces, hermes, q10; mc=128: itl) ===", flush=True)
wait_idle()
srv = start_server("vk", srv_2x64_args(STOCK, 64), OUT_DIR / "g3_stock_mc64.log", port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
try:
    for suite, fname in [("itl", "gate3_stock_mc64_itl.json"), ("ces", "gate3_stock_ces.json"), ("hermes", "gate3_stock_hermes.json"), ("q10", "gate3_stock_q10.json")]:
        p = OUT_DIR / fname
        if suite == "itl":
            subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", "opt5_stock_mc64", "--out-json", str(p)], check=True)
        else:
            subprocess.run([sys.executable, WRAPPER, "--suite", suite, "--port", "18080", "--label", "opt5_stock_mc64", "--out-json", str(p)], check=True)
        stamp_telem(p, srv)
finally:
    srv.stop()

wait_idle()
srv = start_server("vk", srv_2x64_args(STOCK, 128), OUT_DIR / "g3_stock_mc128.log", port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
try:
    p = OUT_DIR / "gate3_stock_mc128_itl.json"
    subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", "opt5_stock_mc128", "--out-json", str(p)], check=True)
    stamp_telem(p, srv)
finally:
    srv.stop()

print("=== [4/4] Promoted BF16NoIQ1S 2x64K (mc=64: ces, hermes; mc=128: itl) ===", flush=True)
wait_idle()
srv = start_server("vk", srv_2x64_args(PROMOTED, 64), OUT_DIR / "g3_promoted_mc64.log", port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
try:
    for suite, fname in [("ces", "gate3_promoted_ces.json"), ("hermes", "gate3_promoted_hermes.json")]:
        p = OUT_DIR / fname
        subprocess.run([sys.executable, WRAPPER, "--suite", suite, "--port", "18080", "--label", "opt5_promoted_mc64", "--out-json", str(p)], check=True)
        stamp_telem(p, srv)
finally:
    srv.stop()

wait_idle()
srv = start_server("vk", srv_2x64_args(PROMOTED, 128), OUT_DIR / "g3_promoted_mc128.log", port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
try:
    p = OUT_DIR / "gate3_promoted_mc128_itl.json"
    subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", "opt5_promoted_mc128", "--out-json", str(p)], check=True)
    stamp_telem(p, srv)
finally:
    srv.stop()

print("GATE 3 COMPLETE", flush=True)
