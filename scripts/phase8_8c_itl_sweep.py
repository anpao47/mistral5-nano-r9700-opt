#!/usr/bin/env python3
"""Track 8C: Sub-95 ms concurrent ITL scheduler sweep on 2x64K BF16NoIQ1S & stock."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
ITL_PY = "/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_concurrent_itl.py"
BENCH = str(REPO_ROOT / "build-vk/bin/llama-bench")
OUT_DIR = REPO_ROOT / "runs/phase8/track8c"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "itl_sweep.json"

OPT6_DUAL_STOCK = 26.094
OPT6_DUAL_BF16 = 26.574


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def srv_args(mpath: str, target_ms: int, min_chunk: int):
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
        "--prefill-itl-target-ms", str(target_ms), "--prefill-itl-min-chunk", str(min_chunk),
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]


def extract_metrics(d: dict, baseline_dual: float):
    r = d.get("results", d)
    c16 = r.get("concurrent_16k") or {}
    c32 = r.get("concurrent_32k") or {}
    dual = r.get("dual_32k") or {}
    c16_p99 = float(c16["overlap_itl_ms"]["p99"]) if c16.get("overlap_itl_ms") else None
    c32_p99 = float(c32["overlap_itl_ms"]["p99"]) if c32.get("overlap_itl_ms") else None
    c32_p50 = float(c32["overlap_itl_ms"]["p50"]) if c32.get("overlap_itl_ms") else None
    c32_max = float(c32["overlap_itl_ms"]["max"]) if c32.get("overlap_itl_ms") else None
    wall = float(dual["wall_s"]) if "wall_s" in dual else None
    ovhd = round(100.0 * (wall - baseline_dual) / baseline_dual, 2) if wall is not None else None
    s0_tg = (c32.get("slot0_stream") or {}).get("predicted_per_sec")
    s1_pp = (c32.get("slot1_inject") or {}).get("prompt_per_sec")
    return {
        "conc_16k_p99_ms": round(c16_p99, 2) if c16_p99 is not None else None,
        "conc_32k_p99_ms": round(c32_p99, 2) if c32_p99 is not None else None,
        "conc_32k_p50_ms": round(c32_p50, 2) if c32_p50 is not None else None,
        "conc_32k_max_ms": round(c32_max, 2) if c32_max is not None else None,
        "dual_32k_wall_s": round(wall, 3) if wall is not None else None,
        "dual_32k_overhead_pct": ovhd,
        "dual_all_passed": dual.get("all_passed"),
        "s0_tg_tps_c32": s0_tg,
        "s1_pp_tps_c32": s1_pp,
        "passes_target": (c16_p99 is not None and c32_p99 is not None and ovhd is not None
                          and c16_p99 < 95.0 and c32_p99 < 95.0 and ovhd < 3.0
                          and bool(dual.get("all_passed", False))),
    }


def run_point(model_name: str, mpath: str, target_ms: int, min_chunk: int):
    wait_idle()
    base_dual = OPT6_DUAL_BF16 if model_name == "bf16_noiq1s" else OPT6_DUAL_STOCK
    label = f"opt7_{model_name}_t{target_ms}_mc{min_chunk}"
    tmp_json = OUT_DIR / f"tmp_{label}.json"
    log_p = OUT_DIR / f"tmp_{label}.log"
    srv = start_server("vk", srv_args(mpath, target_ms, min_chunk), log_p, port=18080,
                       extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
    try:
        subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", label, "--out-json", str(tmp_json)], check=True)
    finally:
        srv.stop()
        log_p.unlink(missing_ok=True)
    raw = json.loads(tmp_json.read_text())
    tmp_json.unlink(missing_ok=True)
    m = extract_metrics(raw, base_dual)
    rec = {
        "model": model_name,
        "target_ms": target_ms,
        "min_chunk": min_chunk,
        "metrics": m,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
        "raw_keys": list(raw.keys()),
        "raw": raw,
    }
    print(f"[8C {label}] {m} vram={rec['peak_vram_mib']} swap={rec['peak_swap_delta_mib']}", flush=True)
    assert rec["peak_vram_mib"] < 32300.0, f"VRAM ceiling breached: {rec['peak_vram_mib']}"
    return rec


def check_qkv_concat_coverage(n_tok: int):
    wait_idle()
    env = os.environ.copy()
    env["GGML_VK_PERF_LOGGER"] = "1"
    p = subprocess.run([BENCH, "-m", STOCK, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024", "-p", str(n_tok), "-n", "0", "-r", "1"], env=env, capture_output=True, text=True, check=True)
    last = (p.stdout + "\n" + p.stderr).split("Vulkan Timings:")[-1]
    hits = [ln.strip() for ln in last.splitlines() if "FUSED_QKV_CONCAT" in ln or "CONCAT" in ln]
    return {"n_tok": n_tok, "hits": hits}


def main():
    out = {"baselines_opt6": {"dual_32k_stock_s": OPT6_DUAL_STOCK, "dual_32k_bf16_s": OPT6_DUAL_BF16},
           "note": "common/arg.cpp:2627 enforces --prefill-itl-min-chunk >= 64; testing min_chunk=64 across target_ms in {65, 75, 80, 90, 100} first without modifying common/arg.cpp.",
           "bf16_noiq1s": [], "stock": []}

    for tms in (65, 75, 80, 90, 100):
        for mc in (64,):
            out["bf16_noiq1s"].append(run_point("bf16_noiq1s", PROMOTED, tms, mc))
            OUT_JSON.write_text(json.dumps(out, indent=2))

    # Pick passing (or lowest p99 within <3% overhead) top 3 + always (100, 64) anchor for stock.
    cands = sorted(
        out["bf16_noiq1s"],
        key=lambda r: (
            0 if r["metrics"]["passes_target"] else 1,
            max(r["metrics"]["conc_16k_p99_ms"] or 999.0, r["metrics"]["conc_32k_p99_ms"] or 999.0),
            r["metrics"]["dual_32k_wall_s"] or 999.0,
        ),
    )
    stock_pts = []
    for r in cands[:3]:
        pt = (r["target_ms"], r["min_chunk"])
        if pt not in stock_pts:
            stock_pts.append(pt)
    if (100, 64) not in stock_pts:
        stock_pts.append((100, 64))

    for tms, mc in stock_pts:
        out["stock"].append(run_point("stock", STOCK, tms, mc))
        OUT_JSON.write_text(json.dumps(out, indent=2))

    out["winner_bf16"] = {
        "target_ms": cands[0]["target_ms"],
        "min_chunk": cands[0]["min_chunk"],
        "metrics": cands[0]["metrics"],
    }
    if cands[0]["min_chunk"] < 64:
        out["fused_qkv_concat_coverage"] = check_qkv_concat_coverage(cands[0]["min_chunk"])

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n=== Wrote {OUT_JSON} | winner={out['winner_bf16']} ===", flush=True)


if __name__ == "__main__":
    main()
