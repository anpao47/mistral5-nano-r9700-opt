#!/usr/bin/env python3
"""Track 8C-2: Targeted sub-64 min_chunk test (32, 48) for sub-95 ms concurrent ITL."""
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
        "passes_target": (
            c16_p99 is not None and c32_p99 is not None and ovhd is not None and s1_pp is not None
            and c16_p99 < 95.0 and c32_p99 < 95.0 and ovhd < 3.0 and s1_pp >= 1000.0
            and bool(dual.get("all_passed", False))
        ),
    }


def run_point(model_name: str, mpath: str, target_ms: int, min_chunk: int):
    wait_idle()
    base_dual = OPT6_DUAL_BF16 if model_name == "bf16_noiq1s" else OPT6_DUAL_STOCK
    label = f"opt7_sub64_{model_name}_t{target_ms}_mc{min_chunk}"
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
        "raw": raw,
    }
    print(f"[8C-2 {label}] {m} vram={rec['peak_vram_mib']} swap={rec['peak_swap_delta_mib']}", flush=True)
    assert rec["peak_vram_mib"] < 32300.0, f"VRAM ceiling breached: {rec['peak_vram_mib']}"
    assert rec["peak_swap_delta_mib"] == 0.0, f"Swap used: {rec['peak_swap_delta_mib']}"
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
    out = json.loads(OUT_JSON.read_text())
    out["sub64_bf16"] = []
    out["sub64_stock"] = []

    for tms, mc in [(80, 48), (90, 48), (80, 32), (90, 32)]:
        out["sub64_bf16"].append(run_point("bf16_noiq1s", PROMOTED, tms, mc))
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    passing = [r for r in out["sub64_bf16"] if r["metrics"]["passes_target"]]
    if passing:
        passing.sort(key=lambda r: (
            max(r["metrics"]["conc_16k_p99_ms"], r["metrics"]["conc_32k_p99_ms"]),
            r["metrics"]["dual_32k_wall_s"],
        ))
        best = passing[0]
        btms, bmc = best["target_ms"], best["min_chunk"]
        srec = run_point("stock", STOCK, btms, bmc)
        out["sub64_stock"].append(srec)
        out["fused_qkv_concat_coverage_sub64"] = check_qkv_concat_coverage(bmc)
        stock_ok = srec["metrics"]["passes_target"]
        out["sub64_decision"] = {
            "keep_8c1": bool(stock_ok),
            "winner_target_ms": btms if stock_ok else 100,
            "winner_min_chunk": bmc if stock_ok else 64,
            "bf16_metrics": best["metrics"],
            "stock_metrics": srec["metrics"],
        }
    else:
        out["sub64_decision"] = {
            "keep_8c1": False,
            "winner_target_ms": 100,
            "winner_min_chunk": 64,
            "reason": "no sub-64 point passed all criteria on BF16NoIQ1S",
        }

    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== 8C-2 DECISION:", out["sub64_decision"], "===", flush=True)


if __name__ == "__main__":
    main()
