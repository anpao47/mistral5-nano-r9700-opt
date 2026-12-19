#!/usr/bin/env python3
"""Phase 0 Gate 2: Collect diverse multi-domain MCT1 routing trace for Nano."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase0_common import REPO_ROOT, start_server

MODEL_MXFP4 = "/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"

CORPUS = [
    ("python_algo", "Write a clean Python 3 implementation of Dijkstra shortest path with heapq, path reconstruction, and edge-case tests."),
    ("cpp_hip", "Explain how to optimize a Wave32 RDNA4 HIP kernel for matrix-vector multiply with 4-bit MXFP4 weights and shared-memory reduction. Include a complete kernel snippet."),
    ("bash_ops", "Write a bash script that safely rotates systemd service logs, monitors GPU VRAM via sysfs, and sends an alert if swap delta exceeds 0 MiB."),
    ("json_tools", "Output a JSON OpenAI tool-call schema for 5 repository management tools (search_code, read_file, apply_patch, run_tests, git_diff) with detailed parameter descriptions."),
    ("arch_design", "Design a heterogeneous MoE inference runtime splitting hot experts into 32 GiB GDDR6 and cold experts into 64 GiB DDR5 over PCIe 5.0 x16. Cover DMA overlap, cache eviction, and NUMA/CCD thread binding."),
    ("bug_analysis", "A multi-threaded C++ ring buffer drops events under load despite using std::atomic. Walk through relaxed vs acquire/release memory ordering on x86-64 vs ARM64, false sharing on 64-byte cache lines, and ABA hazards."),
    ("sql_analytics", "Write PostgreSQL queries using CTEs and window functions to compute 7-day rolling retention, p50/p95/p99 latency by tenant, and anomaly detection over a 10M-row events table."),
    ("prose_summary", "Write a clear, structured technical memo comparing linear attention (Gated DeltaProduct with Householder reflections) against sparse full attention with learned top-k indexers at 1M context length."),
    ("long_code_gen", "Write a complete, well-commented Python module implementing an LRU cache with TTL, size limits, thread safety, hit/miss telemetry, and unittest tests covering concurrency and expiration."),
    ("math_reasoning", "Solve carefully step by step: (1) How many trailing zeros are in 2026!? (2) Prove that sqrt(2) + sqrt(3) is irrational. (3) Compute the eigenvalues of [[4, 1], [2, 3]]."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fa", default="off")
    ap.add_argument("--ub", default="512")
    ap.add_argument("--trace-out", type=Path, default=REPO_ROOT / "runs/phase0/nano_trace.mct1")
    ap.add_argument("--max-tokens", type=int, default=384)
    args = ap.parse_args()

    args.trace_out.parent.mkdir(parents=True, exist_ok=True)
    log_path = REPO_ROOT / "runs/phase0/logs_gate2/trace_server.log"
    srv_args = [
        "-m", MODEL_MXFP4,
        "-c", "16384",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none",
        "--jinja",
        "-t", "16",
        "-ngl", "999", "-ncmoe", "999",
        "--moe-cache-mib", "20480", "--moe-cache-cpu-share", "0.95",
        "-fa", args.fa,
        "-b", "512", "-ub", str(args.ub),
    ]
    print(f"Starting trace server -> {args.trace_out} (fa={args.fa}, ub={args.ub})", flush=True)
    srv = start_server("hip", srv_args, log_path, port=18080,
                       extra_env={"LLAMA_MOE_CACHE_TRACE": str(args.trace_out)}, wait_timeout=360)
    tot_pp = 0
    tot_tg = 0
    try:
        for name, prompt in CORPUS:
            print(f"  -> {name} ...", flush=True)
            res = srv.chat(
                [{"role": "user", "content": prompt}],
                max_tokens=args.max_tokens,
                temperature=0.0,
                seed=42,
                timeout_s=360,
            )
            t = res.get("timings", {})
            tot_pp += t.get("prompt_n", 0)
            tot_tg += t.get("predicted_n", 0)
            print(f"     pp={t.get('prompt_n',0)} tg={t.get('predicted_n',0)}@{t.get('predicted_per_second',0):.1f}t/s", flush=True)
    finally:
        srv.stop()
    sz = args.trace_out.stat().st_size if args.trace_out.exists() else 0
    print(f"Done. total_pp={tot_pp}, total_tg={tot_tg}, trace_bytes={sz}, peak_vram={srv.peak_vram_mib:.1f} MiB, peak_rss={srv.peak_rss_gib:.2f} GiB, swap_d={srv.peak_swap_delta_mib:.1f} MiB")


if __name__ == "__main__":
    main()
