#!/usr/bin/env python3
"""Phase 1 Step 2A: Collect completely unseen held-out MCT1 routing trace for Nano."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase0_common import REPO_ROOT, start_server

MODEL_MXFP4 = "/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
NEMOCHONK_CPP = Path("/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp/src/models/nemochonk.cpp")


def main():
    snippet = NEMOCHONK_CPP.read_text(errors="replace")[:4500]
    corpus = [
        ("nemochonk_cpp_review", "Analyze this real llama.cpp nemochonk.cpp excerpt and propose how to replace the square 128x128 GDP state padding with a rectangular 128x64 kernel:\n\n```cpp\n" + snippet + "\n```"),
        ("rust_async_deadlock", "A Tokio Rust service deadlocks sporadically when holding a tokio::sync::Mutex guard across an await point while spawning a blocking task. Diagnose the root cause, show the broken pattern, and refactor it cleanly."),
        ("typescript_react_perf", "Optimize a TypeScript React dashboard table rendering 10,000 live-updating WebSocket rows every second without dropping frames. Cover virtualization, memoization, batched state updates, and GC pressure."),
        ("go_grpc_timeout", "Write a Go gRPC client wrapper with context deadline propagation, exponential backoff with jitter, circuit breaker state machine, and Prometheus latency histogram metrics."),
        ("agent_tool_transcript", "Given these tool outputs from a failed CI build:\n[tool:run_tests] FAIL test_kv_ring_wraparound: AssertionError 16 != 0\n[tool:git_diff] - idx = (idx + 1) & (cap - 1)\n+ idx = (idx + 1) % cap\nDraft a concise JSON diagnostic report with root_cause, affected_files, patch_plan, and verification_commands."),
        ("k8s_incident_postmortem", "Write a crisp blameless incident postmortem for a Kubernetes pod OOMKill cascade caused by Linux page cache + mmap growth exceeding cgroup v2 memory.max during a blue/green model rollout."),
        ("postgres_migration", "Write a zero-downtime PostgreSQL migration plan (expand/contract SQL) to split a monolithic jsonb metadata column on a 200M-row table into indexed typed columns without table locking."),
        ("systemd_hardening", "Review and harden a Linux systemd user unit running a local GPU inference HTTP proxy on a Tailscale interface. Include sandboxing directives, resource limits, restart policy, and socket permissions."),
        ("vulkan_coopmat_debug", "Explain how to debug numerical drift in a Vulkan KHR_coopmat FP16->FP32 matrix multiplication shader on RDNA 4 (gfx1201) when subgroup size switches between Wave32 and Wave64."),
        ("finance_accounting_memo", "Reconcile a SaaS startup MRR waterfall (starting MRR $142,000, new $18,400, expansion $9,200, contraction -$4,100, churn -$6,800) and explain gross vs net revenue retention formulas with Python verification."),
    ]

    trace_out = REPO_ROOT / "runs/phase1/nano_trace_heldout.mct1"
    trace_out.parent.mkdir(parents=True, exist_ok=True)
    log_path = REPO_ROOT / "runs/phase1/logs_step2a/heldout_trace.log"
    srv_args = [
        "-m", MODEL_MXFP4,
        "-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-t", "16",
        "-ngl", "999", "-ncmoe", "999",
        "--moe-cache-mib", "20480", "--moe-cache-cpu-share", "0.95",
        "-fa", "on", "-b", "512", "-ub", "512",
    ]
    print("Starting held-out trace server ->", trace_out, flush=True)
    srv = start_server("hip", srv_args, log_path, port=18080,
                       extra_env={"LLAMA_MOE_CACHE_TRACE": str(trace_out)}, wait_timeout=360)
    tot_pp, tot_tg = 0, 0
    try:
        for name, prompt in corpus:
            res = srv.chat([{"role": "user", "content": prompt}], max_tokens=384, temperature=0.0, seed=42, timeout_s=360)
            t = res.get("timings", {})
            pp = t.get("prompt_n", 0) or 0
            tg = t.get("predicted_n", 0) or 0
            tps = t.get("predicted_per_second", 0.0) or 0.0
            tot_pp += pp; tot_tg += tg
            print(" ", name.ljust(24), "pp=", pp, "tg=", tg, "@", round(tps, 1), "t/s", flush=True)
    finally:
        srv.stop()
    sz = trace_out.stat().st_size if trace_out.exists() else 0
    print("Done. total_pp=", tot_pp, "total_tg=", tot_tg, "trace_bytes=", sz,
          "vram=", round(srv.peak_vram_mib, 1), "rss=", round(srv.peak_rss_gib, 2),
          "swap_d=", round(srv.peak_swap_delta_mib, 1), flush=True)


if __name__ == "__main__":
    main()
