#!/usr/bin/env python3
"""Phase 1 Step 2B: Long-context (~29K & ~58K) needle & #35129 check on HIP MXFP4 and Vulkan1 UD-IQ2_XXS."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase0_common import REPO_ROOT, start_server

MODEL_MXFP4 = "/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
MODEL_IQ2 = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"


def make_prompt(n_lines: int, needle_code: str) -> str:
    # ~20 tokens per line -> ~1450 lines ~ 29K tok, ~2900 lines ~ 58K tok
    lines = [
        f"Log entry {i:05d}: subsystem=scheduler status=ok latency_ms={(i*7)%97} worker={i%16}."
        for i in range(n_lines)
    ]
    mid = n_lines // 2
    lines.insert(mid, f"CRITICAL SECRET CODE: {needle_code}. Remember this exact code.")
    return "\n".join(lines) + "\n\nWhat is the exact CRITICAL SECRET CODE mentioned above? Reply with ONLY the code."


def run_cfg(label: str, backend: str, srv_args: list[str], cases):
    print("\n=== Step 2B:", label, "(", backend, ") ===", flush=True)
    log_path = REPO_ROOT / "runs/phase1/logs_step2b" / (label + ".log")
    srv = start_server(backend, srv_args, log_path, port=18080, wait_timeout=360)
    out = {"label": label, "backend": backend, "cases": {}}
    try:
        for cname, n_lines, code in cases:
            print("  -> case", cname, "n_lines=", n_lines, flush=True)
            prompt = make_prompt(n_lines, code)
            r = srv.chat([{"role": "user", "content": prompt}], max_tokens=256, temperature=0.0, seed=42, timeout_s=600)
            msg = r["choices"][0]["message"]
            tim = r.get("timings", {})
            content = msg.get("content") or ""
            ok = code in content
            out["cases"][cname] = {
                "prompt_n": tim.get("prompt_n"),
                "pp_tps": round(tim.get("prompt_per_second", 0.0) or 0.0, 2),
                "pred_n": tim.get("predicted_n"),
                "tg_tps": round(tim.get("predicted_per_second", 0.0) or 0.0, 2),
                "needle_expected": code,
                "needle_ok": ok,
                "content": content[:200],
                "reasoning_prefix": (msg.get("reasoning_content") or "")[:200],
                "wall_s": r.get("_wall_s"),
            }
            print("     prompt_n=", out["cases"][cname]["prompt_n"],
                  "pp=", out["cases"][cname]["pp_tps"], "t/s",
                  "tg=", out["cases"][cname]["tg_tps"], "t/s",
                  "needle_ok=", ok, "content=", repr(content[:80]), flush=True)
    finally:
        srv.stop()
    out["peak_vram_mib"] = round(srv.peak_vram_mib, 1)
    out["peak_rss_gib"] = round(srv.peak_rss_gib, 2)
    out["peak_swap_delta_mib"] = round(srv.peak_swap_delta_mib, 1)
    print("  peak_vram=", out["peak_vram_mib"], "MiB rss=", out["peak_rss_gib"], "GiB swap_d=", out["peak_swap_delta_mib"], flush=True)
    return out


def main():
    cases = [
        ("ctx_29k", 1450, "COBALT-8831-SIGMA"),
        ("ctx_58k", 2900, "VERMILION-4092-OMEGA"),
    ]
    results = {}
    configs = [
        ("mxfp4_hip_64k", "hip", [
            "-m", MODEL_MXFP4, "-c", "65536", "-ctk", "q8_0", "-ctv", "q8_0",
            "--load-mode", "none", "--jinja", "-t", "16",
            "-ngl", "999", "-ncmoe", "999", "--moe-cache-mib", "20480", "--moe-cache-cpu-share", "0.95",
            "-fa", "on", "-b", "512", "-ub", "512",
        ]),
        ("iq2xxs_vk_64k", "vk", [
            "-m", MODEL_IQ2, "--device", "Vulkan1", "-ngl", "999",
            "-c", "65536", "-ctk", "q8_0", "-ctv", "q8_0",
            "--load-mode", "none", "--jinja",
            "-fa", "on", "-b", "512", "-ub", "512",
        ]),
    ]
    for label, backend, args in configs:
        try:
            results[label] = run_cfg(label, backend, args, cases)
        except Exception as e:
            print("ERROR in", label, ":", e, flush=True)
            results[label] = {"label": label, "error": str(e)}

    out_path = REPO_ROOT / "runs/phase1/step2b_longctx_32k_64k.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print("\nWrote", out_path, flush=True)


if __name__ == "__main__":
    main()
