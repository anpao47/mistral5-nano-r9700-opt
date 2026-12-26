#!/usr/bin/env python3
"""Stage 3C Step 1: Clean lockstep c=2 d=32768 ABBA re-check (opt17-rc1 vs opt18-rc1).

Uses two DISTINCT ~32K prefixes so --slot-prompt-similarity 0.50 never desyncs slots.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
REPO_ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from phase0_common import read_vram_used_mib  # noqa: E402
import phase20_step0_diag as d0  # noqa: E402

BIN_17 = REPO_ROOT / "builds/mistral5-nano-opt17-rc1/bin"
BIN_18 = REPO_ROOT / "build-vk/bin"
OUT = REPO_ROOT / "runs/phase20/gate3/c2_abba_d32768_clean.json"


def wait_idle() -> None:
    v = 0.0
    for _ in range(60):
        v = read_vram_used_mib()
        if v < 500.0:
            return
        time.sleep(0.5)
    raise AssertionError("GPU busy: %.1f MiB" % v)


def build_distinct_prompts(depth_tokens: int = 32768):
    # ~23-24 tokens per line; target ~32K tokens with completely distinct vocabulary/structure.
    unit_a = (
        "Telemetry node alpha checks channel refresh timing, queue depth, DRAM bank intervals, "
        "and cache coherence metrics during steady scanning.\n"
    )
    unit_b = (
        "Catalog ledger beta tracks warehouse pallet manifests, regional freight corridors, "
        "cold-storage humidity bounds, and dispatch scheduling windows across shifts.\n"
    )
    n_lines = max(1, depth_tokens // 23)
    p_a = (
        "Archive Alpha:\n"
        + (unit_a * n_lines)
        + "\nProvide a structured technical summary of the recurring telemetry checks and metrics."
    )
    p_b = (
        "Archive Beta:\n"
        + (unit_b * n_lines)
        + "\nProvide a structured operational summary of the logistics records and constraints."
    )
    return (
        [{"role": "user", "content": p_a}],
        [{"role": "user", "content": p_b}],
    )


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    msgs_a, msgs_b = build_distinct_prompts(32768)
    extra = {"chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
    gen_tokens = 256
    legs = [
        ("A1_opt17", "A", BIN_17),
        ("B1_opt18", "B", BIN_18),
        ("B2_opt18", "B", BIN_18),
        ("A2_opt17", "A", BIN_17),
    ]
    results = []
    all_checks_ok = True

    for label, side, bd in legs:
        wait_idle()
        d0.BIN_DIR = bd
        lp = OUT.parent / ("c2_d32k_clean_%s.log" % label)
        srv = d0.TrackedServer(["--spec-type", "none"], lp, abort_vram_mib=32300.0)
        try:
            # Pre-warm slot 0 with Archive Alpha and slot 1 with Archive Beta sequentially.
            w0 = srv.chat(msgs_a, 1, 0.0, 42, {**extra, "id_slot": 0}, 360)
            w1 = srv.chat(msgs_b, 1, 0.0, 43, {**extra, "id_slot": 1}, 360)
            wt0 = w0.get("timings") or {}
            wt1 = w1.get("timings") or {}
            print(
                "    [warm %s] s0_pp=%s s1_pp=%s"
                % (label, wt0.get("prompt_n"), wt1.get("prompt_n")),
                flush=True,
            )

            # Launch pure cached lockstep c=2 decode.
            t0 = time.monotonic()
            with ThreadPoolExecutor(max_workers=2) as ex:
                f0 = ex.submit(srv.chat, msgs_a, gen_tokens, 0.0, 42, {**extra, "id_slot": 0}, 240)
                f1 = ex.submit(srv.chat, msgs_b, gen_tokens, 0.0, 43, {**extra, "id_slot": 1}, 240)
                r0, r1 = f0.result(), f1.result()
            wall = time.monotonic() - t0

            tim0 = r0.get("timings") or {}
            tim1 = r1.get("timings") or {}
            cache_n0 = int(tim0.get("cache_n", 0) or 0)
            cache_n1 = int(tim1.get("cache_n", 0) or 0)
            prompt_n0 = int(tim0.get("prompt_n", 0) or 0)
            prompt_n1 = int(tim1.get("prompt_n", 0) or 0)
            n0 = int(tim0.get("predicted_n", 0) or 0)
            n1 = int(tim1.get("predicted_n", 0) or 0)
            tg0 = float(tim0.get("predicted_per_second", 0.0) or 0.0)
            tg1 = float(tim1.get("predicted_per_second", 0.0) or 0.0)
            agg = (n0 + n1) / wall if wall > 0 else 0.0
            rec = {
                "label": label,
                "side": side,
                "cache_n0": cache_n0,
                "cache_n1": cache_n1,
                "prompt_n0": prompt_n0,
                "prompt_n1": prompt_n1,
                "n0": n0,
                "n1": n1,
                "tg0": round(tg0, 2),
                "tg1": round(tg1, 2),
                "mean_stream_tps": round((tg0 + tg1) / 2.0, 2),
                "agg_tps": round(agg, 2),
                "wall_s": round(wall, 3),
            }
        finally:
            srv.stop()
            lp.unlink(missing_ok=True)
        rec["telemetry"] = srv.telemetry()
        checks = {
            "cache_ok": cache_n0 >= 30000 and cache_n1 >= 30000,
            "prompt_ok": prompt_n0 <= 64 and prompt_n1 <= 64,
            "vram_ok": rec["telemetry"]["peak_vram_mib"] < 32300.0,
            "swap_ok": rec["telemetry"]["proc_vmswap_mib"] == 0.0,
        }
        rec["checks"] = checks
        if not all(checks.values()):
            all_checks_ok = False
        results.append(rec)
        print(
            "    [c2_d32k_clean %s] agg=%.2f stream=%.2f (%.2f/%.2f) "
            "cache=%d/%d pp=%d/%d n=%d/%d wall=%.3fs vram=%.1f swap=%.1f ok=%s"
            % (
                label,
                rec["agg_tps"],
                rec["mean_stream_tps"],
                tg0,
                tg1,
                cache_n0,
                cache_n1,
                prompt_n0,
                prompt_n1,
                n0,
                n1,
                wall,
                rec["telemetry"]["peak_vram_mib"],
                rec["telemetry"]["proc_vmswap_mib"],
                all(checks.values()),
            ),
            flush=True,
        )
        time.sleep(1.5)

    am = sum(r["agg_tps"] for r in results if r["side"] == "A") / 2.0
    bm = sum(r["agg_tps"] for r in results if r["side"] == "B") / 2.0
    as_m = sum(r["mean_stream_tps"] for r in results if r["side"] == "A") / 2.0
    bs_m = sum(r["mean_stream_tps"] for r in results if r["side"] == "B") / 2.0
    out = {
        "depth_target": 32768,
        "gen_tokens": gen_tokens,
        "distinct_prefixes": True,
        "opt17_agg_mean": round(am, 2),
        "opt18_agg_mean": round(bm, 2),
        "agg_delta_pct": round((bm / am - 1.0) * 100.0, 2) if am > 0 else 0.0,
        "opt17_stream_mean": round(as_m, 2),
        "opt18_stream_mean": round(bs_m, 2),
        "stream_delta_pct": round((bs_m / as_m - 1.0) * 100.0, 2) if as_m > 0 else 0.0,
        "all_checks_ok": all_checks_ok,
        "legs": results,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(
        "  [c2_d32k_clean ABBA] agg: %.2f -> %.2f (%+.2f%%) | stream: %.2f -> %.2f (%+.2f%%) | all_checks_ok=%s"
        % (am, bm, out["agg_delta_pct"], as_m, bs_m, out["stream_delta_pct"], all_checks_ok),
        flush=True,
    )
    if not all_checks_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
