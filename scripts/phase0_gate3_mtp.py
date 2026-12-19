#!/usr/bin/env python3
"""Phase 0 Gate 3: Sweep depth=1..3 MTP acceptance & verify GDP rollback (#35206)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase0_common import REPO_ROOT, start_server

MODEL_MXFP4 = "/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
MTP_MXFP4 = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"

PROMPTS = [
    ("py_quicksort", [{"role": "user", "content": "Write a concise Python function implementing merge sort with type hints and a 3-line docstring, plus 3 unit test assertions."}]),
    ("json_schema", [{"role": "system", "content": "Output valid JSON only."}, {"role": "user", "content": "Generate a JSON array of 6 European capitals with keys: city, country, population_millions, timezone."}]),
    ("code_edit", [{"role": "user", "content": "Refactor this Python code to fix the bug where empty lists raise ZeroDivisionError and add input validation:\n```python\ndef stats(xs):\n    mean = sum(xs) / len(xs)\n    var = sum((x - mean) ** 2 for x in xs) / len(xs)\n    return {\"mean\": mean, \"var\": var, \"min\": min(xs), \"max\": max(xs)}\n```"}]),
    ("cpp_explain", [{"role": "user", "content": "Explain the difference between std::move, std::forward, and RVO in C++20 in 5 concise bullet points with short code snippets."}]),
    ("reasoning_math", [{"role": "user", "content": "A train leaves A at 60 mph and another leaves B (240 miles away) at 80 mph 30 minutes later heading toward A. When and how far from A do they meet? Show exact fractions."}]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fa", default="off")
    ap.add_argument("--ub", default="512")
    ap.add_argument("--external-mtp", action="store_true", help="Use -md sidecar MTP GGUF")
    ap.add_argument("--cache-mib", type=int, default=16384)
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "runs/phase0/gate3_mtp_acceptance.json")
    args = ap.parse_args()

    log_dir = REPO_ROOT / "runs/phase0/logs_gate3"
    sweeps = [
        ("dmax0_base", 0, 0.0),
        ("dmax1_p00", 1, 0.0),
        ("dmax2_p00", 2, 0.0),
        ("dmax2_p50", 2, 0.5),
        ("dmax3_p00", 3, 0.0),
        ("dmax3_p50", 3, 0.5),
    ]

    all_res = {}
    for name, dmax, pmin in sweeps:
        print(f"\n=== MTP sweep: {name} (dmax={dmax}, pmin={pmin}, ext={args.external_mtp}) ===", flush=True)
        srv_args = [
            "-m", MODEL_MXFP4,
            "-c", "16384",
            "-ctk", "q8_0", "-ctv", "q8_0",
            "--load-mode", "none",
            "--jinja",
            "-t", "16",
            "-ngl", "999", "-ncmoe", "999",
            "--moe-cache-mib", str(args.cache_mib if dmax > 0 else 20480),
            "--moe-cache-cpu-share", "0.95",
            "-fa", args.fa,
            "-b", "512", "-ub", str(args.ub),
        ]
        if dmax > 0:
            if args.external_mtp:
                srv_args += ["-md", MTP_MXFP4, "-ngld", "999"]
            srv_args += [
                "--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(dmax),
                "--spec-draft-p-min", str(pmin),
            ]
        log_path = log_dir / f"{name}.log"
        try:
            srv = start_server("hip", srv_args, log_path, port=18080, wait_timeout=360)
        except Exception as e:
            print(f"  FAILED to start {name}: {e}", flush=True)
            all_res[name] = {"error": str(e)}
            continue
        rec = {"dmax": dmax, "pmin": pmin, "external_mtp": args.external_mtp, "prompts": {}}
        tot_draft_n = 0
        tot_draft_acc = 0
        tot_pred = 0
        tgs = []
        pps = []
        try:
            for pname, msgs in PROMPTS:
                res = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=360)
                tim = res.get("timings", {})
                dn = tim.get("draft_n", 0) or 0
                da = tim.get("draft_n_accepted", 0) or 0
                pn = tim.get("predicted_n", 0) or 0
                pps_i = tim.get("prompt_per_second", 0.0) or 0.0
                tgs_i = tim.get("predicted_per_second", 0.0) or 0.0
                tot_draft_n += dn
                tot_draft_acc += da
                tot_pred += pn
                pps.append(pps_i)
                tgs.append(tgs_i)
                rec["prompts"][pname] = {
                    "prompt_n": tim.get("prompt_n"),
                    "pp_tps": round(pps_i, 2),
                    "pred_n": pn,
                    "tg_tps": round(tgs_i, 2),
                    "draft_n": dn,
                    "draft_accepted": da,
                    "acc_rate": round(da / dn, 4) if dn else None,
                    "content_prefix": (res["choices"][0]["message"].get("content", "") or "")[:120],
                }
                print(f"  {pname:16s} tg={tgs_i:6.2f} t/s  draft={da}/{dn}", flush=True)
        finally:
            srv.stop()
        log_txt = log_path.read_text(errors="replace")
        ckpt_restore_hits = log_txt.lower().count("restor")
        rec["mean_pp_tps"] = round(sum(pps) / max(len(pps), 1), 2)
        rec["mean_tg_tps"] = round(sum(tgs) / max(len(tgs), 1), 2)
        rec["total_draft_n"] = tot_draft_n
        rec["total_draft_accepted"] = tot_draft_acc
        rec["overall_acc_rate"] = round(tot_draft_acc / tot_draft_n, 4) if tot_draft_n else None
        rec["total_predicted_n"] = tot_pred
        rec["log_restore_mentions"] = ckpt_restore_hits
        rec["peak_vram_mib"] = round(srv.peak_vram_mib, 1)
        rec["peak_rss_gib"] = round(srv.peak_rss_gib, 2)
        rec["peak_swap_delta_mib"] = round(srv.peak_swap_delta_mib, 1)
        all_res[name] = rec
        print(f"  SUMMARY mean_tg={rec["mean_tg_tps"]:.2f} t/s acc={rec["overall_acc_rate"]} vram={rec["peak_vram_mib"]} MiB rss={rec["peak_rss_gib"]} GiB swap_d={rec["peak_swap_delta_mib"]}", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(all_res, indent=2))
    print(f"\nWrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
