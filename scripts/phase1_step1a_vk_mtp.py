#!/usr/bin/env python3
"""Phase 1 Step 1A: Stock UD-IQ2_XXS + External MXFP4 MTP sweep on Vulkan1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

MODEL_IQ2 = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"


def run_one(name, dmax, ctx, extra_draft_args):
    print("\n=== Step 1A:", name, "dmax=", dmax, "ctx=", ctx, "extra=", extra_draft_args, "===", flush=True)
    srv_args = [
        "-m", MODEL_IQ2,
        "--device", "Vulkan1",
        "-ngl", "999",
        "-c", str(ctx),
        "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none",
        "--jinja",
        "-fa", "on",
        "-b", "512", "-ub", "512",
    ]
    if dmax > 0:
        srv_args += ["-md", MTP_MXFP4] + extra_draft_args + [
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(dmax),
            "--spec-draft-p-min", "0.0",
        ]
    log_path = REPO_ROOT / "runs/phase1/logs_step1a" / (name + ".log")
    srv = start_server("vk", srv_args, log_path, port=18080, wait_timeout=360)
    rec = {"name": name, "dmax": dmax, "ctx": ctx, "extra_draft_args": extra_draft_args, "prompts": {}}
    tgs, pps = [], []
    tot_dn, tot_da, tot_pred = 0, 0, 0
    try:
        for pname, msgs in PROMPTS:
            res = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=360)
            tim = res.get("timings", {})
            dn = tim.get("draft_n", 0) or 0
            da = tim.get("draft_n_accepted", 0) or 0
            pn = tim.get("predicted_n", 0) or 0
            pp_i = tim.get("prompt_per_second", 0.0) or 0.0
            tg_i = tim.get("predicted_per_second", 0.0) or 0.0
            tot_dn += dn; tot_da += da; tot_pred += pn
            pps.append(pp_i); tgs.append(tg_i)
            rec["prompts"][pname] = {
                "prompt_n": tim.get("prompt_n"),
                "pp_tps": round(pp_i, 2),
                "pred_n": pn,
                "tg_tps": round(tg_i, 2),
                "draft_n": dn,
                "draft_accepted": da,
                "acc_rate": round(da / dn, 4) if dn else None,
            }
            print(" ", pname, "tg=", round(tg_i, 2), "t/s  draft=", da, "/", dn, flush=True)
    finally:
        srv.stop()
    log_txt = log_path.read_text(errors="replace")
    rec["mean_pp_tps"] = round(sum(pps) / max(len(pps), 1), 2)
    rec["mean_tg_tps"] = round(sum(tgs) / max(len(tgs), 1), 2)
    rec["total_draft_n"] = tot_dn
    rec["total_draft_accepted"] = tot_da
    rec["overall_acc_rate"] = round(tot_da / tot_dn, 4) if tot_dn else None
    rec["total_predicted_n"] = tot_pred
    rec["log_restore_mentions"] = log_txt.lower().count("restor")
    rec["peak_vram_mib"] = round(srv.peak_vram_mib, 1)
    rec["peak_rss_gib"] = round(srv.peak_rss_gib, 2)
    rec["peak_swap_delta_mib"] = round(srv.peak_swap_delta_mib, 1)
    print("  SUMMARY mean_tg=", rec["mean_tg_tps"], "t/s acc=", rec["overall_acc_rate"],
          "vram=", rec["peak_vram_mib"], "MiB rss=", rec["peak_rss_gib"],
          "GiB swap_d=", rec["peak_swap_delta_mib"], "restores=", rec["log_restore_mentions"], flush=True)
    return rec


def main():
    results = {}
    # Baseline dmax=0
    results["vk_dmax0_base"] = run_one("vk_dmax0_base", 0, 16384, [])

    # Probe dmax=1..3 with -ngld 999 at c=16384; fallback to c=8192 or -ncmoed 999 on OOM
    for dmax in (1, 2, 3):
        name = "vk_dmax" + str(dmax) + "_p00"
        ok = False
        for ctx, dargs, tag in [
            (16384, ["-ngld", "999"], ""),
            (8192, ["-ngld", "999"], "_c8k"),
            (16384, ["-ngld", "999", "-ncmoed", "999"], "_ncmoed"),
        ]:
            try:
                results[name + tag] = run_one(name + tag, dmax, ctx, dargs)
                ok = True
                break
            except Exception as e:
                print("  FAILED", name + tag, ":", e, flush=True)
                results[name + tag + "_error"] = {"error": str(e)}
        if not ok:
            print("  ALL FALLBACKS FAILED for dmax=", dmax, flush=True)

    out_path = REPO_ROOT / "runs/phase1/step1a_vk_mtp.json"
    out_path.write_text(json.dumps(results, indent=2))
    print("\nWrote", out_path, flush=True)


if __name__ == "__main__":
    main()
