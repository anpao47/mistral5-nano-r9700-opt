#!/usr/bin/env python3
"""Evaluate out-of-sample static VRAM hit rate between calibration and held-out MCT1 traces."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_mct1 import read_mct1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--heldout", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    _, _, c_groups, c_counts, _, c_slots, c_recs = read_mct1(args.calib)
    n_layer, n_used, h_groups, h_counts, _, h_slots, h_recs = read_mct1(args.heldout)

    active_layers = sorted(il for il, tot in h_slots.items() if tot > 0)
    n_expert = h_groups[0]["n_expert"]
    total_h_slots = sum(h_slots[il] for il in active_layers)

    k_grid = [128, 200, 256, 288, 300, 311, 350, 400, n_expert]
    curve = {}
    for k in k_grid:
        oos_hits = 0
        oracle_hits = 0
        insample_hits = 0
        total_c_slots = 0
        for il in active_layers:
            # Rank strictly by calibration trace!
            ranked_idx = sorted(range(n_expert), key=lambda e: c_counts[il][e], reverse=True)
            topk = ranked_idx[:k]
            oos_hits += sum(h_counts[il][e] for e in topk)
            oracle_hits += sum(sorted(h_counts[il], reverse=True)[:k])
            insample_hits += sum(c_counts[il][e] for e in topk)
            total_c_slots += c_slots[il]
        curve[str(k)] = {
            "k": k,
            "frac_experts": round(k / n_expert, 4),
            "insample_calib_hit": round(insample_hits / max(total_c_slots, 1), 5),
            "oos_heldout_hit": round(oos_hits / max(total_h_slots, 1), 5),
            "heldout_oracle_hit": round(oracle_hits / max(total_h_slots, 1), 5),
            "oos_miss": round(1.0 - oos_hits / max(total_h_slots, 1), 5),
        }

    exp_mb_map = {
        "MXFP4": 17.0 / 32.0 * (2 * 768 * 4096) / 1e6,
        "IQ3_S": 110.0 / 256.0 * (2 * 768 * 4096) / 1e6,
        "IQ2_XS": 74.0 / 256.0 * (2 * 768 * 4096) / 1e6,
    }
    n_moe = len(active_layers)
    projections = []
    for label, body_gb, k_hot in [("Q8_0_body_K288", 4.27, 288), ("Q4_K_body_K311", 2.34, 311)]:
        hr = curve[str(k_hot)]["oos_heldout_hit"]
        mr = 1.0 - hr
        for cold_q in ("MXFP4", "IQ3_S", "IQ2_XS"):
            gpu_gb = body_gb + (n_moe * n_used * hr * exp_mb_map["MXFP4"]) / 1e3
            cpu_gb = (n_moe * n_used * mr * exp_mb_map[cold_q]) / 1e3
            t_gpu = gpu_gb / 520.0 * 1000.0
            t_cpu = cpu_gb / 68.0 * 1000.0
            projections.append({
                "config": label + "_" + cold_q + "_cold",
                "k_hot": k_hot,
                "oos_hit_rate": round(hr, 5),
                "gpu_gb_per_tok": round(gpu_gb, 3),
                "cpu_gb_per_tok": round(cpu_gb, 3),
                "est_gpu_ms": round(t_gpu, 2),
                "est_cpu_ms": round(t_cpu, 2),
                "est_tps_serial_no_mtp": round(1000.0 / (t_gpu + t_cpu + 3.0), 1),
                "est_tps_overlap_no_mtp": round(1000.0 / (max(t_gpu, t_cpu) + 3.0), 1),
            })

    out = {
        "calib_trace": str(args.calib),
        "heldout_trace": str(args.heldout),
        "calib_records": c_recs,
        "heldout_records": h_recs,
        "active_layers": n_moe,
        "total_heldout_slots": total_h_slots,
        "hit_rate_curve": curve,
        "oos_dual_band_projections": projections,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2))
    print("Wrote", args.out_json)
    print("Active layers:", n_moe, "calib_records:", c_recs, "heldout_records:", h_recs, "heldout_slots:", total_h_slots)
    for k in ("128", "200", "256", "288", "300", "311", "350", "400"):
        h = curve[k]
        print("  K=" + k.rjust(3), "(" + str(round(h["frac_experts"] * 100, 1)) + "%):",
              "in-sample=" + str(round(h["insample_calib_hit"] * 100, 2)) + "%",
              "OOS=" + str(round(h["oos_heldout_hit"] * 100, 2)) + "%",
              "oracle=" + str(round(h["heldout_oracle_hit"] * 100, 2)) + "%")
    print("OOS Dual-Band Projections (no MTP):")
    for p in projections:
        print(" ", p["config"].ljust(28), "OOS=" + str(round(p["oos_hit_rate"] * 100, 2)) + "%",
              "CPU=" + str(p["cpu_gb_per_tok"]) + "GB(" + str(p["est_cpu_ms"]) + "ms)",
              "GPU=" + str(p["gpu_gb_per_tok"]) + "GB(" + str(p["est_gpu_ms"]) + "ms)",
              "=>", str(p["est_tps_serial_no_mtp"]) + "-" + str(p["est_tps_overlap_no_mtp"]), "t/s")


if __name__ == "__main__":
    main()
