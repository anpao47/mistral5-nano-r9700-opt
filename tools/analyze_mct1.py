#!/usr/bin/env python3
"""Analyze llama.cpp MCT1 MoE routing traces for Mistral 5 Nano (NemoChonk).

Reports:
  - Per-layer & global Zipfian skewness (unique experts covering 50/80/90% mass, entropy, top-K share)
  - Exact static top-K VRAM hit-rate curve at K = 128, 200, 256, 288, 300, 311, 350, 400 / n_expert
  - Projected Dual-Band VRAM + DDR5 budgets & bandwidth bounds for MXFP4 hot + MXFP4/IQ3_S/IQ2_XS cold
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def read_mct1(path: Path):
    data = path.read_bytes()
    if len(data) < 16 or data[:4] != b"MCT1":
        raise ValueError(f"{path}: invalid magic (expected MCT1)")
    pos = 4

    def take(fmt: str):
        nonlocal pos
        vals = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return vals

    n_layer, n_expert_used, n_group = take("3I")
    groups = []
    for _ in range(n_group):
        dev, n_expert, n_layers = take("3I")
        layers = list(take(f"{n_layers}I"))
        split, split_sum = take("2d")
        host_bytes, dev_host_bytes, alignment = take("3Q")
        (n_tensors,) = take("I")
        nb2 = list(take(f"{n_tensors}Q"))
        groups.append({
            "device": dev,
            "n_expert": n_expert,
            "layers": layers,
            "split": split,
            "split_sum": split_sum,
            "host_bytes": host_bytes,
            "dev_host_bytes": dev_host_bytes,
            "alignment": alignment,
            "nb2": nb2,
            "expert_bytes": sum(nb2),
        })

    counts: Dict[int, List[int]] = defaultdict(lambda: [0] * groups[0]["n_expert"])
    layer_n_exp: Dict[int, int] = {}
    for g in groups:
        for il in g["layers"]:
            layer_n_exp[il] = g["n_expert"]
            counts[il] = [0] * g["n_expert"]

    layer_tokens: Dict[int, int] = defaultdict(int)
    layer_slots: Dict[int, int] = defaultdict(int)
    n_records = 0

    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError(f"truncated record header at {pos}/{len(data)}")
        il, n_used, n_ids = struct.unpack_from("<3i", data, pos)
        pos += 12
        if n_ids < 0 or pos + 4 * n_ids > len(data):
            raise ValueError(f"invalid record n_ids={n_ids} at {pos}/{len(data)}")
        ids = struct.unpack_from(f"<{n_ids}i", data, pos)
        pos += 4 * n_ids
        if il not in counts:
            continue
        arr = counts[il]
        n_exp = len(arr)
        for e in ids:
            if 0 <= e < n_exp:
                arr[e] += 1
                layer_slots[il] += 1
        layer_tokens[il] += (n_ids // max(n_used, 1))
        n_records += 1

    return n_layer, n_expert_used, groups, counts, layer_tokens, layer_slots, n_records


def mass_coverage(sorted_counts: List[int], total: int, frac: float) -> int:
    if total == 0:
        return 0
    target = frac * total
    acc = 0
    for i, c in enumerate(sorted_counts, 1):
        acc += c
        if acc >= target:
            return i
    return len(sorted_counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    n_layer, n_used, groups, counts, layer_tokens, layer_slots, n_records = read_mct1(args.trace)
    active_layers = sorted(il for il, tot in layer_slots.items() if tot > 0)
    n_expert = groups[0]["n_expert"]
    expert_bytes_mxfp4 = groups[0]["expert_bytes"]
    total_slots = sum(layer_slots[il] for il in active_layers)

    k_grid = [64, 128, 200, 256, 288, 300, 311, 350, 400, n_expert]
    hit_curve = {}
    for k in k_grid:
        hits = 0
        for il in active_layers:
            sc = sorted(counts[il], reverse=True)
            hits += sum(sc[:k])
        hit_curve[str(k)] = {
            "k": k,
            "frac_experts": round(k / n_expert, 4),
            "hit_rate": round(hits / max(total_slots, 1), 5),
            "miss_rate": round(1.0 - hits / max(total_slots, 1), 5),
        }

    # Per-layer stats
    per_layer = {}
    entropies = []
    cov50, cov80, cov90 = [], [], []
    for il in active_layers:
        arr = counts[il]
        tot = layer_slots[il]
        sc = sorted(arr, reverse=True)
        ent = -sum((c / tot) * math.log2(c / tot) for c in arr if c > 0)
        norm_ent = ent / math.log2(n_expert)
        entropies.append(norm_ent)
        c50 = mass_coverage(sc, tot, 0.50)
        c80 = mass_coverage(sc, tot, 0.80)
        c90 = mass_coverage(sc, tot, 0.90)
        cov50.append(c50)
        cov80.append(c80)
        cov90.append(c90)
        per_layer[str(il)] = {
            "tokens_approx": layer_tokens[il],
            "total_slots": tot,
            "nonzero_experts": sum(1 for c in arr if c > 0),
            "norm_entropy": round(norm_ent, 4),
            "k_for_50pct": c50,
            "k_for_80pct": c80,
            "k_for_90pct": c90,
            "hit_at_288": round(sum(sc[:288]) / tot, 5),
            "hit_at_311": round(sum(sc[:311]) / tot, 5),
            "top1_share": round(sc[0] / tot, 5),
        }

    # Dual-Band projections using measured static hit rate
    # Nano: 28 trunk MoE layers, 1 expert MXFP4 = 3.1875 MiB (3.342 MB), IQ3_S = 2.578 MiB, IQ2_XS = 1.734 MiB
    # Note: trace n_expert_bytes includes exact tensor nb[2] sum
    exp_mb_map = {
        "MXFP4": 17.0 / 32.0 * (2 * 768 * 4096) / 1e6,
        "IQ3_S": 110.0 / 256.0 * (2 * 768 * 4096) / 1e6,
        "IQ2_XS": 74.0 / 256.0 * (2 * 768 * 4096) / 1e6,
    }
    n_moe_trunk = len(active_layers)
    projections = []
    for label, body_gb, k_hot in [
        ("Q8_0_body_K288", 4.27, 288),
        ("Q4_K_body_K311", 2.34, 311),
    ]:
        hr = hit_curve[str(k_hot)]["hit_rate"]
        mr = 1.0 - hr
        vram_hot_gib = (n_moe_trunk * k_hot * exp_mb_map["MXFP4"] * 1e6) / (1024 ** 3)
        for cold_q in ("MXFP4", "IQ3_S", "IQ2_XS"):
            cold_ram_gib = (n_moe_trunk * (n_expert - k_hot) * exp_mb_map[cold_q] * 1e6) / (1024 ** 3)
            gpu_gb_tok = body_gb + (n_moe_trunk * n_used * hr * exp_mb_map["MXFP4"]) / 1e3
            cpu_gb_tok = (n_moe_trunk * n_used * mr * exp_mb_map[cold_q]) / 1e3
            t_gpu_ms = gpu_gb_tok / 520.0 * 1000.0
            t_cpu_ms = cpu_gb_tok / 68.0 * 1000.0
            projections.append({
                "config": f"{label}_{cold_q}_cold",
                "k_hot": k_hot,
                "measured_hit_rate": round(hr, 5),
                "vram_hot_gib": round(vram_hot_gib, 2),
                "cold_ram_gib": round(cold_ram_gib, 2),
                "gpu_gb_per_tok": round(gpu_gb_tok, 3),
                "cpu_gb_per_tok": round(cpu_gb_tok, 3),
                "est_gpu_ms": round(t_gpu_ms, 2),
                "est_cpu_ms": round(t_cpu_ms, 2),
                "est_tps_serial_no_mtp": round(1000.0 / (t_gpu_ms + t_cpu_ms + 3.0), 1),
                "est_tps_overlap_no_mtp": round(1000.0 / (max(t_gpu_ms, t_cpu_ms) + 3.0), 1),
            })

    summary = {
        "trace": str(args.trace),
        "n_layer_in_header": n_layer,
        "active_layers": len(active_layers),
        "n_expert": n_expert,
        "n_expert_used": n_used,
        "n_groups": len(groups),
        "n_records": n_records,
        "total_expert_slots": total_slots,
        "expert_bytes_per_layer_entry": expert_bytes_mxfp4,
        "mean_norm_entropy": round(sum(entropies) / max(len(entropies), 1), 4),
        "mean_k_for_50pct": round(sum(cov50) / max(len(cov50), 1), 1),
        "mean_k_for_80pct": round(sum(cov80) / max(len(cov80), 1), 1),
        "mean_k_for_90pct": round(sum(cov90) / max(len(cov90), 1), 1),
        "hit_rate_curve": hit_curve,
        "dual_band_projections": projections,
        "per_layer": per_layer,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {args.out_json}")
    print(f"Active layers={len(active_layers)}, n_expert={n_expert}, n_used={n_used}, records={n_records}, slots={total_slots}")
    print(f"Mean norm entropy={summary['mean_norm_entropy']}, K50={summary['mean_k_for_50pct']}, K80={summary['mean_k_for_80pct']}, K90={summary['mean_k_for_90pct']}")
    for k in ("128", "200", "256", "288", "300", "311", "350", "400"):
        h = hit_curve[k]
        print(f"  K={k:>3} ({h['frac_experts']*100:5.1f}%): hit={h['hit_rate']*100:6.2f}%  miss={h['miss_rate']*100:5.2f}%")
    print("Dual-Band Projections (no MTP):")
    for p in projections:
        print(f"  {p['config']:28s} hit={p['measured_hit_rate']*100:5.2f}% CPU={p['cpu_gb_per_tok']:.3f}GB ({p['est_cpu_ms']:.1f}ms) GPU={p['gpu_gb_per_tok']:.2f}GB ({p['est_gpu_ms']:.1f}ms) => {p['est_tps_serial_no_mtp']}-{p['est_tps_overlap_no_mtp']} t/s")


if __name__ == "__main__":
    main()
