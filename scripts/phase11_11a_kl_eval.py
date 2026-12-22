#!/usr/bin/env python3
"""Evaluate exact top-64 / top-40 recall and softmax KL divergence from phase11_11a_kl_probe dumps."""
import json
import math
import struct
import sys
from pathlib import Path

REC_FMT = "<64i64fff"
REC_SZ = struct.calcsize(REC_FMT)


def load_recs(path):
    data = Path(path).read_bytes()
    assert len(data) % REC_SZ == 0, f"bad size {len(data)} vs {REC_SZ}"
    out = []
    for off in range(0, len(data), REC_SZ):
        tup = struct.unpack_from(REC_FMT, data, off)
        ids = tup[:64]
        vals = tup[64:128]
        lse06 = tup[128]
        lse07 = tup[129]
        out.append((ids, vals, lse06, lse07))
    return out


def eval_pair(ref_recs, scr_recs):
    assert len(ref_recs) == len(scr_recs)
    n = len(ref_recs)
    rec64, rec40, top1 = 0, 0, 0
    max_logit_err = 0.0
    kls = {"t06_k64": [], "t07_k64": [], "t06_k40": [], "t07_k40": []}
    for (r_ids, r_vals, _, _), (s_ids, s_vals, _, _) in zip(ref_recs, scr_recs):
        if r_ids[0] == s_ids[0]:
            top1 += 1
        r_map = dict(zip(r_ids, r_vals))
        s_map = dict(zip(s_ids, s_vals))
        for tid in s_ids:
            if tid in r_map:
                err = abs(s_map[tid] - r_map[tid])
                if err > max_logit_err:
                    max_logit_err = err
        rec64 += len(set(r_ids) & set(s_ids))
        rec40 += len(set(r_ids[:40]) & set(s_ids[:40]))

        for tname, temp in [("t06", 0.6), ("t07", 0.7)]:
            for k in (64, 40):
                inv_t = 1.0 / temp
                r_k = r_ids[:k]
                mx_r = max(r_map[i] * inv_t for i in r_k)
                ex_r = {i: math.exp(r_map[i] * inv_t - mx_r) for i in r_k}
                zr = sum(ex_r.values())
                pr = {i: v / zr for i, v in ex_r.items()}

                s_k = s_ids[:k]
                mx_s = max(s_map[i] * inv_t for i in s_k)
                ex_s = {i: math.exp(s_map[i] * inv_t - mx_s) for i in s_k}
                zs = sum(ex_s.values())
                ps = {i: v / zs for i, v in ex_s.items()}

                # KL(p_exact || p_screened) with tiny floor for any missed tail token
                kl = 0.0
                for i, p in pr.items():
                    q = ps.get(i, 1e-12)
                    if p > 0.0:
                        kl += p * math.log(p / max(q, 1e-12))
                kls[f"{tname}_k{k}"].append(max(0.0, kl))

    # Also compute exact full-top-64 missed mass -> KL(p_exact_top64 || p_screened_top64)
    out = {
        "n_steps": n,
        "top1_match_pct": round(100.0 * top1 / n, 4),
        "top40_recall_pct": round(100.0 * rec40 / (n * 40), 4),
        "top64_recall_pct": round(100.0 * rec64 / (n * 64), 4),
        "max_abs_logit_err": round(max_logit_err, 6),
        "missed_top64_count": n * 64 - rec64,
        "missed_top40_count": n * 40 - rec40,
    }
    for k, arr in kls.items():
        out[f"kl_mean_{k}"] = round(sum(arr) / len(arr), 8)
        out[f"kl_max_{k}"] = round(max(arr), 8)
    # Full-vocab tail probability outside exact top-64 (reference bound)
    tail06, tail07 = [], []
    for (r_ids, r_vals, lse06, lse07) in ref_recs:
        for t_arr, inv_t, lse in [(tail06, 1.0/0.6, lse06), (tail07, 1.0/0.7, lse07)]:
            mx = max(v * inv_t for v in r_vals)
            lse_top64 = mx + math.log(sum(math.exp(v * inv_t - mx) for v in r_vals))
            mass = min(1.0, math.exp(min(0.0, lse_top64 - lse)))
            t_arr.append(-math.log(max(mass, 1e-12)))
    out["kl_fullvocab_vs_top64_mean_t06"] = round(sum(tail06) / len(tail06), 6)
    out["kl_fullvocab_vs_top64_mean_t07"] = round(sum(tail07) / len(tail07), 6)
    return out


if __name__ == "__main__":
    ref = load_recs(sys.argv[1])
    res = {}
    for label, path in zip(sys.argv[2::2], sys.argv[3::2]):
        res[label] = eval_pair(ref, load_recs(path))
    print(json.dumps(res, indent=2))
