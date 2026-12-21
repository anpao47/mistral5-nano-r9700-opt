#!/usr/bin/env python3
"""Track 8A-1 profiling: baseline llama-bench, Vulkan kernel timings, sync barrier anatomy, and MTP verify budget."""
import json
import os
import re
import struct
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BENCH = str(REPO_ROOT / "build-vk/bin/llama-bench")
OUT_DIR = REPO_ROOT / "runs/phase8/track8a"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "decode_verify_budget.json"

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
}

GGUF_KV_FMTS = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
    4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("?", 1),
    10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v} bytes")


def parse_gguf_summary(path: str):
    """Minimal pure-Python GGUF v3 header + tensor summary."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            return {"error": f"bad magic {magic!r}"}
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def read_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def skip_val(vtype):
            if vtype == 8:
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", errors="replace")
            if vtype == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                if n <= 16:
                    return [skip_val(et) for _ in range(n)]
                for _ in range(n):
                    skip_val(et)
                return f"<array len={n} type={et}>"
            fmt, sz = GGUF_KV_FMTS[vtype]
            return struct.unpack("<" + fmt, f.read(sz))[0]

        kv = {}
        keep_keys = (
            "general.architecture", "general.name", "general.file_type",
            "block_count", "embedding_length", "feed_forward_length",
            "expert_count", "expert_used_count", "mtp", "nextn",
        )
        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            val = skip_val(vt)
            if any(sub in k for sub in keep_keys):
                kv[k] = val

        tensors = []
        type_counts = Counter()
        for _ in range(n_tensors):
            name = read_str()
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack("<" + "Q" * n_dims, f.read(8 * n_dims)))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tname = GGML_TYPES.get(ttype, f"T{ttype}")
            type_counts[tname] += 1
            tensors.append({"name": name, "dims": dims, "type": tname})

    return {
        "path": path,
        "size_mib": round(os.path.getsize(path) / (1024 * 1024), 1),
        "version": ver,
        "n_tensors": n_tensors,
        "kv": kv,
        "type_counts": dict(type_counts),
        "tensors": tensors,
    }


def run_llama_bench_baseline(model_name: str, model_path: str):
    cfgs = [
        ("pp1",    ["-p", "1", "-n", "0"],    1,    False),
        ("pp2",    ["-p", "2", "-n", "0"],    2,    False),
        ("pp3",    ["-p", "3", "-n", "0"],    3,    False),
        ("tg128",  ["-p", "0", "-n", "128"],  128,  True),
        ("pp1024", ["-p", "1024", "-n", "0"], 1024, False),
    ]
    out = {}
    for key, args, ntok, is_tg in cfgs:
        wait_idle()
        cmd = [
            BENCH, "-m", model_path, "-ngl", "99", "-dev", "Vulkan1",
            "-fa", "1", "-b", "1024", "-ub", "1024", "-r", "5", "-o", "json",
        ] + args
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        row = json.loads(p.stdout)[0]
        avg_ts = float(row["avg_ts"])
        std_ts = float(row.get("stddev_ts", 0.0))
        ms_per_batch = (1000.0 / avg_ts) if is_tg else (ntok * 1000.0 / avg_ts)
        out[key] = {
            "avg_ts": round(avg_ts, 2),
            "stddev_ts": round(std_ts, 2),
            "ms_per_batch": round(ms_per_batch, 3),
        }
        print(f"[bench {model_name} {key}] {out[key]}", flush=True)
    return out


TIMING_RE = re.compile(
    r"^(.*?):\s+(\d+)\s+x\s+([\d.]+)\s+us\s+=\s+([\d.]+)\s+us(?:\s+\(([\d.]+)\s+GFLOPS/s\))?\s*$"
)


def parse_vulkan_timings_block(block: str):
    ops = []
    total_ms = None
    for raw in block.splitlines():
        ln = raw.strip()
        if ln.startswith("Total time:"):
            m = re.search(r"Total time:\s*([\d.]+)\s*us", ln)
            if m:
                total_ms = float(m.group(1)) / 1000.0
            else:
                m2 = re.search(r"Total time:\s*([\d.]+)\s*ms", ln)
                if m2:
                    total_ms = float(m2.group(1))
            continue
        m = TIMING_RE.match(ln)
        if m:
            name = m.group(1).strip()
            count = int(m.group(2))
            avg_us = float(m.group(3))
            tot_us = float(m.group(4))
            ops.append({
                "name": name,
                "count": count,
                "avg_ms": round(avg_us / 1000.0, 4),
                "total_ms": round(tot_us / 1000.0, 4),
                "gflops": float(m.group(5)) if m.group(5) else None,
            })
    sum_ms = sum(o["total_ms"] for o in ops)
    denom = total_ms if (total_ms and total_ms > 0) else (sum_ms if sum_ms > 0 else 1.0)
    if total_ms is None:
        total_ms = round(sum_ms, 4)
    else:
        total_ms = round(total_ms, 4)
    for o in ops:
        o["pct"] = round(100.0 * o["total_ms"] / denom, 2)
    ops_sorted = sorted(ops, key=lambda x: x["total_ms"], reverse=True)

    def agg(pred):
        hits = [o for o in ops_sorted if pred(o["name"])]
        t = round(sum(o["total_ms"] for o in hits), 4)
        c = sum(o["count"] for o in hits)
        return {
            "total_ms": t,
            "pct": round(100.0 * t / denom, 2),
            "dispatch_count": c,
            "items": hits,
        }

    moe_summary = agg(lambda n: ("MUL_MAT_ID" in n) or ("MMID_" in n) or ("MOE_DOWN_SUM" in n) or ("mmid_" in n.lower()))
    qkv_summary = agg(lambda n: (
        ("MUL_MAT_VEC_DUAL" in n)
        or ("GDP_QKV_CONV_SILU" in n)
        or ("GDP_PREFILL_CONV_SILU" in n)
        or ("FUSED_QKV_CONCAT" in n)
        or (("MUL_MAT_VEC q4_K" in n or "MUL_MAT_VEC q5_K" in n or "MUL_MAT q4_K" in n or "MUL_MAT q5_K" in n)
            and ("m=9216" in n or "m=3072 k=3072" in n or "m=4608" in n or "m=4096" in n))
    ))
    hc_glue_summary = agg(lambda n: any(tok in n for tok in (
        "HC_", "QUANTIZE", "ADD", "MUL ", "SCALE", "RMS_NORM", "GET_ROWS", "ROPE",
        "FLASH_ATTN", "SSM_", "GDN", "GATED_DELTA_NET", "CPY", "FILL", "CONCAT",
    )) and not ("MUL_MAT_ID" in n or "MMID_" in n or "MOE_DOWN_SUM" in n or "MUL_MAT_VEC_DUAL" in n))

    return {
        "total_ms": total_ms,
        "sum_ops_ms": round(sum_ms, 4),
        "n_distinct_ops": len(ops),
        "total_dispatches": sum(o["count"] for o in ops),
        "top_30": ops_sorted[:30],
        "moe_mmid_summary": moe_summary,
        "qkv_proj_summary": qkv_summary,
        "hc_and_glue_summary": hc_glue_summary,
    }


def run_perf_logger_suite(model_name: str, model_path: str):
    cfgs = [
        ("pp1",    ["-p", "1", "-n", "0"]),
        ("pp2",    ["-p", "2", "-n", "0"]),
        ("pp3",    ["-p", "3", "-n", "0"]),
        ("tg16",   ["-p", "0", "-n", "16"]),
        ("pp1024", ["-p", "1024", "-n", "0"]),
    ]
    out = {}
    for key, args in cfgs:
        wait_idle()
        env = os.environ.copy()
        env.pop("GGML_VK_PERF_LOGGER", None)
        subprocess.run(
            [BENCH, "-m", model_path, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024"] + args + ["-r", "2"],
            env=env, capture_output=True, check=True,
        )
        env["GGML_VK_PERF_LOGGER"] = "1"
        p = subprocess.run(
            [BENCH, "-m", model_path, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024"] + args + ["-r", "1"],
            env=env, capture_output=True, text=True, check=True,
        )
        combined = p.stdout + "\n" + p.stderr
        blocks = combined.split("Vulkan Timings:")
        if len(blocks) < 2:
            raise RuntimeError(f"GGML_VK_PERF_LOGGER emitted no Vulkan Timings for {model_name}/{key}")
        parsed = parse_vulkan_timings_block(blocks[-1])
        out[key] = parsed
        print(
            f"[perf {model_name} {key}] total={parsed['total_ms']}ms dispatches={parsed['total_dispatches']} "
            f"moe={parsed['moe_mmid_summary']['total_ms']}ms ({parsed['moe_mmid_summary']['pct']}%) "
            f"qkv={parsed['qkv_proj_summary']['total_ms']}ms",
            flush=True,
        )
    return out


NODE_RE = re.compile(r"^\s*(\d+)\s+([A-Z0-9_]+)\s*(.*)$")


def parse_sync_log(text: str):
    events = []
    for raw in text.splitlines():
        ln = raw.strip()
        if ln == "sync":
            events.append(("sync", None, "sync", ""))
        else:
            m = NODE_RE.match(raw)
            if m:
                idx = int(m.group(1))
                op = m.group(2)
                name = m.group(3).strip()
                events.append(("node", idx, op, name))

    if not events:
        return {"error": "no sync logger events found"}

    graphs = []
    cur = []
    last_idx = -1
    for ev in events:
        if ev[0] == "node":
            if last_idx > 100 and ev[1] < last_idx - 100:
                if cur:
                    graphs.append(cur)
                cur = []
            last_idx = ev[1]
        cur.append(ev)
    if cur:
        graphs.append(cur)

    g = graphs[-1]
    sync_count = sum(1 for e in g if e[0] == "sync")
    node_count = sum(1 for e in g if e[0] == "node")

    waves = []
    cur_wave = []
    for ev in g:
        if ev[0] == "sync":
            if cur_wave:
                waves.append(cur_wave)
                cur_wave = []
        else:
            cur_wave.append(ev)
    if cur_wave:
        waves.append(cur_wave)

    wave_hist = Counter()
    for w in waves:
        sz = len(w)
        if sz == 1:
            wave_hist["size_1"] += 1
        elif sz == 2:
            wave_hist["size_2"] += 1
        elif sz <= 4:
            wave_hist["size_3_4"] += 1
        else:
            wave_hist["size_5_plus"] += 1

    transitions = Counter()
    wave_patterns = Counter()
    for i in range(len(waves) - 1):
        w0 = waves[i]
        w1 = waves[i + 1]
        transitions[f"{w0[-1][2]} -> {w1[0][2]}"] += 1
        p0 = "+".join(e[2] for e in w0[:6]) + (f"(+{len(w0)-6})" if len(w0) > 6 else "")
        p1 = "+".join(e[2] for e in w1[:6]) + (f"(+{len(w1)-6})" if len(w1) > 6 else "")
        wave_patterns[f"[{p0}] -> [{p1}]"] += 1

    def fmt_ev(e):
        return "sync" if e[0] == "sync" else f"{e[1]:4d} {e[2]} {e[3]}"

    gdn_slice = []
    for i, e in enumerate(g):
        if e[0] == "node" and e[2] == "GATED_DELTA_NET":
            lo = max(0, i - 35)
            hi = min(len(g), i + 25)
            gdn_slice = [fmt_ev(x) for x in g[lo:hi]]
            break

    attn_moe_slice = []
    for i, e in enumerate(g):
        if e[0] == "node" and e[2] == "FLASH_ATTN_EXT":
            lo = max(0, i - 25)
            hi = min(len(g), i + 55)
            attn_moe_slice = [fmt_ev(x) for x in g[lo:hi]]
            break

    return {
        "graphs_captured": len(graphs),
        "last_graph_nodes": node_count,
        "last_graph_syncs": sync_count,
        "num_waves": len(waves),
        "avg_nodes_per_wave": round(node_count / len(waves), 2) if waves else 0.0,
        "wave_size_histogram": dict(wave_hist),
        "top_25_transitions": [{"transition": k, "count": v} for k, v in transitions.most_common(25)],
        "top_25_wave_patterns": [{"pattern": k, "count": v} for k, v in wave_patterns.most_common(25)],
        "sample_gdn_layer": gdn_slice,
        "sample_attn_moe_layer": attn_moe_slice,
    }


def run_sync_logger_suite():
    out = {}
    for key, args in [("pp1", ["-p", "1", "-n", "0"]), ("pp3", ["-p", "3", "-n", "0"])]:
        wait_idle()
        env = os.environ.copy()
        env.pop("GGML_VK_PERF_LOGGER", None)
        env["GGML_VK_SYNC_LOGGER"] = "1"
        p = subprocess.run(
            [BENCH, "-m", STOCK, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024"] + args + ["-r", "1"],
            env=env, capture_output=True, text=True, check=True,
        )
        parsed = parse_sync_log(p.stdout + "\n" + p.stderr)
        out[key] = parsed
        print(
            f"[sync stock {key}] nodes={parsed.get('last_graph_nodes')} syncs={parsed.get('last_graph_syncs')} "
            f"waves={parsed.get('num_waves')} avg_wave={parsed.get('avg_nodes_per_wave')}",
            flush=True,
        )
    return out


def run_mtp_canon5_budget(baseline_promoted: dict):
    results = {}
    init_trace = []
    for dmax, target_key in [(0, "pp1"), (1, "pp2"), (2, "pp3")]:
        wait_idle()
        env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
        args = [
            "-m", PROMOTED, "--device", "Vulkan1", "-ngl", "999",
            "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
            "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
            "--backend-sampling",
        ]
        if dmax > 0:
            args += [
                "-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0",
            ]
        if dmax == 2:
            args += ["--verbose"]
        log_p = OUT_DIR / f"tmp_8a1_c5_d{dmax}.log"
        srv = start_server("vk", args, log_p, port=18080, extra_env=env, wait_timeout=240)
        per_prompt = []
        tgs = []
        tot_pn = 0
        tot_pms = 0.0
        tot_dn = 0
        tot_da = 0
        try:
            srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
            for pname, msgs in PROMPTS:
                r = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=240)
                tim = r.get("timings", {})
                tps = float(tim.get("predicted_per_second", 0.0) or 0.0)
                pn = int(tim.get("predicted_n", 0) or 0)
                pms = float(tim.get("predicted_ms", 0.0) or 0.0)
                dn = int(tim.get("draft_n", 0) or 0)
                da = int(tim.get("draft_n_accepted", 0) or 0)
                tgs.append(tps)
                tot_pn += pn
                tot_pms += pms
                tot_dn += dn
                tot_da += da
                per_prompt.append({
                    "prompt": pname,
                    "predicted_per_second": round(tps, 2),
                    "predicted_n": pn,
                    "predicted_ms": round(pms, 2),
                    "draft_n": dn,
                    "draft_n_accepted": da,
                    "acc_rate": round(da / dn, 4) if dn else None,
                })
        finally:
            srv.stop()

        if dmax == 2 and log_p.exists():
            txt = log_p.read_text(errors="replace")
            pat = re.compile(
                r"(draft-mtp|is_mem_shared|chain_heads|dev_rows|n_mtp_layers|backend_chains|dvm|vocab_map|nextn|adding speculative|target h rows|MTP)",
                re.IGNORECASE,
            )
            init_trace = [ln.strip() for ln in txt.splitlines() if pat.search(ln)][:80]
        log_p.unlink(missing_ok=True)

        target_ms = baseline_promoted[target_key]["ms_per_batch"]
        if dmax > 0 and tot_dn > 0:
            rounds_est = tot_dn / float(dmax)
            toks_per_round = tot_pn / rounds_est
            ms_per_round = tot_pms / rounds_est
            overhead_ms = ms_per_round - target_ms
        else:
            rounds_est = float(tot_pn)
            toks_per_round = 1.0
            ms_per_round = (tot_pms / tot_pn) if tot_pn else 0.0
            overhead_ms = ms_per_round - target_ms

        rec = {
            "dmax": dmax,
            "target_batch_key": target_key,
            "target_batch_ms": target_ms,
            "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
            "weighted_tg_tps": round(tot_pn * 1000.0 / tot_pms, 2) if tot_pms else 0.0,
            "total_predicted_n": tot_pn,
            "total_predicted_ms": round(tot_pms, 2),
            "total_draft_n": tot_dn,
            "total_draft_n_accepted": tot_da,
            "acc_rate": round(tot_da / tot_dn, 4) if tot_dn else None,
            "rounds_est": round(rounds_est, 1),
            "tokens_per_round": round(toks_per_round, 4),
            "ms_per_round": round(ms_per_round, 3),
            "mtp_plus_host_overhead_ms": round(overhead_ms, 3),
            "peak_vram_mib": round(srv.peak_vram_mib, 1),
            "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
            "per_prompt": per_prompt,
        }
        results[f"dmax_{dmax}"] = rec
        print(
            f"[mtp dmax={dmax}] mean_tg={rec['mean_tg_tps']} acc={rec['acc_rate']} "
            f"ms/rnd={rec['ms_per_round']} tgt({target_key})={target_ms} ovhd={rec['mtp_plus_host_overhead_ms']}ms",
            flush=True,
        )
    return results, init_trace


def run_server_perf_dft_trace():
    wait_idle()
    env = {
        "LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3,
        "GGML_VK_PERF_LOGGER": "1",
    }
    args = [
        "-m", PROMOTED, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling",
        "-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
    ]
    log_p = OUT_DIR / "tmp_8a1_dft_perf.log"
    srv = None
    summary = {"captured_blocks": 0, "small_dft_blocks": [], "large_tgt_blocks_count": 0}
    try:
        srv = start_server("vk", args, log_p, port=18080, extra_env=env, wait_timeout=180)
        srv.chat([{"role": "user", "content": "Write a 3-line Python factorial function."}],
                 max_tokens=32, temperature=0.0, seed=42, timeout_s=60)
    except Exception as exc:
        summary["error"] = repr(exc)
    finally:
        if srv is not None:
            srv.stop()

    if log_p.exists():
        txt = log_p.read_text(errors="replace")
        raw_blocks = txt.split("Vulkan Timings:")[1:]
        summary["captured_blocks"] = len(raw_blocks)
        small_blocks = []
        large_count = 0
        sample_large = None
        for b in raw_blocks:
            parsed = parse_vulkan_timings_block(b)
            if parsed["total_dispatches"] == 0:
                continue
            if parsed["total_dispatches"] < 250 and parsed["total_ms"] < 15.0:
                small_blocks.append(parsed)
            else:
                large_count += 1
                sample_large = parsed
        summary["large_tgt_blocks_count"] = large_count
        summary["small_dft_blocks_count"] = len(small_blocks)
        if small_blocks:
            med_sorted = sorted(small_blocks, key=lambda x: x["total_ms"])
            summary["small_dft_total_ms_min"] = med_sorted[0]["total_ms"]
            summary["small_dft_total_ms_median"] = med_sorted[len(med_sorted) // 2]["total_ms"]
            summary["small_dft_total_ms_max"] = med_sorted[-1]["total_ms"]
            summary["small_dft_blocks_sample"] = small_blocks[-4:]
        if sample_large:
            summary["last_large_tgt_total_ms"] = sample_large["total_ms"]
            summary["last_large_tgt_dispatches"] = sample_large["total_dispatches"]
        print(
            f"[dft_perf] blocks={len(raw_blocks)} small_dft={len(small_blocks)} "
            f"large_tgt={large_count} dft_med_ms={summary.get('small_dft_total_ms_median')}",
            flush=True,
        )
    log_p.unlink(missing_ok=True)
    return summary


def main():
    t0 = time.time()
    print("=== Track 8A-1 Profiling Start ===", flush=True)
    data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "commit": subprocess.check_output(
            ["git", "-C", str(REPO_ROOT / "llama.cpp"), "rev-parse", "HEAD"], text=True
        ).strip(),
    }

    print("\n--- 1. Baseline llama-bench ---", flush=True)
    data["llama_bench_baseline"] = {
        "stock": run_llama_bench_baseline("stock", STOCK),
        "bf16_noiq1s": run_llama_bench_baseline("bf16_noiq1s", PROMOTED),
    }

    print("\n--- 2. GGML_VK_PERF_LOGGER=1 ---", flush=True)
    data["vk_perf_logger"] = {
        "stock": run_perf_logger_suite("stock", STOCK),
        "bf16_noiq1s": run_perf_logger_suite("bf16_noiq1s", PROMOTED),
    }

    print("\n--- 3. GGML_VK_SYNC_LOGGER=1 ---", flush=True)
    data["vk_sync_logger_stock"] = run_sync_logger_suite()

    print("\n--- 4. External MTP GGUF + canon5 budget + ctx_dft perf ---", flush=True)
    mtp_gguf = parse_gguf_summary(MTP_MXFP4)
    canon5_budget, init_trace = run_mtp_canon5_budget(data["llama_bench_baseline"]["bf16_noiq1s"])
    dft_perf = run_server_perf_dft_trace()
    data["mtp_budget"] = {
        "mtp_gguf": mtp_gguf,
        "init_trace": init_trace,
        "canon5_bf16_noiq1s": canon5_budget,
        "ctx_dft_perf_logger": dft_perf,
    }
    data["elapsed_s"] = round(time.time() - t0, 1)

    OUT_JSON.write_text(json.dumps(data, indent=2))
    print(f"\n=== Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} bytes) in {data['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
