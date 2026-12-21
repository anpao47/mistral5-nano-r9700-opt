#!/usr/bin/env python3
"""Track 9A-1 profiling: live canon5 MTP verify n=3 (lm_head!), llama-bench perf-logger, GDDR6 BW, and sync-logger."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4
from phase8_8a1_profile import parse_vulkan_timings_block, parse_sync_log

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BENCH = str(REPO_ROOT / "build-vk/bin/llama-bench")
OUT_DIR = REPO_ROOT / "runs/phase9/track9a"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "verify_profile.json"


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def run_live_mtp_perf():
    """Capture GGML_VK_PERF_LOGGER=1 on live llama-server MTP verify (dmax=2) for BF16NoIQ1S."""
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
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
    ]
    log_p = Path("/tmp/phase9_9a1_mtp_perf.log")
    log_p.unlink(missing_ok=True)
    srv = start_server("vk", args, log_p, port=18080, extra_env=env, wait_timeout=240)
    gen_info = {}
    try:
        pname, msgs = PROMPTS[0]
        r = srv.chat(msgs, max_tokens=28, temperature=0.0, seed=42, timeout_s=240)
        tim = r.get("timings", {})
        gen_info = {
            "prompt": pname,
            "predicted_n": tim.get("predicted_n"),
            "predicted_ms": tim.get("predicted_ms"),
            "predicted_per_second": tim.get("predicted_per_second"),
            "draft_n": tim.get("draft_n"),
            "draft_n_accepted": tim.get("draft_n_accepted"),
            "peak_vram_mib": round(srv.peak_vram_mib, 1),
        }
    finally:
        srv.stop()

    raw = log_p.read_text(errors="replace") if log_p.exists() else ""
    log_p.unlink(missing_ok=True)
    blocks = raw.split("Vulkan Timings:")
    parsed_blocks = []
    for idx, blk in enumerate(blocks[1:], start=1):
        # Trim trailing non-timing sections if any
        cut = blk.split("Vulkan Timings")[0]
        p = parse_vulkan_timings_block(cut)
        if p["total_ms"] > 0 and p["total_dispatches"] > 0:
            # Find output.weight / m=262144 entries
            lm_head_hits = [o for o in p["top_30"] if "262144" in o["name"]]
            parsed_blocks.append({
                "block_idx": idx,
                "total_ms": p["total_ms"],
                "total_dispatches": p["total_dispatches"],
                "lm_head_hits": lm_head_hits,
                "top_15": p["top_30"][:15],
                "moe_total_ms": p["moe_mmid_summary"]["total_ms"],
            })

    # Separate target verify blocks (~12-20 ms, ~900+ dispatches) from MTP draft blocks (~0.4-3 ms)
    verify_blocks = [b for b in parsed_blocks if b["total_dispatches"] >= 400 and b["total_ms"] < 100.0]
    draft_blocks = [b for b in parsed_blocks if b["total_dispatches"] < 400 and b["total_ms"] < 10.0]
    # Pick a representative n=3 verify block (if any) and summarize lm_head shapes
    lm_head_summary = []
    for b in parsed_blocks:
        for h in b["lm_head_hits"]:
            lm_head_summary.append({
                "block_idx": b["block_idx"],
                "block_total_ms": b["total_ms"],
                "block_dispatches": b["total_dispatches"],
                **h,
            })

    out = {
        "gen_info": gen_info,
        "num_timing_blocks": len(parsed_blocks),
        "num_verify_blocks": len(verify_blocks),
        "num_draft_blocks": len(draft_blocks),
        "lm_head_all_blocks": lm_head_summary,
        "last_3_verify_blocks": verify_blocks[-3:],
        "last_3_draft_blocks": draft_blocks[-3:],
    }
    print(f"[live_mtp_perf] gen={gen_info} blocks={len(parsed_blocks)} verify={len(verify_blocks)} draft={len(draft_blocks)}", flush=True)
    for lh in lm_head_summary[-8:]:
        print(f"  [lm_head] blk={lh['block_idx']} tot={lh['block_total_ms']}ms disp={lh['block_dispatches']} -> {lh['name']} : {lh['avg_ms']}ms", flush=True)
    return out


def compute_bw_estimates(perf_block):
    """Estimate GDDR6 effective GB/s for key dense and MoE kernels (assuming 0.6875 B/elem for q5_K, ~0.258 B/elem iq2_xxs, ~0.289 B/elem iq2_xs, ~0.320 B/elem iq2_s, ~0.328 B/elem q2_K)."""
    bpw = {
        "q5_K": 176.0 / 256.0,
        "q4_K": 144.0 / 256.0,
        "q6_K": 210.0 / 256.0,
        "q8_0": 34.0 / 32.0,
        "iq2_xxs": 66.0 / 256.0,
        "iq2_xs": 74.0 / 256.0,
        "iq2_s": 82.0 / 256.0,
        "q2_K": 84.0 / 256.0,
    }
    res = []
    for o in perf_block["top_30"]:
        name = o["name"]
        m_q = re.search(r"(q5_K|q4_K|q6_K|q8_0|iq2_xxs|iq2_xs|iq2_s|q2_K)\s+m=(\d+)\s+n=(\d+)\s+k=(\d+)", name)
        if not m_q or o["avg_ms"] <= 0:
            continue
        qt, m, n, k = m_q.group(1), int(m_q.group(2)), int(m_q.group(3)), int(m_q.group(4))
        # Weight bytes read per dispatch (for MMID, each active expert n=10 reads 1 expert matrix per token in batch)
        bm = re.search(r"batch=(\d+)", name)
        batch = int(bm.group(1)) if bm else 1
        if "MUL_MAT_ID" in name:
            # Upper-bound weight bytes assuming unique experts per token
            bytes_rd = m * k * bpw[qt] * n * batch
        elif "MUL_MAT_VEC_DUAL" in name:
            bytes_rd = 2 * m * k * bpw[qt]
        elif "MUL_MAT_VEC_TRIPLE" in name:
            # handled loosely
            bytes_rd = m * k * bpw[qt] * 3
        else:
            bytes_rd = m * k * bpw[qt]
        gbps = (bytes_rd / 1e9) / (o["avg_ms"] / 1e3)
        res.append({
            "name": name,
            "count": o["count"],
            "avg_ms": o["avg_ms"],
            "total_ms": o["total_ms"],
            "est_weight_mb": round(bytes_rd / 1e6, 2),
            "eff_gbps_max": round(gbps, 1),
            "pct_of_640": round(100.0 * gbps / 640.0, 1),
        })
    return res


def run_bench_perf(model_name: str, model_path: str, cfgs):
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
            raise RuntimeError(f"No Vulkan Timings for {model_name}/{key}")
        parsed = parse_vulkan_timings_block(blocks[-1])
        parsed["bw_estimates"] = compute_bw_estimates(parsed)
        out[key] = parsed
        print(
            f"[perf {model_name} {key}] total={parsed['total_ms']}ms disp={parsed['total_dispatches']} "
            f"moe={parsed['moe_mmid_summary']['total_ms']}ms ({parsed['moe_mmid_summary']['pct']}%)",
            flush=True,
        )
    return out


def run_sync_logger(model_path: str, cfgs):
    out = {}
    for key, args in cfgs:
        wait_idle()
        env = os.environ.copy()
        env["GGML_VK_SYNC_LOGGER"] = "1"
        p = subprocess.run(
            [BENCH, "-m", model_path, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024"] + args + ["-r", "1"],
            env=env, capture_output=True, text=True, check=True,
        )
        parsed = parse_sync_log(p.stdout + "\n" + p.stderr)
        out[key] = parsed
        print(
            f"[sync {key}] nodes={parsed.get('last_graph_nodes')} syncs={parsed.get('last_graph_syncs')} "
            f"waves={parsed.get('num_waves')} top5={parsed.get('top_25_transitions', [])[:5]}",
            flush=True,
        )
    return out


def main():
    t0 = time.time()
    commit = subprocess.check_output(["git", "-C", str(REPO_ROOT / "llama.cpp"), "rev-parse", "HEAD"], text=True).strip()
    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "commit": commit,
    }
    out["live_mtp_perf_bf16"] = run_live_mtp_perf()
    out["vk_perf_logger"] = {
        "bf16_noiq1s": run_bench_perf("bf16_noiq1s", PROMOTED, [
            ("tg16",   ["-p", "0", "-n", "16"]),
            ("pp1",    ["-p", "1", "-n", "0"]),
            ("pp2",    ["-p", "2", "-n", "0"]),
            ("pp3",    ["-p", "3", "-n", "0"]),
            ("pp32",   ["-p", "32", "-n", "0"]),
            ("pp1024", ["-p", "1024", "-n", "0"]),
        ]),
        "stock": run_bench_perf("stock", STOCK, [
            ("tg16",   ["-p", "0", "-n", "16"]),
            ("pp3",    ["-p", "3", "-n", "0"]),
            ("pp1024", ["-p", "1024", "-n", "0"]),
        ]),
    }
    out["vk_sync_logger_bf16"] = run_sync_logger(PROMOTED, [
        ("pp1",  ["-p", "1", "-n", "0"]),
        ("pp3",  ["-p", "3", "-n", "0"]),
        ("tg16", ["-p", "0", "-n", "16"]),
    ])
    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"=== Wrote {OUT_JSON} ({out['elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
