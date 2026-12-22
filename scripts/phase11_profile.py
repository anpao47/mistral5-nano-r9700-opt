#!/usr/bin/env python3
"""Reusable GGML_VK_PERF_LOGGER=1 profiler for Phase 11 (d0_greedy, d0_sampled, d2_greedy_mtp)."""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OP_RE = re.compile(r"^(.+?):\s+(\d+)\s+x\s+([\d.]+)\s+us\s+=\s+([\d.]+)\s+us(?:\s+\((.+)\))?\s*$")


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return v
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def parse_blocks(log_text: str):
    blocks = []
    cur = None
    for raw in log_text.splitlines():
        ln = raw.strip()
        if ln == "Vulkan Timings:":
            if cur is not None:
                blocks.append(cur)
            cur = {"ops": [], "total_us": 0.0}
            continue
        if cur is None:
            continue
        if ln.startswith("Total time:"):
            m = re.search(r"([\d.]+)\s*us", ln)
            if m:
                cur["total_us"] = float(m.group(1))
            blocks.append(cur)
            cur = None
            continue
        m = OP_RE.match(ln)
        if m:
            cur["ops"].append((m.group(1).strip(), int(m.group(2)), float(m.group(4))))
    if cur is not None and cur["ops"]:
        blocks.append(cur)
    return blocks


def summarize(blocks):
    if not blocks:
        return {"n_blocks": 0, "mean_step_us": 0.0, "top_ops": [], "top_details": []}
    n = len(blocks)
    by_op = defaultdict(lambda: [0, 0.0])
    by_det = defaultdict(lambda: [0, 0.0])
    tot_sum = 0.0
    for b in blocks:
        tot_sum += b["total_us"] or sum(x[2] for x in b["ops"])
        for name, cnt, us in b["ops"]:
            op = name.split(" ", 1)[0]
            by_op[op][0] += cnt
            by_op[op][1] += us
            by_det[name][0] += cnt
            by_det[name][1] += us
    mean_us = tot_sum / n
    top_ops = [
        {"op": k, "count_per_step": round(c / n, 2), "us_per_step": round(u / n, 2),
         "pct_of_step": round(100.0 * u / tot_sum, 2) if tot_sum else 0.0}
        for k, (c, u) in sorted(by_op.items(), key=lambda kv: kv[1][1], reverse=True)[:25]
    ]
    top_det = [
        {"name": k, "count_per_step": round(c / n, 2), "us_per_step": round(u / n, 2),
         "pct_of_step": round(100.0 * u / tot_sum, 2) if tot_sum else 0.0}
        for k, (c, u) in sorted(by_det.items(), key=lambda kv: kv[1][1], reverse=True)[:30]
    ]
    return {"n_blocks": n, "mean_step_us": round(mean_us, 2), "mean_step_ms": round(mean_us / 1000.0, 3),
            "top_ops": top_ops, "top_details": top_det}


def run_case(name: str, dmax: int, req_extra: dict, max_toks: int):
    wait_idle()
    env = {"GGML_VK_PERF_LOGGER": "1", "LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    args = [
        "-m", PROMOTED, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling",
    ]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp",
                 "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p11_prof_{name}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    try:
        temp = req_extra.get("temperature", 0.0)
        extra = {k: v for k, v in req_extra.items() if k not in ("temperature", "seed")}
        r = srv.chat(PROMPTS[0][1], max_tokens=max_toks, temperature=temp, seed=42, timeout_s=240, extra=extra or None)
        tim = r.get("timings", {}) or {}
    finally:
        srv.stop()
    text = lp.read_text(errors="replace")
    lp.unlink(missing_ok=True)
    blocks = parse_blocks(text)
    # Skip initial prefill block(s)
    dec_blocks = [b for b in blocks[1:] if b["ops"]]
    # Count lmhead screen hits & full q5_K hits
    lm_hits = [op for b in dec_blocks for op in b["ops"] if "LMHEAD_SCREEN" in op[0]]
    full_lm = [op for b in dec_blocks for op in b["ops"] if "MUL_MAT_VEC q5_K m=262144" in op[0] and "LMHEAD_SCREEN" not in op[0]]
    rec = {
        "name": name, "dmax": dmax, "req_extra": req_extra, "timings": tim,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "idle_after_mib": round(wait_idle() / 1048576.0, 1),
        "total_blocks": len(blocks),
        "lmhead_screen_calls": sum(x[1] for x in lm_hits),
        "full_q5k_262k_calls": sum(x[1] for x in full_lm),
    }
    if dmax == 0:
        rec["summary"] = summarize(dec_blocks)
    else:
        tgt = [b for b in dec_blocks if any("MMID_IQ_W32" in op[0] or "MUL_MAT_VEC_TRIPLE" in op[0] for op in b["ops"])]
        dft = [b for b in dec_blocks if b not in tgt]
        rec["summary"] = {"target_verify": summarize(tgt), "mtp_draft": summarize(dft)}
    print(f"[{name}] blocks={len(blocks)} lm_screen={rec['lmhead_screen_calls']} full_262k={rec['full_q5k_262k_calls']} tg={tim.get('predicted_per_second', 0):.2f}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = {
        "model": PROMOTED,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "results": {
            "d0_greedy": run_case("d0_greedy", 0, {"temperature": 0.0}, 64),
            "d0_sampled": run_case("d0_sampled", 0, {"temperature": 0.7, "top_p": 0.95, "top_k": 40}, 64),
            "d2_greedy_mtp": run_case("d2_greedy_mtp", 2, {"temperature": 0.0}, 128),
        },
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {p}", flush=True)


if __name__ == "__main__":
    main()
