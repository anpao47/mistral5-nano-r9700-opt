#!/usr/bin/env python3
"""Warmup-excluded steady-state Vulkan perf profiler for Phase 12 (d0_greedy, d0_sampled, d2_greedy, d2_sampled)."""
import argparse, json, re, sys, time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OP_RE = re.compile(r"^(.+?):\s+(\d+)\s+x\s+([\d.]+)\s+us\s+=\s+([\d.]+)\s+us(?:\s+\((.+)\))?\s*$")

def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000: return v
        time.sleep(0.5)

def parse_blocks(log_text):
    blocks, cur = [], None
    for raw in log_text.splitlines():
        ln = raw.strip()
        if ln == "Vulkan Timings:":
            if cur is not None: blocks.append(cur)
            cur = {"ops": [], "total_us": 0.0}
            continue
        if cur is None: continue
        if ln.startswith("Total time:"):
            m = re.search(r"([\d.]+)\s*us", ln)
            if m: cur["total_us"] = float(m.group(1))
            blocks.append(cur); cur = None; continue
        m = OP_RE.match(ln)
        if m:
            cur["ops"].append((m.group(1).strip(), int(m.group(2)), float(m.group(3)), float(m.group(4))))
    if cur is not None and cur["ops"]: blocks.append(cur)
    return blocks

def summarize(blocks):
    if not blocks: return {"n_blocks": 0, "mean_step_us": 0.0, "top_ops": [], "top_details": []}
    n = len(blocks)
    by_op = defaultdict(lambda: [0, 0.0])
    by_det = defaultdict(lambda: [0, 0.0, []])
    tot_sum = 0.0
    for b in blocks:
        tot_sum += b["total_us"] or sum(x[3] for x in b["ops"])
        for nm, c, avg, us in b["ops"]:
            op = nm.split(" ", 1)[0]
            by_op[op][0] += c; by_op[op][1] += us
            by_det[nm][0] += c; by_det[nm][1] += us; by_det[nm][2].append(avg)
    mean_us = tot_sum / n
    top_ops = [{"op": k, "cnt": round(c/n, 2), "us": round(u/n, 2), "pct": round(100*u/tot_sum, 2)}
               for k, (c, u) in sorted(by_op.items(), key=lambda kv: -kv[1][1])[:25]]
    top_det = [{"name": k, "cnt": round(c/n, 2), "us": round(u/n, 2), "pct": round(100*u/tot_sum, 2),
                "med_avg_us": round(sorted(a)[len(a)//2], 2)}
               for k, (c, u, a) in sorted(by_det.items(), key=lambda kv: -kv[1][1])[:35]]
    return {"n_blocks": n, "mean_step_us": round(mean_us, 2), "top_ops": top_ops, "top_details": top_det}

def run_case(name, dmax, temp, max_tok=128):
    wait_idle()
    env = {"GGML_VK_PERF_LOGGER": "1", "LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    args = ["-m", PROMOTED, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p15_prof_{name}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        r = srv.chat(PROMPTS[0][1], max_tokens=max_tok, temperature=temp, seed=42, timeout_s=240)
        tim = r.get("timings", {}) or {}
    finally:
        srv.stop()
    txt = lp.read_text(errors="replace"); lp.unlink(missing_ok=True)
    blocks = parse_blocks(txt)
    if dmax == 0:
        # Exclude prefill/warmup blocks: keep blocks with ~32 GDN ops and total_us < 30ms
        steady = [b for b in blocks if sum(c for n, c, _, _ in b["ops"] if "GDN_PAD_FUSED" in n or "GATED_DELTA_NET" in n) >= 20 and b["total_us"] < 30000]
        if len(steady) > 5: steady = steady[3:]
        res = {"timings": tim, "target": summarize(steady)}
    else:
        tgt = [b for b in blocks if sum(c for n, c, _, _ in b["ops"] if "GDN_PAD_FUSED" in n or "GATED_DELTA_NET" in n) >= 20]
        # Steady-state verify(n=3) only: exclude prefill/warmup and n!=3 blocks via total_us < 25ms
        tgt3 = [b for b in tgt if b["total_us"] < 25000 and any("GDN_PAD_FUSED" in n and c == 32 for n, c, _, _ in b["ops"])]
        if len(tgt3) > 5: tgt3 = tgt3[2:]
        dft = [b for b in blocks if sum(c for n, c, _, _ in b["ops"] if "GDN_PAD_FUSED" in n or "GATED_DELTA_NET" in n) < 5 and b["total_us"] < 2500]
        if len(dft) > 5: dft = dft[3:]
        # Check q4_K m=12288 health
        q4k = [avg for b in tgt3 for nm, c, avg, _ in b["ops"] if "q4_K" in nm and "12288" in nm]
        q4k_s = sorted(q4k)
        res = {"timings": tim, "target_verify_n3": summarize(tgt3), "draft_step": summarize(dft),
               "q4k_m12288": {"n": len(q4k_s), "med_us": round(q4k_s[len(q4k_s)//2], 2) if q4k_s else None,
                              "min_us": round(q4k_s[0], 2) if q4k_s else None, "max_us": round(q4k_s[-1], 2) if q4k_s else None}}
    print(f"=== {name} ===", flush=True)
    if dmax == 0:
        s = res["target"]
        print(f"  n={s['n_blocks']} mean={s['mean_step_us']} us", flush=True)
        for op in s["top_ops"][:12]: print(f"    {op}", flush=True)
    else:
        s = res["target_verify_n3"]
        print(f"  target_verify n={s['n_blocks']} mean={s['mean_step_us']} us | q4k={res['q4k_m12288']}", flush=True)
        for op in s["top_ops"][:15]: print(f"    {op}", flush=True)
        d = res["draft_step"]
        print(f"  draft_step n={d['n_blocks']} mean={d['mean_step_us']} us", flush=True)
        for op in d["top_ops"][:8]: print(f"    {op}", flush=True)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = {"model": PROMOTED, "results": {}}
    for name, dmax, temp in [("d0_greedy", 0, 0.0), ("d0_sampled", 0, 0.6), ("d2_greedy", 2, 0.0), ("d2_sampled", 2, 0.6)]:
        out["results"][name] = run_case(name, dmax, temp)
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {p}", flush=True)

if __name__ == "__main__":
    main()
