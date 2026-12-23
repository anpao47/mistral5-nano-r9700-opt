#!/usr/bin/env python3
"""Verify Track 14B-1: F16 MoE router storage (ffn_gate_inp.weight F32->F16)."""
import json, os, re, subprocess, sys, time, urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

BASE = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
CAND = "/home/<user>/Models/mistral5-nano/phase14-custom/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S-F16Router.gguf"
EVAL_TXT = "/home/<user>/experiments/realtime1-mini-viability/calib/eval_wikitext_test.txt"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
PPL_BIN = str(REPO_ROOT / "build-vk/bin/llama-perplexity")
OUT_JSON = REPO_ROOT / "runs/phase14/track14b/14b1_f16router_verify.json"
OP_RE = re.compile(r"^(.+?):\s+(\d+)\s+x\s+([\d.]+)\s+us\s+=\s+([\d.]+)\s+us(?:\s+\((.+)\))?\s*$")

def wait_idle():
    for _ in range(60):
        if int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) < 524288000: return
        time.sleep(0.5)
    raise AssertionError("GPU busy")

def swap_used_mib():
    tot = free = 0
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("SwapTotal:"): tot = int(ln.split()[1])
        elif ln.startswith("SwapFree:"): free = int(ln.split()[1])
    return round((tot - free) / 1024.0, 1)

def run_ppl(tag, mp):
    wait_idle()
    cmd = [PPL_BIN, "-m", mp, "-ngl", "99", "-dev", "Vulkan1", "-fa", "on", "-c", "512", "--chunks", "25", "-f", EVAL_TXT]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    txt = p.stdout + "\n" + p.stderr
    assert p.returncode == 0, f"PPL failed: {txt[-800:]}"
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    assert m, f"PPL parse failed: {txt[-400:]}"
    rec = {"ppl": float(m.group(1)), "se": float(m.group(2))}
    print(f"[PPL {tag}] {rec}", flush=True)
    return rec

def prof_router(tag, mp, dmax):
    wait_idle()
    env = {"GGML_VK_PERF_LOGGER": "1", "LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    args = ["-m", mp, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p14_14b1_prof_{tag}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        srv.chat(PROMPTS[0][1], max_tokens=128, temperature=0.0, seed=42, timeout_s=240)
    finally:
        srv.stop()
    txt = lp.read_text(errors="replace"); lp.unlink(missing_ok=True)
    blocks, cur = [], None
    for raw in txt.splitlines():
        ln = raw.strip()
        if ln == "Vulkan Timings:":
            if cur: blocks.append(cur)
            cur = {"ops": [], "total_us": 0.0}; continue
        if cur is None: continue
        if ln.startswith("Total time:"):
            m = re.search(r"([\d.]+)\s*us", ln)
            if m: cur["total_us"] = float(m.group(1))
            blocks.append(cur); cur = None; continue
        m = OP_RE.match(ln)
        if m: cur["ops"].append((m.group(1).strip(), int(m.group(2)), float(m.group(3)), float(m.group(4))))
    if dmax == 0:
        steady = [b for b in blocks if sum(c for n, c, _, _ in b["ops"] if "GDN_PAD_FUSED" in n) >= 20 and b["total_us"] < 30000]
    else:
        steady = [b for b in blocks if any("n=3" in n and "k=3072" in n for n, _, _, _ in b["ops"]) and sum(c for n, c, _, _ in b["ops"] if "GDN_PAD_FUSED" in n) >= 20 and b["total_us"] < 35000]
    n = len(steady)
    tot = sum(b["total_us"] for b in steady) / max(1, n)
    ops = defaultdict(lambda: [0, 0.0])
    for b in steady:
        for nm, c, _, u in b["ops"]:
            if "m=512" in nm and "k=3072" in nm:
                ops[nm][0] += c; ops[nm][1] += u
    o_out = {k: {"cnt": round(c/max(1,n), 2), "us": round(u/max(1,n), 2)} for k, (c, u) in sorted(ops.items(), key=lambda kv: -kv[1][1])}
    rec = {"n_blocks": n, "mean_step_us": round(tot, 2), "router_us": round(sum(v["us"] for v in o_out.values()), 2), "ops": o_out, "peak_vram_mib": round(srv.peak_vram_mib, 1)}
    print(f"[PROF {tag}] step={rec['mean_step_us']} router={rec['router_us']} vram={rec['peak_vram_mib']} ops={list(o_out.items())}", flush=True)
    return rec

def run_canon5(mp, dmax, temp, tag):
    wait_idle()
    sw0 = swap_used_mib()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    args = ["-m", mp, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p14_14b1_{tag}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    texts, tot_tok, tot_ms, acc, dn = [], 0.0, 0.0, 0, 0
    try:
        srv.chat(PROMPTS[0][1], max_tokens=64, temperature=temp, seed=42, timeout_s=120)
        for nm, msgs in PROMPTS[:5]:
            r = srv.chat(msgs, max_tokens=256, temperature=temp, seed=42, timeout_s=180)
            msg = r["choices"][0]["message"]
            texts.append((msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or ""))
            t = r.get("timings", {}) or {}
            tot_tok += t.get("predicted_n", 0); tot_ms += t.get("predicted_ms", 0)
            acc += int(t.get("draft_n_accepted", 0) or 0); dn += int(t.get("draft_n", 0) or 0)
    finally:
        srv.stop(); lp.unlink(missing_ok=True)
    return {"tps": round(tot_tok / (tot_ms / 1000.0), 2), "acc": round(acc/dn, 4) if dn else None,
            "peak_vram_mib": round(srv.peak_vram_mib, 1), "swap_delta_mib": round(max(0.0, swap_used_mib()-sw0), 1), "texts": texts}

def abba(cell, dmax, temp):
    runs = {}
    for leg, mp in [("A1", BASE), ("B1", CAND), ("B2", CAND), ("A2", BASE)]:
        runs[leg] = run_canon5(mp, dmax, temp, f"{cell}_{leg}")
        print(f"[ABBA {cell}] {leg}: tps={runs[leg]['tps']} acc={runs[leg]['acc']} vram={runs[leg]['peak_vram_mib']}", flush=True)
    at = 0.5*(runs["A1"]["tps"] + runs["A2"]["tps"])
    bt = 0.5*(runs["B1"]["tps"] + runs["B2"]["tps"])
    dp = round(100.0*(bt - at)/at, 2)
    par = sum(1 for a, b in zip(runs["A1"]["texts"], runs["B1"]["texts"]) if a == b)
    out = {"base_tps": round(at, 2), "f16_tps": round(bt, 2), "delta_pct": dp, "parity": f"{par}/5",
           "acc_base": runs["A1"]["acc"], "acc_f16": runs["B1"]["acc"],
           "vram_base": runs["A1"]["peak_vram_mib"], "vram_f16": runs["B1"]["peak_vram_mib"],
           "legs": {k: {kk: vv for kk, vv in v.items() if kk != "texts"} for k, v in runs.items()}}
    print(f"[ABBA-SUM {cell}] base={out['base_tps']} f16={out['f16_tps']} delta={dp:+.2f}% parity={out['parity']} acc={out['acc_base']}->{out['acc_f16']}", flush=True)
    return out

def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    data["ppl"] = {"base": run_ppl("base", BASE), "f16router": run_ppl("f16router", CAND)}
    data["ppl"]["delta"] = round(data["ppl"]["f16router"]["ppl"] - data["ppl"]["base"]["ppl"], 4)
    print(f"[PPL DELTA] {data['ppl']['delta']:+.4f}", flush=True)
    data["prof"] = {
        "d0_base": prof_router("d0_base", BASE, 0),
        "d0_f16":  prof_router("d0_f16",  CAND, 0),
        "d2_base": prof_router("d2_base", BASE, 2),
        "d2_f16":  prof_router("d2_f16",  CAND, 2),
    }
    data["abba"] = {
        "d0_greedy":  abba("d0_greedy",  0, 0.0),
        "d2_greedy":  abba("d2_greedy",  2, 0.0),
        "d2_sampled": abba("d2_sampled", 2, 0.6),
    }
    OUT_JSON.write_text(json.dumps(data, indent=2) + "\n")
    print("Wrote", OUT_JSON, flush=True)

if __name__ == "__main__":
    main()
