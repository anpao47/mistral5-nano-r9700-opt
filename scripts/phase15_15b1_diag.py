#!/usr/bin/env python3
"""Track 15B-1 diagnostic: isolate d0 n=1 GDN_POST_EPILOGUE & GDP_QKV_CONV_SILU anomaly."""
import json, re, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

MP = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OUT = REPO_ROOT / "runs/phase15/track15b/15b1_diag.json"
OP_RE = re.compile(r"^(.+?):\s+(\d+)\s+x\s+([\d.]+)\s+us\s+=\s+([\d.]+)\s+us(?:\s+\((.+)\))?\s*$")

def run_prof(tag, extra_env, dmax=0):
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    env.update(extra_env)
    args = ["-m", MP, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p15_15b1_{tag}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        r = srv.chat(PROMPTS[0][1], max_tokens=128, temperature=0.0, seed=42, timeout_s=240)
        t = r.get("timings", {}) or {}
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
        steady = [b for b in blocks if sum(c for n, c, _, _ in b["ops"] if "GDN" in n or "GDP" in n or "GATED_DELTA" in n) >= 20 and b["total_us"] < 30000]
    else:
        steady = [b for b in blocks if any("n=3" in n and "k=3072" in n for n, _, _, _ in b["ops"]) and b["total_us"] < 35000]
    n = len(steady)
    tot = sum(b["total_us"] for b in steady) / max(1, n)
    ops = defaultdict(lambda: [0, 0.0])
    for b in steady:
        for nm, c, _, u in b["ops"]:
            ops[nm][0] += c; ops[nm][1] += u
    pred_tps = t.get("predicted_per_second", 0.0)
    print(f"=== {tag} (pred_tps={pred_tps:.2f}, n_blocks={n}, mean_tot={tot:.1f} us) ===", flush=True)
    sel = {}
    for k, (c, u) in sorted(ops.items(), key=lambda kv: -kv[1][1]):
        if any(s in k for s in ["GDN_POST_EPILOGUE", "GDP_QKV_CONV_SILU", "GDN_WAB_FUSED", "GDN_PAD_FUSED", "GDN_REPLAY", "GATED_DELTA_NET", "RMS_NORM+SCALE", "MUL+ADD", "q8_0 m=3072", "q8_0 m=768", "MOE_DOWN_SUM", "MMID_IQ_W32"]):
            sel[k] = {"cnt": round(c/max(1,n), 2), "us": round(u/max(1,n), 2), "us_per_call": round(u/max(1,c), 3)}
            print(f"  {c/max(1,n):5.1f}x {u/max(1,n):7.2f} us ({u/max(1,c):5.2f} us/call) | {k}", flush=True)
    return {"pred_tps": round(pred_tps, 2), "pred_ms": round(t.get("predicted_ms", 0.0), 2), "n_blocks": n, "mean_tot_us": round(tot, 2), "selected_ops": sel}

def main():
    res = {}
    res["d0_nolog"] = run_prof("d0_nolog", {}, dmax=0)
    res["d0_serial"] = run_prof("d0_serial", {"GGML_VK_PERF_LOGGER": "1"}, dmax=0)
    res["d0_conc"] = run_prof("d0_conc", {"GGML_VK_PERF_LOGGER": "1", "GGML_VK_PERF_LOGGER_CONCURRENT": "1"}, dmax=0)
    res["d0_serial_nofine"] = run_prof("d0_serial_nofine", {"GGML_VK_PERF_LOGGER": "1", "GGML_VK_DISABLE_FINE_SYNC": "1"}, dmax=0)
    res["d2_serial"] = run_prof("d2_serial", {"GGML_VK_PERF_LOGGER": "1"}, dmax=2)
    res["d2_conc"] = run_prof("d2_conc", {"GGML_VK_PERF_LOGGER": "1", "GGML_VK_PERF_LOGGER_CONCURRENT": "1"}, dmax=2)
    OUT.write_text(json.dumps(res, indent=2))
    print(f"Wrote {OUT}", flush=True)

if __name__ == "__main__":
    main()
