#!/usr/bin/env python3
"""Quick 15B-2/15B-3 profiler: logs q8_0, MMID_IQ_W32, and MOE_DOWN_SUM timings on d2_greedy."""
import json, os, re, subprocess, sys, time, urllib.request
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

MP = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OP_RE = re.compile(r"^(.+?):\s+(\d+)\s+x\s+([\d.]+)\s+us\s+=\s+([\d.]+)\s+us(?:\s+\((.+)\))?\s*$")

def run(tag, bin_path, extra_env=None, n_tok=128):
    env = os.environ.copy()
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = DVM3
    env["GGML_VK_PERF_LOGGER"] = "1"
    env["LD_LIBRARY_PATH"] = str(Path(bin_path).parent) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if extra_env:
        env.update(extra_env)
    args = [bin_path, "-m", MP, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling", "--host", "127.0.0.1", "--port", "18080",
            "-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0"]
    lp = Path("/tmp/p15_qp_%s.log" % tag); lp.unlink(missing_ok=True)
    lf = open(lp, "w")
    p = subprocess.Popen(args, env=env, stdout=lf, stderr=lf)
    try:
        for _ in range(300):
            if p.poll() is not None:
                raise RuntimeError(lp.read_text(errors="replace")[-500:])
            try:
                urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        def chat(msgs, mt):
            req = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
                data=json.dumps({"messages": msgs, "max_tokens": mt, "temperature": 0.0, "seed": 42}).encode(),
                headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=240).read())
        chat([{"role": "user", "content": "Say ready."}], 16)
        r = chat(PROMPTS[0][1], n_tok)
        t = r.get("timings", {}) or {}
    finally:
        p.terminate()
        try: p.wait(timeout=15)
        except Exception: p.kill()
        lf.close()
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
    tv = [b for b in blocks if any("n=3" in nm and "k=3072" in nm for nm, _, _, _ in b["ops"]) and sum(c for nm, c, _, _ in b["ops"] if "GDN_PAD_FUSED" in nm) >= 20 and b["total_us"] < 35000]
    dr = [b for b in blocks if any("mxfp4" in nm for nm, _, _, _ in b["ops"]) and b["total_us"] < 3000]
    def agg(bs):
        n = len(bs)
        tot = sum(b["total_us"] for b in bs) / max(1, n)
        ops = defaultdict(lambda: [0, 0.0])
        for b in bs:
            for nm, c, _, u in b["ops"]:
                ops[nm][0] += c; ops[nm][1] += u
        return n, tot, {k: (c/max(1,n), u/max(1,n), u/max(1,c)) for k, (c, u) in ops.items()}
    nt, tt, ot = agg(tv)
    nd, td, od = agg(dr)
    print("=== %s | tv_n=%d tv_tot=%.1f us | dr_n=%d dr_tot=%.1f us | pred_tps=%.2f ===" % (
        tag, nt, tt, nd, td, t.get("predicted_per_second", 0.0)), flush=True)
    for nm, (c, u, uc) in sorted(ot.items(), key=lambda kv: -kv[1][1]):
        if any(k in nm for k in ["q8_0", "MMID_IQ_W32", "MOE_DOWN_SUM"]):
            print("  [TV] %5.2fx %7.2f us (%6.2f us/c) | %s" % (c, u, uc, nm), flush=True)
    q8d = sum(u for nm, (c, u, uc) in od.items() if "q8_0" in nm)
    print("  [DR] q8_0_total=%.2f us" % q8d, flush=True)
    for nm, (c, u, uc) in sorted(od.items(), key=lambda kv: -kv[1][1]):
        if "q8_0" in nm:
            print("  [DR] %5.2fx %7.2f us (%6.2f us/c) | %s" % (c, u, uc, nm), flush=True)

if __name__ == "__main__":
    tag = sys.argv[1]
    bp = sys.argv[2]
    extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    run(tag, bp, extra)
