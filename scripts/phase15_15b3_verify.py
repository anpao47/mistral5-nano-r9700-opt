#!/usr/bin/env python3
"""Track 15B-3A verify: MOE_DOWN_SUM tok-first (TBO ON/OFF, 5/5 parity, warm ABBA vs opt13-rc1)."""
import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

REPO = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
sys.path.insert(0, str(REPO / "scripts"))
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
BF16 = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
B_OLD = str(REPO / "builds/mistral5-nano-opt13-rc1/bin/llama-server")
B_NEW = str(REPO / "build-vk/bin/llama-server")
TBO = str(REPO / "build-vk/bin/test-backend-ops")
OUT = REPO / "runs/phase15/track15b/15b3_verify.json"

def run_tbo(env_extra):
    env = os.environ.copy(); env.update(env_extra)
    p = subprocess.run([TBO, "-b", "Vulkan1", "-o", "MUL_MAT_ID"], env=env, capture_output=True, text=True, timeout=600)
    txt = p.stdout + "\n" + p.stderr
    m = re.search(r"(\d+/\d+)\s+tests passed", txt)
    return {"passed": p.returncode == 0, "summary": m.group(1) if m else "unknown", "rc": p.returncode}

def run_canon5(bp, mp, dmax, temp, tag):
    env = os.environ.copy()
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = DVM3
    env["LD_LIBRARY_PATH"] = str(Path(bp).parent)
    args = [bp, "-m", mp, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling", "--host", "127.0.0.1", "--port", "18080"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path("/tmp/p15_15b3_%s.log" % tag); lf = open(lp, "w")
    p = subprocess.Popen(args, env=env, stdout=lf, stderr=lf)
    outs, tt, tm, dn, da = [], 0.0, 0.0, 0, 0
    try:
        for _ in range(300):
            try: urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=1); break
            except Exception: time.sleep(0.5)
        def chat(msgs, mt, t):
            req = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
                data=json.dumps({"messages": msgs, "max_tokens": mt, "temperature": t, "seed": 42}).encode(),
                headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=240).read())
        chat([{"role": "user", "content": "Say ready."}], 64, 0.0)
        for nm, msgs in PROMPTS[:5]:
            r = chat(msgs, 256, temp)
            m = r["choices"][0]["message"]
            outs.append((m.get("reasoning_content") or "") + "\n---\n" + (m.get("content") or ""))
            ti = r.get("timings", {}) or {}
            tt += ti.get("predicted_n", 0); tm += ti.get("predicted_ms", 0)
            dn += ti.get("draft_n", 0); da += ti.get("draft_n_accepted", 0)
    finally:
        p.terminate(); p.wait(timeout=15); lf.close(); lp.unlink(missing_ok=True)
    return {"tps": round(tt/(tm/1000.0), 2), "acc": round(da/dn, 4) if dn else 0.0, "outs": outs}

def abba(cname, mp, dmax, temp):
    runs = {}
    for leg, bp in [("A1", B_OLD), ("B1", B_NEW), ("B2", B_NEW), ("A2", B_OLD)]:
        runs[leg] = run_canon5(bp, mp, dmax, temp, "%s_%s" % (cname, leg))
        print("  [%s] %s: tps=%.2f acc=%.4f" % (cname, leg, runs[leg]["tps"], runs[leg]["acc"]), flush=True)
    at = 0.5*(runs["A1"]["tps"]+runs["A2"]["tps"]); bt = 0.5*(runs["B1"]["tps"]+runs["B2"]["tps"])
    par = sum(1 for i in range(5) if runs["A1"]["outs"][i] == runs["B1"]["outs"][i])
    for r in runs.values(): r.pop("outs", None)
    rec = {"old_tps": round(at, 2), "new_tps": round(bt, 2), "delta_pct": round((bt/at-1)*100, 2), "parity": "%d/5" % par, "runs": runs}
    print("[ABBA %s] %.2f -> %.2f (%+.2f%%) parity=%d/5" % (cname, at, bt, rec["delta_pct"], par), flush=True)
    return rec

def main():
    out = {
        "tbo_on": run_tbo({}),
        "tbo_off": run_tbo({"GGML_VK_DISABLE_MOE_N3_SCHED_OPT": "1"}),
        "abba": {
            "stock_d2_greedy": abba("stock_d2_greedy", STOCK, 2, 0.0),
            "stock_d2_sampled": abba("stock_d2_sampled", STOCK, 2, 0.6),
            "bf16_d2_greedy": abba("bf16_d2_greedy", BF16, 2, 0.0),
            "bf16_d2_sampled": abba("bf16_d2_sampled", BF16, 2, 0.6),
        }
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print("Wrote", OUT, "tbo:", out["tbo_on"], out["tbo_off"], flush=True)

if __name__ == "__main__":
    main()
