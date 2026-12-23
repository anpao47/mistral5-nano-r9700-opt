#!/usr/bin/env python3
"""Track 15D Gate 2b: warm ABBA vs frozen builds/mistral5-nano-opt13-rc1/bin/ across canon5 (8 cells)."""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BIN_OPT13 = str(REPO_ROOT / "builds/mistral5-nano-opt13-rc1/bin/llama-server")
BIN_OPT14 = str(REPO_ROOT / "build-vk/bin/llama-server")
OUT = REPO_ROOT / "runs/phase15/gate2/gate2_abba_vs_opt13.json"

def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError("GPU busy")

def swap_used_mib():
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("SwapTotal:"): tot = int(ln.split()[1])
        elif ln.startswith("SwapFree:"): free = int(ln.split()[1])
    return round((tot - free) / 1024.0, 1)

def run_canon5(bin_path, model_path, dmax, temp, tag):
    wait_idle()
    sw0 = swap_used_mib()
    env = os.environ.copy()
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = DVM3
    env["LD_LIBRARY_PATH"] = str(Path(bin_path).parent) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    args = [bin_path, "-m", model_path, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling", "--host", "127.0.0.1", "--port", "18080"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p15_abba_{tag}.log"); lp.unlink(missing_ok=True)
    lf = open(lp, "w")
    p = subprocess.Popen(args, env=env, stdout=lf, stderr=lf)
    try:
        for _ in range(300):
            if p.poll() is not None:
                raise RuntimeError(f"server died: {lp.read_text(errors='replace')[-500:]}")
            try:
                urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise TimeoutError("health timeout")
        def chat(msgs, max_tok, t):
            req = urllib.request.Request(
                "http://127.0.0.1:18080/v1/chat/completions",
                data=json.dumps({"messages": msgs, "max_tokens": max_tok, "temperature": t, "seed": 42}).encode(),
                headers={"Content-Type": "application/json"},
            )
            return json.loads(urllib.request.urlopen(req, timeout=240).read())
        chat([{"role": "user", "content": "Say ready."}], 64, 0.0)
        outs = {}
        tot_tok = tot_ms = tot_dn = tot_da = 0.0
        for pname, pmsg in PROMPTS[:5]:
            r = chat(pmsg, 256, temp)
            tim = r.get("timings", {}) or {}
            msg = r.get("choices", [{}])[0].get("message", {}) or {}
            outs[pname] = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
            tot_tok += tim.get("predicted_n", 0)
            tot_ms += tim.get("predicted_ms", 0)
            tot_dn += tim.get("draft_n", 0)
            tot_da += tim.get("draft_n_accepted", 0)
    finally:
        p.terminate()
        try: p.wait(timeout=15)
        except Exception: p.kill()
        lf.close()
        lp.unlink(missing_ok=True)
    sw1 = swap_used_mib()
    tps = (tot_tok / (tot_ms / 1000.0)) if tot_ms > 0 else 0.0
    acc = (tot_da / tot_dn) if tot_dn > 0 else 0.0
    return {"tps": round(tps, 2), "acc": round(acc, 4), "tok": tot_tok, "dn": tot_dn, "da": tot_da,
            "swap_delta_mib": round(max(0.0, sw1 - sw0), 1), "outs": outs}

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cells = [
        ("stock_d0_greedy", STOCK, 0, 0.0),
        ("stock_d0_sampled", STOCK, 0, 0.6),
        ("stock_d2_greedy", STOCK, 2, 0.0),
        ("stock_d2_sampled", STOCK, 2, 0.6),
        ("promoted_d0_greedy", PROMOTED, 0, 0.0),
        ("promoted_d0_sampled", PROMOTED, 0, 0.6),
        ("promoted_d2_greedy", PROMOTED, 2, 0.0),
        ("promoted_d2_sampled", PROMOTED, 2, 0.6),
    ]
    res = {}
    for cname, mpath, dmax, temp in cells:
        runs = {}
        for lbl, bp in [("A1", BIN_OPT13), ("B1", BIN_OPT14), ("B2", BIN_OPT14), ("A2", BIN_OPT13)]:
            runs[lbl] = run_canon5(bp, mpath, dmax, temp, f"{cname}_{lbl}")
            print(f"  [{cname}] {lbl}: tps={runs[lbl]['tps']} acc={runs[lbl]['acc']} swap={runs[lbl]['swap_delta_mib']}", flush=True)
        a_tps = 0.5 * (runs["A1"]["tps"] + runs["A2"]["tps"])
        b_tps = 0.5 * (runs["B1"]["tps"] + runs["B2"]["tps"])
        pct = (b_tps - a_tps) / a_tps * 100.0 if a_tps > 0 else 0.0
        exact = sum(1 for k in runs["A1"]["outs"] if runs["A1"]["outs"][k] == runs["B1"]["outs"][k])
        res[cname] = {
            "opt13_tps": round(a_tps, 2), "opt14_tps": round(b_tps, 2), "delta_pct": round(pct, 2),
            "opt13_acc": runs["A1"]["acc"], "opt14_acc": runs["B1"]["acc"],
            "parity": f"{exact}/5", "exact": exact,
            "swap_max_delta": max(r["swap_delta_mib"] for r in runs.values()),
            "runs": {k: {rk: rv for rk, rv in v.items() if rk != "outs"} for k, v in runs.items()},
        }
        print(f"[ABBA] {cname}: {a_tps:.2f} -> {b_tps:.2f} ({pct:+.2f}%) parity={exact}/5 acc={runs['A1']['acc']}->{runs['B1']['acc']}", flush=True)
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    print(f"SAVED {OUT}", flush=True)

if __name__ == "__main__":
    main()
