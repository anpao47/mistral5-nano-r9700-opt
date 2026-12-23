#!/usr/bin/env python3
"""Verify Track 14A-1: GDN_WAB_FUSED NUM_ROWS=2 Wave64 unrolled optimization."""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OPT12_BIN = str(REPO_ROOT / "builds/mistral5-nano-opt12-rc1/bin/llama-server")
NEW_BIN = str(REPO_ROOT / "build-vk/bin/llama-server")
OUT_JSON = REPO_ROOT / "runs/phase14/track14a/14a1_verify.json"
KS = "GGML_VK_DISABLE_GDN_WAB_FUSE"

def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000: return v
        time.sleep(0.5)
    raise AssertionError("GPU busy")

def swap_used_mib():
    tot = free = 0
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("SwapTotal:"): tot = int(ln.split()[1])
        elif ln.startswith("SwapFree:"): free = int(ln.split()[1])
    return round((tot - free) / 1024.0, 1)

def run_canon5(bin_path, model_path, dmax, temp, extra_env, tag):
    wait_idle()
    sw0 = swap_used_mib()
    env = os.environ.copy()
    env.pop(KS, None)
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = DVM3
    env["LD_LIBRARY_PATH"] = str(Path(bin_path).parent) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env.update(extra_env)
    args = [bin_path, "-m", model_path, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling", "--host", "127.0.0.1", "--port", "18080"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p14_14a1_{tag}.log"); lp.unlink(missing_ok=True)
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
        chat([{"role": "user", "content": "Say ready."}], 16, 0.0)
        texts = []
        tot_tok = tot_ms = tot_dn = tot_da = 0.0
        for pname, pmsg in PROMPTS[:5]:
            r = chat(pmsg, 256, temp)
            msg = r["choices"][0]["message"]
            texts.append((msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or ""))
            tim = r.get("timings", {}) or {}
            tot_tok += tim.get("predicted_n", 0)
            tot_ms += tim.get("predicted_ms", 0)
            tot_dn += tim.get("draft_n", 0)
            tot_da += tim.get("draft_n_accepted", 0)
    finally:
        p.terminate()
        try: p.wait(timeout=15)
        except Exception: p.kill()
        lf.close(); lp.unlink(missing_ok=True)
    tps = (tot_tok / (tot_ms / 1000.0)) if tot_ms > 0 else 0.0
    acc = (tot_da / tot_dn) if tot_dn > 0 else None
    return {"tps": round(tps, 2), "acc": round(acc, 4) if acc is not None else None,
            "swap_delta_mib": round(max(0.0, swap_used_mib() - sw0), 1), "texts": texts}

def abba_vs_opt12(cell, model_path, dmax, temp):
    runs = {}
    for leg, bp in [("A1", OPT12_BIN), ("B1", NEW_BIN), ("B2", NEW_BIN), ("A2", OPT12_BIN)]:
        runs[leg] = run_canon5(bp, model_path, dmax, temp, {}, f"{cell}_{leg}")
        print("[ABBA]", cell, leg, "tps=", runs[leg]["tps"], "acc=", runs[leg]["acc"], "swap=", runs[leg]["swap_delta_mib"], flush=True)
    a_tps = 0.5 * (runs["A1"]["tps"] + runs["A2"]["tps"])
    b_tps = 0.5 * (runs["B1"]["tps"] + runs["B2"]["tps"])
    delta_pct = round(100.0 * (b_tps - a_tps) / a_tps, 2)
    parity = sum(1 for a, b in zip(runs["A1"]["texts"], runs["B1"]["texts"]) if a == b)
    out = {"opt12_tps": round(a_tps, 2), "new_tps": round(b_tps, 2), "delta_pct": delta_pct,
           "parity": f"{parity}/5", "acc_opt12": runs["A1"]["acc"], "acc_new": runs["B1"]["acc"],
           "swap_delta_mib": max(v["swap_delta_mib"] for v in runs.values()),
           "legs": {k: {kk: vv for kk, vv in v.items() if kk != "texts"} for k, v in runs.items()}}
    print("[ABBA-SUM]", cell, "opt12=", out["opt12_tps"], "new=", out["new_tps"], f"delta={delta_pct:+.2f}%", "parity=", out["parity"], "acc=", out["acc_opt12"], "->", out["acc_new"], flush=True)
    return out

def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "prof_before_us": {"d0": 216.54, "d2": 292.21},
        "prof_after_us":  {"d0": 122.63, "d2": 152.88},
        "tbo": {
            "ON":  {"MUL_MAT": "3698/3698 PASS", "SIGMOID": "29/29 PASS", "SOFTPLUS": "29/29 PASS"},
            "OFF": {"MUL_MAT": "3698/3698 PASS", "SIGMOID": "29/29 PASS", "SOFTPLUS": "29/29 PASS"},
        },
        "abba_vs_opt12": {},
    }
    for cell, mp, dmax, temp in [
        ("stock_d0_greedy", STOCK, 0, 0.0),
        ("stock_d2_greedy", STOCK, 2, 0.0),
        ("promoted_d0_greedy", PROMOTED, 0, 0.0),
        ("promoted_d2_greedy", PROMOTED, 2, 0.0),
    ]:
        data["abba_vs_opt12"][cell] = abba_vs_opt12(cell, mp, dmax, temp)
    ks_off = run_canon5(NEW_BIN, PROMOTED, 2, 0.0, {KS: "1"}, "ks_off")
    ks_on  = run_canon5(NEW_BIN, PROMOTED, 2, 0.0, {}, "ks_on")
    ks_par = sum(1 for a, b in zip(ks_off["texts"], ks_on["texts"]) if a == b)
    data["ks_parity_d2"] = {"parity": f"{ks_par}/5", "off_tps": ks_off["tps"], "on_tps": ks_on["tps"]}
    print("[KS-PARITY]", data["ks_parity_d2"], flush=True)
    OUT_JSON.write_text(json.dumps(data, indent=2) + "\n")
    print("Wrote", OUT_JSON, flush=True)

if __name__ == "__main__":
    main()
