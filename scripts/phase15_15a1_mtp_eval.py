#!/usr/bin/env python3
"""Track 15A-1: Warm ABBA mtp-MXFP4 vs Unsloth mtp-Q8_0 (+ mtp-BF16 ceiling on stock)."""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT
from phase0_gate3_mtp import PROMPTS

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
BF16 = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
MTP_MX = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
MTP_Q8 = "/home/<user>/Models/mistral5-nano/unsloth-mtp/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
MTP_BF16 = "/home/<user>/Models/mistral5-nano/unsloth-mtp/mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BIN = str(REPO_ROOT / "builds/mistral5-nano-opt13-rc1/bin/llama-server")
OUT_ABBA = REPO_ROOT / "runs/phase15/track15a/15a1_mtp_q8_abba.json"
OUT_BF16 = REPO_ROOT / "runs/phase15/track15a/15a1_mtp_bf16_ceiling.json"

def wait_idle():
    for _ in range(60):
        if int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError("GPU busy")

def vram_mib():
    return round(int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) / 1048576.0, 1)

def swap_used_mib():
    tot = free = 0
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("SwapTotal:"): tot = int(ln.split()[1])
        elif ln.startswith("SwapFree:"): free = int(ln.split()[1])
    return round((tot - free) / 1024.0, 1)

def run_canon5(mp, mtp_path, dmax, temp, tag, ctx=16384):
    wait_idle()
    sw0 = swap_used_mib()
    env = os.environ.copy()
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = DVM3
    env["LD_LIBRARY_PATH"] = str(Path(BIN).parent) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    args = [BIN, "-m", mp, "--device", "Vulkan1", "-ngl", "999", "-c", str(ctx), "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling", "--host", "127.0.0.1", "--port", "18080",
            "-md", mtp_path, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path("/tmp/p15_15a1_%s.log" % tag); lp.unlink(missing_ok=True)
    fh = open(lp, "w")
    proc = subprocess.Popen(args, env=env, stdout=fh, stderr=subprocess.STDOUT)
    peak_vram = 0.0
    texts, tot_tok, tot_ms, acc, dn = [], 0.0, 0.0, 0, 0
    try:
        t0 = time.time()
        while time.time() - t0 < 300:
            peak_vram = max(peak_vram, vram_mib())
            if proc.poll() is not None:
                tail = lp.read_text(errors="replace")[-500:]
                raise RuntimeError("Server died (%s): %s" % (proc.returncode, tail))
            try:
                with urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise TimeoutError("Server health timeout")

        def chat(msgs, max_tokens, temperature):
            body = json.dumps({"messages": msgs, "max_tokens": max_tokens, "temperature": temperature, "seed": 42}).encode()
            req = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read().decode())

        chat(PROMPTS[0][1], 64, temp)
        peak_vram = max(peak_vram, vram_mib())
        for nm, msgs in PROMPTS[:5]:
            r = chat(msgs, 256, temp)
            peak_vram = max(peak_vram, vram_mib())
            msg = r["choices"][0]["message"]
            texts.append((msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or ""))
            t = r.get("timings", {}) or {}
            tot_tok += t.get("predicted_n", 0); tot_ms += t.get("predicted_ms", 0)
            acc += int(t.get("draft_n_accepted", 0) or 0); dn += int(t.get("draft_n", 0) or 0)
    finally:
        proc.terminate()
        try: proc.wait(timeout=15)
        except Exception: proc.kill(); proc.wait(timeout=5)
        fh.close(); lp.unlink(missing_ok=True)
    return {"tps": round(tot_tok / (tot_ms / 1000.0), 2), "acc": round(acc/dn, 4) if dn else None,
            "acc_n": acc, "draft_n": dn, "peak_vram_mib": peak_vram,
            "swap_delta_mib": round(max(0.0, swap_used_mib() - sw0), 1), "texts": texts}

def abba_cell(cell, mp, temp):
    runs = {}
    for leg, mtp in [("A1", MTP_MX), ("B1", MTP_Q8), ("B2", MTP_Q8), ("A2", MTP_MX)]:
        r = run_canon5(mp, mtp, 2, temp, "%s_%s" % (cell, leg))
        runs[leg] = r
        print("[ABBA %s] %s: tps=%.2f acc=%s (%d/%d) vram=%.1f swap=%.1f" % (
            cell, leg, r["tps"], r["acc"], r["acc_n"], r["draft_n"], r["peak_vram_mib"], r["swap_delta_mib"]), flush=True)
    at = 0.5 * (runs["A1"]["tps"] + runs["A2"]["tps"])
    bt = 0.5 * (runs["B1"]["tps"] + runs["B2"]["tps"])
    parity = sum(1 for i in range(5) if runs["A1"]["texts"][i] == runs["B1"]["texts"][i])
    for r in runs.values():
        r.pop("texts", None)
    return {"a_mean_tps": round(at, 2), "b_mean_tps": round(bt, 2), "delta_pct": round((bt/at - 1)*100, 2),
            "a_acc": runs["A1"]["acc"], "b_acc": runs["B1"]["acc"], "parity_a1_b1": "%d/5" % parity, "runs": runs}

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "q8"):
        out = {}
        for cell, mp, temp in [
            ("stock_d2_greedy", STOCK, 0.0),
            ("stock_d2_sampled", STOCK, 0.6),
            ("bf16_d2_greedy", BF16, 0.0),
            ("bf16_d2_sampled", BF16, 0.6),
        ]:
            out[cell] = abba_cell(cell, mp, temp)
        OUT_ABBA.write_text(json.dumps(out, indent=2))
        print("Wrote", OUT_ABBA, flush=True)
    if mode in ("all", "bf16"):
        assert Path(MTP_BF16).exists(), "Missing %s" % MTP_BF16
        out = {
            "stock_mxfp4_greedy": run_canon5(STOCK, MTP_MX, 2, 0.0, "ceil_mx_g", ctx=16384),
            "stock_bf16_greedy": run_canon5(STOCK, MTP_BF16, 2, 0.0, "ceil_bf16_g", ctx=16384),
            "stock_mxfp4_sampled": run_canon5(STOCK, MTP_MX, 2, 0.6, "ceil_mx_s", ctx=16384),
            "stock_bf16_sampled": run_canon5(STOCK, MTP_BF16, 2, 0.6, "ceil_bf16_s", ctx=16384),
        }
        p_g = sum(1 for i in range(5) if out["stock_mxfp4_greedy"]["texts"][i] == out["stock_bf16_greedy"]["texts"][i])
        for v in out.values():
            v.pop("texts", None)
        out["parity_greedy"] = "%d/5" % p_g
        OUT_BF16.write_text(json.dumps(out, indent=2))
        print("Wrote", OUT_BF16, json.dumps(out, indent=2), flush=True)

if __name__ == "__main__":
    main()
