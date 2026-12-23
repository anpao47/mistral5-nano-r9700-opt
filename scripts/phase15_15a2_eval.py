#!/usr/bin/env python3
"""Track 15A-2: Screen UD-IQ3_XXS selective MoE grafts on BF16NoIQ1S."""
import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

REPO_ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

BASE = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
SLICES = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/phase15_slices"
EVAL_TXT = "/home/<user>/experiments/realtime1-mini-viability/calib/eval_wikitext_test.txt"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BIN_DIR = str(REPO_ROOT / "builds/mistral5-nano-opt13-rc1/bin")
SRV_BIN = BIN_DIR + "/llama-server"
PPL_BIN = BIN_DIR + "/llama-perplexity"
OUT = REPO_ROOT / "runs/phase15/track15a/15a2_graft_eval.json"

CANDS = {
    "cand_d1_down101213_iq3s": "blk.10.ffn_down_exps.weight,blk.12.ffn_down_exps.weight,blk.13.ffn_down_exps.weight",
    "cand_d2_down_mid_iq3xxs": "blk.3.ffn_down_exps.weight,blk.4.ffn_down_exps.weight,blk.15.ffn_down_exps.weight,blk.17.ffn_down_exps.weight,blk.19.ffn_down_exps.weight,blk.22.ffn_down_exps.weight,blk.24.ffn_down_exps.weight,blk.25.ffn_down_exps.weight",
    "cand_u1_up_early_iq3xxs": "blk.3.ffn_up_exps.weight,blk.5.ffn_up_exps.weight,blk.8.ffn_up_exps.weight,blk.10.ffn_up_exps.weight,blk.12.ffn_up_exps.weight",
}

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

def run_ppl(tag, mp):
    wait_idle()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = BIN_DIR + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    cmd = [PPL_BIN, "-m", mp, "-ngl", "99", "-dev", "Vulkan1", "-fa", "on", "-c", "512", "--chunks", "25", "-f", EVAL_TXT]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    txt = p.stdout + "\n" + p.stderr
    assert p.returncode == 0, "PPL failed: " + txt[-800:]
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    assert m, "PPL parse failed: " + txt[-400:]
    rec = {"ppl": float(m.group(1)), "se": float(m.group(2))}
    print("[PPL %s] %s" % (tag, rec), flush=True)
    return rec

def run_canon5(tag, mp, temp, ctx=131072, np=2):
    wait_idle()
    sw0 = swap_used_mib()
    env = os.environ.copy()
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = DVM3
    env["LD_LIBRARY_PATH"] = BIN_DIR + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    args = [SRV_BIN, "-m", mp, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
            "-c", str(ctx), "-np", str(np), "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
            "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
            "--no-context-shift", "--cache-reuse", "0", "--slot-prompt-similarity", "0.50",
            "-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
            "--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32",
            "--backend-sampling", "--host", "127.0.0.1", "--port", "18080"]
    lp = Path("/tmp/p15_15a2_%s.log" % tag); lp.unlink(missing_ok=True)
    fh = open(lp, "w")
    proc = subprocess.Popen(args, env=env, stdout=fh, stderr=subprocess.STDOUT)
    peak = 0.0
    tot_tok, tot_ms, acc, dn = 0.0, 0.0, 0, 0
    try:
        t0 = time.time()
        while time.time() - t0 < 300:
            peak = max(peak, vram_mib())
            if proc.poll() is not None:
                raise RuntimeError("Server died: " + lp.read_text(errors="replace")[-600:])
            try:
                with urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=2) as r:
                    if r.status == 200: break
            except Exception:
                time.sleep(0.5)
        else:
            raise TimeoutError("Server health timeout")

        def chat(msgs, max_tokens):
            body = json.dumps({"messages": msgs, "max_tokens": max_tokens, "temperature": temp, "seed": 42}).encode()
            req = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read().decode())

        chat(PROMPTS[0][1], 64)
        peak = max(peak, vram_mib())
        for nm, msgs in PROMPTS[:5]:
            r = chat(msgs, 256)
            peak = max(peak, vram_mib())
            t = r.get("timings", {}) or {}
            tot_tok += t.get("predicted_n", 0); tot_ms += t.get("predicted_ms", 0)
            acc += int(t.get("draft_n_accepted", 0) or 0); dn += int(t.get("draft_n", 0) or 0)
    finally:
        proc.terminate()
        try: proc.wait(timeout=15)
        except Exception: proc.kill(); proc.wait(timeout=5)
        fh.close(); lp.unlink(missing_ok=True)
    rec = {
        "tps": round(tot_tok / (tot_ms / 1000.0), 2),
        "acc": round(acc / dn, 4) if dn else None,
        "acc_n": acc, "draft_n": dn,
        "peak_vram_mib": peak,
        "swap_delta_mib": round(max(0.0, swap_used_mib() - sw0), 1),
    }
    print("[CANON5 %s] %s" % (tag, rec), flush=True)
    return rec

def graft_cand(name, csv):
    out_gguf = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/tmp_%s.gguf" % name
    if Path(out_gguf).exists():
        Path(out_gguf).unlink()
    cmd = ["/home/<user>/Projects/mistral5-nano-r9700-opt/.venv/bin/python3",
           str(REPO_ROOT / "scripts/phase15_15a2_range_graft.py"),
           "graft", BASE, "UD-IQ3_XXS", csv, SLICES, out_gguf]
    subprocess.run(cmd, check=True)
    return out_gguf

def main():
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    if "anchor_bf16noiq1s" not in results:
        results["anchor_bf16noiq1s"] = {
            "size_bytes": Path(BASE).stat().st_size,
            "ppl": run_ppl("anchor", BASE),
            "canon5_d2_greedy_2x64k": run_canon5("anchor_g", BASE, 0.0),
            "canon5_d2_sampled_2x64k": run_canon5("anchor_s", BASE, 0.6),
        }
        OUT.write_text(json.dumps(results, indent=2))
    which = sys.argv[1:] if len(sys.argv) > 1 else list(CANDS.keys())
    for name in which:
        if name in results:
            continue
        csv = CANDS[name]
        gguf = graft_cand(name, csv)
        try:
            rec = {
                "tensors": csv.split(","),
                "size_bytes": Path(gguf).stat().st_size,
                "delta_mib": round((Path(gguf).stat().st_size - Path(BASE).stat().st_size) / 1048576.0, 2),
                "ppl": run_ppl(name, gguf),
                "canon5_d2_greedy_2x64k": run_canon5(name + "_g", gguf, 0.0),
                "canon5_d2_sampled_2x64k": run_canon5(name + "_s", gguf, 0.6),
            }
            anc = results["anchor_bf16noiq1s"]
            rec["ppl_delta"] = round(rec["ppl"]["ppl"] - anc["ppl"]["ppl"], 4)
            rec["greedy_acc_delta"] = round(rec["canon5_d2_greedy_2x64k"]["acc"] - anc["canon5_d2_greedy_2x64k"]["acc"], 4)
            rec["greedy_tps_delta_pct"] = round((rec["canon5_d2_greedy_2x64k"]["tps"] / anc["canon5_d2_greedy_2x64k"]["tps"] - 1) * 100, 2)
            rec["sampled_acc_delta"] = round(rec["canon5_d2_sampled_2x64k"]["acc"] - anc["canon5_d2_sampled_2x64k"]["acc"], 4)
            rec["sampled_tps_delta_pct"] = round((rec["canon5_d2_sampled_2x64k"]["tps"] / anc["canon5_d2_sampled_2x64k"]["tps"] - 1) * 100, 2)
            rec["vram_ok"] = rec["canon5_d2_greedy_2x64k"]["peak_vram_mib"] < 32300.0
            rec["passes_screen"] = (
                rec["vram_ok"]
                and rec["ppl_delta"] < 0
                and rec["greedy_acc_delta"] >= 0
                and rec["greedy_tps_delta_pct"] >= -0.5
            )
            results[name] = rec
            OUT.write_text(json.dumps(results, indent=2))
            print("[SUMMARY %s] ppl_d=%.4f g_acc_d=%+.4f g_tps_d=%+.2f%% s_acc_d=%+.4f s_tps_d=%+.2f%% vram=%.1f pass=%s" % (
                name, rec["ppl_delta"], rec["greedy_acc_delta"], rec["greedy_tps_delta_pct"],
                rec["sampled_acc_delta"], rec["sampled_tps_delta_pct"],
                rec["canon5_d2_greedy_2x64k"]["peak_vram_mib"], rec["passes_screen"]), flush=True)
        finally:
            if not results.get(name, {}).get("passes_screen", False):
                Path(gguf).unlink(missing_ok=True)
                print("Deleted rejected temp GGUF:", gguf, flush=True)
            else:
                print("KEPT passing temp GGUF for full gate:", gguf, flush=True)
    print("Wrote", OUT, flush=True)

if __name__ == "__main__":
    main()
