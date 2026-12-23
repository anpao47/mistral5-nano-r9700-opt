#!/usr/bin/env python3
"""Evaluate 14B-2B combined Q5_K candidates (BD and BCD) on PPL + standard Gate-3 canon5 (max_tok=512)."""
import json, sys, time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4
from phase14_14b1_verify import run_ppl, BASE, DVM3, wait_idle, swap_used_mib
from phase14_14b2_ablation import build_variant, TMP_GGUF

OUT_JSON = REPO_ROOT / "runs/phase14/track14b/14b2_cand_bd_bcd.json"

def run_canon5_std(mp, dmax, temp, tag):
    wait_idle()
    sw0 = swap_used_mib()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    args = ["-m", mp, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p14_14b2c_{tag}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    tgs, dn, da = [], 0, 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for nm, msgs in PROMPTS[:5]:
            r = srv.chat(msgs, max_tokens=512, temperature=temp, seed=42, timeout_s=240)
            t = r.get("timings", {}) or {}
            tgs.append(float(t.get("predicted_per_second", 0.0)))
            dn += int(t.get("draft_n", 0) or 0)
            da += int(t.get("draft_n_accepted", 0) or 0)
    finally:
        srv.stop(); lp.unlink(missing_ok=True)
    return {
        "mean_tps": round(sum(tgs)/len(tgs), 2),
        "per_prompt": [round(x, 2) for x in tgs],
        "acc": round(da/dn, 4) if dn else None,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "swap_delta_mib": round(max(0.0, swap_used_mib()-sw0), 1),
    }

def match_bd(i, s, t):
    if s in ("ffn_latent_down.weight", "ffn_latent_up.weight") and t == 8: return "Q5_K"
    if s == "attn_gate.weight" and 4 <= i <= 36 and t == 14: return "Q5_K"
    return None

def match_bcd(i, s, t):
    if s in ("ffn_latent_down.weight", "ffn_latent_up.weight") and t == 8: return "Q5_K"
    if s in ("attn_gate.weight", "attn_output.weight") and 4 <= i <= 36 and t == 14: return "Q5_K"
    return None

def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    res = {"base_ppl": 7.3552}
    res["base"] = {
        "d0_greedy":  run_canon5_std(BASE, 0, 0.0, "base_d0g"),
        "d2_greedy":  run_canon5_std(BASE, 2, 0.0, "base_d2g"),
        "d2_sampled": run_canon5_std(BASE, 2, 0.6, "base_d2s"),
    }
    print("[BASE]", res["base"], flush=True)

    for cname, fn in [("BD_q5k", match_bd), ("BCD_q5k", match_bcd)]:
        nt, saved = build_variant(cname, fn)
        ppl = run_ppl(cname, str(TMP_GGUF))
        d0g = run_canon5_std(str(TMP_GGUF), 0, 0.0, f"{cname}_d0g")
        d2g = run_canon5_std(str(TMP_GGUF), 2, 0.0, f"{cname}_d2g")
        d2s = run_canon5_std(str(TMP_GGUF), 2, 0.6, f"{cname}_d2s")
        res[cname] = {
            "n_tensors": nt, "saved_mib": saved,
            "ppl": ppl["ppl"], "ppl_delta": round(ppl["ppl"] - 7.3552, 4),
            "d0_greedy": d0g, "d2_greedy": d2g, "d2_sampled": d2s,
            "delta_pct": {
                "d0_greedy":  round(100*(d0g["mean_tps"] - res["base"]["d0_greedy"]["mean_tps"])/res["base"]["d0_greedy"]["mean_tps"], 2),
                "d2_greedy":  round(100*(d2g["mean_tps"] - res["base"]["d2_greedy"]["mean_tps"])/res["base"]["d2_greedy"]["mean_tps"], 2),
                "d2_sampled": round(100*(d2s["mean_tps"] - res["base"]["d2_sampled"]["mean_tps"])/res["base"]["d2_sampled"]["mean_tps"], 2),
            },
        }
        print(f"[{cname}] saved={saved} MiB ppl={ppl['ppl']} ({res[cname]['ppl_delta']:+.4f}) deltas={res[cname]['delta_pct']} acc_d2g={d2g['acc']} acc_d2s={d2s['acc']}", flush=True)
        TMP_GGUF.unlink(missing_ok=True)

    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print("Wrote", OUT_JSON, flush=True)

if __name__ == "__main__":
    main()
