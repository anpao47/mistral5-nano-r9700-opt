#!/usr/bin/env python3
"""Track 4A: 5/5 greedy parity + warm ABBA canonical 5-prompt MTP benchmark for dmax=2 and dmax=3."""
import json, sys
from pathlib import Path
sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

MODEL = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")

def run_canon5(tag, dmax, disable=False, return_texts=False):
    log_path = REPO_ROOT / f"runs/phase4/track4a/abba_{tag}.log"
    extra_env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable:
        extra_env["GGML_VK_DISABLE_GDP_GDN_FUSE"] = "1"
    args = [
        "-m", MODEL, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "512", "-ub", "512",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0",
        "--backend-sampling",
    ]
    srv = start_server("vk", args, log_path, port=18080, extra_env=extra_env, wait_timeout=240)
    rec = {"tag": tag, "dmax": dmax, "disable": disable, "prompts": {}}
    texts = {}
    tgs = []
    tot_dn = tot_da = tot_pred = 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=32, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in PROMPTS:
            res = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=240)
            tim = res.get("timings", {})
            msg = res["choices"][0]["message"]
            txt = (msg.get("reasoning_content") or "") + "\n<<CONTENT>>\n" + (msg.get("content") or "")
            texts[pname] = txt
            tg = float(tim.get("predicted_per_second", 0.0) or 0.0)
            dn = int(tim.get("draft_n", 0) or 0)
            da = int(tim.get("draft_n_accepted", 0) or 0)
            pn = int(tim.get("predicted_n", 0) or 0)
            tot_dn += dn; tot_da += da; tot_pred += pn
            tgs.append(tg)
            rec["prompts"][pname] = {"pred_n": pn, "tg_tps": round(tg, 2), "draft_acc": da, "draft_n": dn}
    finally:
        srv.stop()
    rec["mean_tg_tps"] = round(sum(tgs) / len(tgs), 2)
    rec["acc_rate"] = round(tot_da / tot_dn, 4) if tot_dn else None
    rec["total_pred_n"] = tot_pred
    rec["peak_vram_mib"] = round(srv.peak_vram_mib, 1)
    rec["peak_rss_gib"] = round(srv.peak_rss_gib, 2)
    rec["peak_swap_delta_mib"] = round(srv.peak_swap_delta_mib, 1)
    mt = rec["mean_tg_tps"]
    ar = rec["acc_rate"]
    vr = rec["peak_vram_mib"]
    sd = rec["peak_swap_delta_mib"]
    print(f"  [{tag}] mean_tg={mt:.2f} t/s  acc={ar}  vram={vr} MiB  swap_d={sd}", flush=True)
    if return_texts:
        return rec, texts
    return rec

for dmax in (2, 3):
    print(f"\n=== Warm ABBA dmax={dmax} ===", flush=True)
    a1, t_a1 = run_canon5(f"d{dmax}_A1_OFF", dmax, disable=True, return_texts=True)
    b1, t_b1 = run_canon5(f"d{dmax}_B1_ON",  dmax, disable=False, return_texts=True)
    b2       = run_canon5(f"d{dmax}_B2_ON",  dmax, disable=False)
    a2       = run_canon5(f"d{dmax}_A2_OFF", dmax, disable=True)
    off_mean = round((a1["mean_tg_tps"] + a2["mean_tg_tps"]) / 2.0, 2)
    on_mean  = round((b1["mean_tg_tps"] + b2["mean_tg_tps"]) / 2.0, 2)
    delta_pct = round(100.0 * (on_mean - off_mean) / off_mean, 2)
    exact = {pname: (t_a1[pname] == t_b1[pname]) for pname, _ in PROMPTS}
    exact_n = sum(exact.values())
    out = {
        "dmax": dmax,
        "off_mean_tg_tps": off_mean,
        "on_mean_tg_tps": on_mean,
        "delta_tps": round(on_mean - off_mean, 2),
        "delta_pct": delta_pct,
        "parity_exact_n": exact_n,
        "parity_total": len(PROMPTS),
        "parity_by_prompt": exact,
        "runs": {"A1_OFF": a1, "B1_ON": b1, "B2_ON": b2, "A2_OFF": a2},
    }
    (REPO_ROOT / f"runs/phase4/track4a/abba_canon5_d{dmax}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"  => dmax={dmax}: OFF={off_mean:.2f}  ON={on_mean:.2f}  delta={delta_pct:+.2f}%  parity={exact_n}/{len(PROMPTS)} {exact}", flush=True)
    if dmax == 2:
        (REPO_ROOT / "runs/phase4/track4a/parity_5of5.json").write_text(json.dumps({
            "exact_n": exact_n, "total": len(PROMPTS), "by_prompt": exact,
            "off_preds": {k: a1["prompts"][k]["pred_n"] for k in exact},
            "on_preds":  {k: b1["prompts"][k]["pred_n"] for k in exact},
            "off_lengths": {k: len(t_a1[k]) for k in exact},
            "on_lengths":  {k: len(t_b1[k]) for k in exact},
        }, indent=2) + "\n")
