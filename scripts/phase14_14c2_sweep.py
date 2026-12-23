#!/usr/bin/env python3
"""Track 14C-2: Confidence-gated adaptive speculative depth d=2 -> d=3 sweep."""
import json, os, sys, time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OUT_JSON = REPO_ROOT / "runs/phase14/track14c/14c2_adaptive_d3_sweep.json"
KS = "GGML_VK_DISABLE_ADAPTIVE_D3"

def wait_idle():
    for _ in range(60):
        if int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) < 524288000: return
        time.sleep(0.5)
    raise AssertionError("GPU busy")

def eval_c5(mp, temp, extra_env, tag):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}; env.update(extra_env)
    args = ["-m", mp, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling",
            "-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p14_14c2_{tag}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    tgs, texts, tot_tok, tot_ms, da, dn = [], [], 0.0, 0.0, 0, 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for nm, msgs in PROMPTS[:5]:
            r = srv.chat(msgs, max_tokens=512, temperature=temp, seed=42, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts.append((msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or ""))
            t = r.get("timings", {}) or {}
            tgs.append(float(t.get("predicted_per_second", 0.0)))
            tot_tok += t.get("predicted_n", 0); tot_ms += t.get("predicted_ms", 0)
            da += int(t.get("draft_n_accepted", 0) or 0); dn += int(t.get("draft_n", 0) or 0)
    finally:
        srv.stop(); lp.unlink(missing_ok=True)
    return {
        "mean_tps": round(sum(tgs)/len(tgs), 2),
        "agg_tps": round(tot_tok/(tot_ms/1000.0), 2) if tot_ms else 0.0,
        "per_prompt": [round(x, 2) for x in tgs],
        "acc": round(da/dn, 4) if dn else None,
        "draft_n": dn, "draft_acc": da,
        "texts": texts,
    }

def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    configs = [
        ("off_d2",       {KS: "1"}),
        ("p95_90",       {"LLAMA_ADAPTIVE_D3_P1": "0.95", "LLAMA_ADAPTIVE_D3_P2": "0.90"}),
        ("p90_85",       {"LLAMA_ADAPTIVE_D3_P1": "0.90", "LLAMA_ADAPTIVE_D3_P2": "0.85"}),
        ("p85_80",       {"LLAMA_ADAPTIVE_D3_P1": "0.85", "LLAMA_ADAPTIVE_D3_P2": "0.80"}),
        ("p80_75",       {"LLAMA_ADAPTIVE_D3_P1": "0.80", "LLAMA_ADAPTIVE_D3_P2": "0.75"}),
        ("uncond_d3",    {"LLAMA_ADAPTIVE_D3_P1": "0.00", "LLAMA_ADAPTIVE_D3_P2": "0.00"}),
    ]
    res = {}
    for cell, mp, temp in [
        ("promoted_greedy",  PROMOTED, 0.0),
        ("promoted_sampled", PROMOTED, 0.6),
        ("stock_greedy",     STOCK,    0.0),
    ]:
        res[cell] = {}
        base_texts = None
        base_tps = None
        for cname, cenv in configs:
            r = eval_c5(mp, temp, cenv, f"{cell}_{cname}")
            if base_texts is None:
                base_texts = r["texts"]; base_tps = r["mean_tps"]
            par = sum(1 for a, b in zip(base_texts, r["texts"]) if a == b)
            dp = round(100.0 * (r["mean_tps"] - base_tps) / base_tps, 2)
            rec = {k: v for k, v in r.items() if k != "texts"}
            rec["delta_pct"] = dp; rec["parity"] = f"{par}/5"
            res[cell][cname] = rec
            print(f"[{cell:16s} {cname:10s}] mean={rec['mean_tps']} ({dp:+.2f}%) agg={rec['agg_tps']} acc={rec['acc']} dn={rec['draft_n']} parity={rec['parity']}", flush=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print("Wrote", OUT_JSON, flush=True)

if __name__ == "__main__":
    main()
