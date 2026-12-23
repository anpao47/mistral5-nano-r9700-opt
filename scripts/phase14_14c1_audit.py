#!/usr/bin/env python3
"""Track 14C-1: Audit DVM3 proxy->262K_screen policy (skipping 64K/128K tiers)."""
import json, os, sys, time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OUT_JSON = REPO_ROOT / "runs/phase14/track14c/14c1_dvm3_skip_mid_audit.json"
KS = "GGML_VK_DISABLE_DVM3_SKIP_MID"

EXTRA_PROMPTS = [
    ("json_schema", [{"role": "user", "content": "Generate a strict JSON Schema (draft-07) for an e-commerce Order with customer, shipping_address, items array (sku, qty, unit_price, discounts), payment, and audit timestamps. Output only valid JSON."}]),
    ("cjk_zh", [{"role": "user", "content": "请用中文详细解释Transformer架构中的自注意力机制、旋转位置编码（RoPE）以及混合专家模型（MoE）的路由负载均衡原理。"}]),
    ("code_rust", [{"role": "user", "content": "Write a thread-safe generic LRU cache in Rust using std::collections::HashMap and a doubly-linked list via Vec indices (no unsafe), supporting get, put, and len, with unit tests."}]),
]

def wait_idle():
    for _ in range(60):
        if int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) < 524288000: return
        time.sleep(0.5)
    raise AssertionError("GPU busy")

def eval_suite(mp, temp, extra_env, tag, prompts):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}; env.update(extra_env)
    args = ["-m", mp, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling",
            "-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p14_14c1_{tag}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    per = {}
    texts = []
    tot_tok = tot_ms = da = dn = 0.0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for nm, msgs in prompts:
            r = srv.chat(msgs, max_tokens=512, temperature=temp, seed=42, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts.append((msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or ""))
            t = r.get("timings", {}) or {}
            tps = float(t.get("predicted_per_second", 0.0))
            p_da = int(t.get("draft_n_accepted", 0) or 0)
            p_dn = int(t.get("draft_n", 0) or 0)
            per[nm] = {"tps": round(tps, 2), "acc": round(p_da/p_dn, 4) if p_dn else None, "tok": t.get("predicted_n", 0)}
            tot_tok += t.get("predicted_n", 0); tot_ms += t.get("predicted_ms", 0)
            da += p_da; dn += p_dn
    finally:
        srv.stop(); lp.unlink(missing_ok=True)
    mean_tps = round(sum(v["tps"] for v in per.values()) / len(per), 2)
    agg_tps = round(tot_tok / (tot_ms / 1000.0), 2) if tot_ms else 0.0
    return {"mean_tps": mean_tps, "agg_tps": agg_tps, "acc": round(da/dn, 4) if dn else None, "per": per, "texts": texts}

def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    all_p = list(PROMPTS[:5]) + EXTRA_PROMPTS
    modes = [
        ("off_4tier", {KS: "1"}),
        ("mode1_skip_mid", {"LLAMA_DVM3_SKIP_MID_MODE": "1"}),
        ("mode2_agg_skip", {"LLAMA_DVM3_SKIP_MID_MODE": "2"}),
        ("mode3_always_262k", {"LLAMA_DVM3_SKIP_MID_MODE": "3"}),
    ]
    res = {"promoted_greedy": {}, "promoted_sampled": {}}
    base_texts = None
    for mname, menv in modes:
        r = eval_suite(PROMOTED, 0.0, menv, f"pg_{mname}", all_p)
        if base_texts is None: base_texts = r["texts"]
        par = sum(1 for a, b in zip(base_texts, r["texts"]) if a == b)
        c5_tps = round(sum(r["per"][n]["tps"] for n, _ in PROMPTS[:5]) / 5.0, 2)
        ex_tps = round(sum(r["per"][n]["tps"] for n, _ in EXTRA_PROMPTS) / len(EXTRA_PROMPTS), 2)
        rec = {k: v for k, v in r.items() if k != "texts"}
        rec["canon5_tps"] = c5_tps; rec["extra3_tps"] = ex_tps; rec["parity"] = f"{par}/{len(all_p)}"
        res["promoted_greedy"][mname] = rec
        print(f"[GREEDY {mname:18s}] canon5={c5_tps} extra3={ex_tps} agg={rec['agg_tps']} acc={rec['acc']} parity={rec['parity']}", flush=True)

    for mname, menv in modes:
        r = eval_suite(PROMOTED, 0.6, menv, f"ps_{mname}", all_p)
        c5_tps = round(sum(r["per"][n]["tps"] for n, _ in PROMPTS[:5]) / 5.0, 2)
        ex_tps = round(sum(r["per"][n]["tps"] for n, _ in EXTRA_PROMPTS) / len(EXTRA_PROMPTS), 2)
        rec = {k: v for k, v in r.items() if k != "texts"}
        rec["canon5_tps"] = c5_tps; rec["extra3_tps"] = ex_tps
        res["promoted_sampled"][mname] = rec
        print(f"[SAMPLED {mname:17s}] canon5={c5_tps} extra3={ex_tps} agg={rec['agg_tps']} acc={rec['acc']}", flush=True)

    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print("Wrote", OUT_JSON, flush=True)

if __name__ == "__main__":
    main()
