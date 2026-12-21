#!/usr/bin/env python3
"""Track 10B-2 verification: warm ABBA, ALLOW_NE11 comparison, 5/5 bit-exact greedy parity, dmax=2/3/4."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OUT_JSON = REPO_ROOT / "runs/phase10/track10b/10b2_verify.json"
KILL = "GGML_VK_DISABLE_MMID_VERIFY_DEDUP"


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return v
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def server_args(model_path, dmax):
    args = [
        "-m", model_path, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling",
    ]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp",
                 "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    return args


def run_canon5(model_path, dmax, disable, tag, allow_ne11=False, max_tokens=512):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable:
        env[KILL] = "1"
    if allow_ne11:
        env["GGML_VK_MMID_DEDUP_ALLOW_NE11"] = "1"
    log_p = Path(f"/tmp/phase10_10b2_{tag}.log")
    log_p.unlink(missing_ok=True)
    srv = start_server("vk", server_args(model_path, dmax), log_p, port=18080, extra_env=env, wait_timeout=240)
    tgs, texts, dn, da = [], {}, 0, 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in PROMPTS:
            r = srv.chat(msgs, max_tokens=max_tokens, temperature=0.0, seed=42, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts[pname] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
            tim = r.get("timings", {}) or {}
            tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
            dn += int(tim.get("draft_n", 0) or 0)
            da += int(tim.get("draft_n_accepted", 0) or 0)
    finally:
        srv.stop()
        log_p.unlink(missing_ok=True)
    rec = {
        "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
        "per_prompt_tps": [round(x, 2) for x in tgs],
        "draft_n": dn,
        "draft_acc": da,
        "acc_rate": round(da / dn, 4) if dn else 0.0,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "idle_after_mib": round(wait_idle() / 1048576.0, 1),
    }
    print(f"[canon5 {tag}] mean={rec['mean_tg_tps']} acc={rec['acc_rate']} vram={rec['peak_vram_mib']} MiB", flush=True)
    return rec, texts


def main():
    res = {"abba": {}, "parity": {}, "allow_ne11": {}}
    # 1. Warm ABBA on canon5 d2 (promoted & stock)
    for mname, mpath in [("promoted", PROMOTED), ("stock", STOCK)]:
        key = f"{mname}_d2"
        r_a1, t_a1 = run_canon5(mpath, 2, True,  f"{key}_off1")
        r_b1, t_b1 = run_canon5(mpath, 2, False, f"{key}_on1")
        r_b2, t_b2 = run_canon5(mpath, 2, False, f"{key}_on2")
        r_a2, t_a2 = run_canon5(mpath, 2, True,  f"{key}_off2")
        exact = sum(1 for p, _ in PROMPTS if t_a1[p] == t_b1[p])
        mism = [p for p, _ in PROMPTS if t_a1[p] != t_b1[p]]
        off_m = round((r_a1["mean_tg_tps"] + r_a2["mean_tg_tps"]) / 2.0, 2)
        on_m  = round((r_b1["mean_tg_tps"] + r_b2["mean_tg_tps"]) / 2.0, 2)
        pct = round((on_m / off_m - 1.0) * 100.0, 2)
        res["abba"][key] = {"off_mean": off_m, "on_mean": on_m, "delta_pct": pct, "off": [r_a1, r_a2], "on": [r_b1, r_b2]}
        res["parity"][key] = {"exact_vs_off": f"{exact}/5", "mismatches": mism}
        print(f"[SUMMARY {key}] OFF={off_m} ON={on_m} ({pct:+.2f}%) parity={exact}/5", flush=True)

    # 2. Check ALLOW_NE11 (ffn_down_exps dedup too) on promoted_d2 and promoted_d3/d4
    for dmax in [2, 3, 4]:
        key = f"promoted_d{dmax}"
        r_off, t_off = run_canon5(PROMOTED, dmax, True,  f"{key}_off_s")
        r_on,  t_on  = run_canon5(PROMOTED, dmax, False, f"{key}_on_s")
        r_ne,  t_ne  = run_canon5(PROMOTED, dmax, False, f"{key}_ne11", allow_ne11=True)
        ex_on = sum(1 for p, _ in PROMPTS if t_off[p] == t_on[p])
        ex_ne = sum(1 for p, _ in PROMPTS if t_off[p] == t_ne[p])
        res["allow_ne11"][key] = {
            "off": r_off, "on_ne11_eq1": r_on, "on_allow_ne11": r_ne,
            "delta_ne11_eq1_pct": round((r_on["mean_tg_tps"] / r_off["mean_tg_tps"] - 1.0) * 100.0, 2),
            "delta_allow_ne11_pct": round((r_ne["mean_tg_tps"] / r_off["mean_tg_tps"] - 1.0) * 100.0, 2),
            "parity_on": f"{ex_on}/5", "parity_ne11": f"{ex_ne}/5",
        }
        entry = res["allow_ne11"][key]
        print(f"[NE11 {key}] OFF={r_off['mean_tg_tps']} ON={r_on['mean_tg_tps']} ({entry['delta_ne11_eq1_pct']:+.2f}%) NE11={r_ne['mean_tg_tps']} ({entry['delta_allow_ne11_pct']:+.2f}%) parity={ex_on}/5,{ex_ne}/5", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(f"WROTE {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
