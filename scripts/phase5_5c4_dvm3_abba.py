#!/usr/bin/env python3
"""Track 5C-4a: warm ABBA comparison of default DVM3 vs coding-calibrated DVM3 on canon5 + qwen4_qualify10."""
import json, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

MODEL = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
DVM3_DEF = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
DVM3_COD = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_coding.bin")
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
OUT_DIR = REPO_ROOT / "runs/phase5/track5c"

def run_arm(tag, dvm_path):
    log = OUT_DIR / f"5c4_dvm3_{tag}.log"
    args = [
        "-m", MODEL, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "512", "-ub", "512",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]
    srv = start_server("vk", args, log, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": dvm_path}, wait_timeout=240)
    tgs = []; tot_dn = tot_da = 0
    q10_json = OUT_DIR / f"5c4_dvm3_q10_{tag}.json"
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in PROMPTS:
            res = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=240)
            tim = res.get("timings", {})
            tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
            tot_dn += int(tim.get("draft_n", 0) or 0)
            tot_da += int(tim.get("draft_n_accepted", 0) or 0)
        subprocess.run([sys.executable, WRAPPER, "--suite", "q10", "--port", "18080", "--label", tag, "--out-json", str(q10_json)], check=True)
    finally:
        srv.stop()
    q10 = json.loads(q10_json.read_text())
    rec = {
        "tag": tag,
        "dvm": Path(dvm_path).name,
        "canon5_mean_tg_tps": round(sum(tgs) / len(tgs), 2),
        "canon5_acc_rate": round(tot_da / tot_dn, 4) if tot_dn else None,
        "q10_passed": q10.get("passed"),
        "q10_total": q10.get("total"),
        "q10_mean_tg_tps": round(float(q10.get("summary", {}).get("mean_tg", 0.0) or q10.get("mean_tg_tps", 0.0) or 0.0), 2),
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
    }
    print(f"  [{tag}] canon5={rec['canon5_mean_tg_tps']:.2f} (acc={rec['canon5_acc_rate']})  q10={rec['q10_passed']}/{rec['q10_total']} @ {rec['q10_mean_tg_tps']:.2f}  vram={rec['peak_vram_mib']}", flush=True)
    return rec

a1 = run_arm("A1_DEF", DVM3_DEF)
b1 = run_arm("B1_COD", DVM3_COD)
b2 = run_arm("B2_COD", DVM3_COD)
a2 = run_arm("A2_DEF", DVM3_DEF)
def_c5 = round((a1["canon5_mean_tg_tps"] + a2["canon5_mean_tg_tps"]) / 2, 2)
cod_c5 = round((b1["canon5_mean_tg_tps"] + b2["canon5_mean_tg_tps"]) / 2, 2)
out = {
    "default_canon5_mean": def_c5,
    "coding_canon5_mean": cod_c5,
    "delta_canon5_pct": round(100.0 * (cod_c5 - def_c5) / def_c5, 2),
    "runs": {"A1_DEF": a1, "B1_COD": b1, "B2_COD": b2, "A2_DEF": a2},
}
(OUT_DIR / "5c4_dvm3_abba.json").write_text(json.dumps(out, indent=2) + "\n")
print("SUMMARY:", json.dumps({k: v for k, v in out.items() if k != "runs"}), flush=True)
