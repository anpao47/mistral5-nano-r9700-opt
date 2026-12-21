#!/usr/bin/env python3
"""Track 7B-3: MTP (dmax=2 vs 3, p_min sweep) + coding DVM3 warm ABBA on BF16NoIQ1S."""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3_DEF = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
DVM3_COD = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_coding.bin")
ITL_PY = "/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_concurrent_itl.py"
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
OUT_DIR = REPO_ROOT / "runs/phase7/track7b"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def run_canon5(tag: str, dmax: int, pmin: float, dvm_path: str, also_q10: bool = False):
    wait_idle()
    args = [
        "-m", PROMOTED, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", str(dmax),
        "--spec-draft-p-min", str(pmin),
        "--backend-sampling",
    ]
    if also_q10:
        args += [
            "--reasoning-budget", "8192",
            "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
        ]
    log_p = OUT_DIR / f"7b3_{tag}.log"
    srv = start_server("vk", args, log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": dvm_path}, wait_timeout=240)
    per_prompt = {}
    tgs = []
    tot_dn = 0
    tot_da = 0
    q10_res = None
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in PROMPTS:
            r = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=240)
            tim = r.get("timings", {})
            tps = float(tim.get("predicted_per_second", 0.0) or 0.0)
            dn = int(tim.get("draft_n", 0) or 0)
            da = int(tim.get("draft_n_accepted", 0) or 0)
            tgs.append(tps)
            tot_dn += dn
            tot_da += da
            per_prompt[pname] = {
                "tg_tps": round(tps, 2),
                "draft_n": dn,
                "draft_n_accepted": da,
                "acc_rate": round(da / dn, 4) if dn else None,
            }
        if also_q10:
            qp = OUT_DIR / f"7b3_q10_{tag}.json"
            subprocess.run([sys.executable, WRAPPER, "--suite", "q10", "--port", "18080", "--label", tag, "--out-json", str(qp)], check=True)
            qd = json.loads(qp.read_text())
            q10_res = {"passed": qd.get("passed"), "total": qd.get("total"), "score": qd.get("score")}
            qp.unlink(missing_ok=True)
    finally:
        srv.stop()
    log_p.unlink(missing_ok=True)
    rec = {
        "tag": tag,
        "dmax": dmax,
        "p_min": pmin,
        "dvm": Path(dvm_path).name,
        "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
        "draft_n": tot_dn,
        "draft_n_accepted": tot_da,
        "acc_rate": round(tot_da / tot_dn, 4) if tot_dn else None,
        "per_prompt": per_prompt,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
    }
    if q10_res is not None:
        rec["qwen4_qualify10"] = q10_res
    print(f"  [{tag}] mean={rec['mean_tg_tps']} acc={rec['acc_rate']} vram={rec['peak_vram_mib']} swap={rec['peak_swap_delta_mib']} q10={q10_res}", flush=True)
    return rec


def run_2x64_check(tag: str, dmax: int, pmin: float, dvm_path: str):
    wait_idle()
    args = [
        "-m", PROMOTED, "--device", "Vulkan1", "-ngl", "999",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", str(dmax),
        "--spec-draft-p-min", str(pmin),
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]
    log_p = OUT_DIR / f"7b3_2x64_{tag}.log"
    srv = start_server("vk", args, log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": dvm_path}, wait_timeout=300)
    res = {}
    try:
        for suite, fname in [("q10", f"7b3_2x64_q10_{tag}.json"), ("ces", f"7b3_2x64_ces_{tag}.json"), ("itl", f"7b3_2x64_itl_{tag}.json")]:
            p = OUT_DIR / fname
            if suite == "itl":
                subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", tag, "--out-json", str(p)], check=True)
            else:
                subprocess.run([sys.executable, WRAPPER, "--suite", suite, "--port", "18080", "--label", tag, "--out-json", str(p)], check=True)
            res[suite] = json.loads(p.read_text())
            p.unlink(missing_ok=True)
    finally:
        srv.stop()
    log_p.unlink(missing_ok=True)
    rec = {
        "tag": tag,
        "dmax": dmax,
        "p_min": pmin,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
        "q10": res["q10"],
        "ces": res["ces"],
        "itl": res["itl"],
    }
    print(f"  [2x64 {tag}] vram={rec['peak_vram_mib']} swap={rec['peak_swap_delta_mib']}", flush=True)
    return rec


print("=== [1/3] MTP dmax/p_min sweep on BF16NoIQ1S (canon5 warm) ===", flush=True)
configs = [
    ("d2_p000", 2, 0.0),
    ("d3_p000", 3, 0.0),
    ("d3_p005", 3, 0.05),
    ("d3_p010", 3, 0.10),
]
sweep = []
for tag, dmax, pmin in configs:
    sweep.append(run_canon5(tag, dmax, pmin, DVM3_DEF, also_q10=False))

base = sweep[0]
best_d3 = max(sweep[1:], key=lambda x: x["mean_tg_tps"])
follow_2x64 = None
win_dmax, win_pmin = base["dmax"], base["p_min"]
if best_d3["mean_tg_tps"] > base["mean_tg_tps"]:
    print(f"=== [2/3] dmax=3 ({best_d3['tag']}) beat dmax=2 ({best_d3['mean_tg_tps']} > {base['mean_tg_tps']}); running 2x64K mc=64 comparison ===", flush=True)
    cmp_d2 = run_2x64_check("d2_p000", 2, 0.0, DVM3_DEF)
    cmp_d3 = run_2x64_check(best_d3["tag"], best_d3["dmax"], best_d3["p_min"], DVM3_DEF)
    follow_2x64 = {"d2_p000": cmp_d2, best_d3["tag"]: cmp_d3}
    # Promote dmax=3 only if q10 holds 10/10 and VRAM < 32300 MiB and swap == 0
    q10_d3 = cmp_d3["q10"]
    q10_ok = (q10_d3.get("passed") == q10_d3.get("total")) if ("passed" in q10_d3 and "total" in q10_d3) else True
    if q10_ok and cmp_d3["peak_vram_mib"] < 32300.0 and cmp_d3["peak_swap_delta_mib"] == 0.0:
        win_dmax, win_pmin = best_d3["dmax"], best_d3["p_min"]
else:
    print(f"=== [2/3] Skipping 2x64K follow-up (dmax=2 {base['mean_tg_tps']} >= best dmax=3 {best_d3['mean_tg_tps']}) ===", flush=True)

mtp_out = {
    "sweep": sweep,
    "base_d2": base,
    "best_d3": best_d3,
    "follow_2x64": follow_2x64,
    "selected": {"dmax": win_dmax, "p_min": win_pmin},
}
(OUT_DIR / "7b3_mtp_sweep.json").write_text(json.dumps(mtp_out, indent=2) + "\n")

print(f"=== [3/3] Coding DVM3 warm ABBA (dmax={win_dmax}, p_min={win_pmin}) ===", flush=True)
a1 = run_canon5("dvm_A1_def", win_dmax, win_pmin, DVM3_DEF, also_q10=True)
b1 = run_canon5("dvm_B1_cod", win_dmax, win_pmin, DVM3_COD, also_q10=True)
b2 = run_canon5("dvm_B2_cod", win_dmax, win_pmin, DVM3_COD, also_q10=True)
a2 = run_canon5("dvm_A2_def", win_dmax, win_pmin, DVM3_DEF, also_q10=True)
off_m = round((a1["mean_tg_tps"] + a2["mean_tg_tps"]) / 2, 2)
on_m = round((b1["mean_tg_tps"] + b2["mean_tg_tps"]) / 2, 2)
dvm_out = {
    "config": {"dmax": win_dmax, "p_min": win_pmin},
    "default_mean_tg_tps": off_m,
    "coding_mean_tg_tps": on_m,
    "delta_pct": round(100.0 * (on_m - off_m) / off_m, 2),
    "runs": {"A1_def": a1, "B1_cod": b1, "B2_cod": b2, "A2_def": a2},
}
(OUT_DIR / "7b3_dvm3_check.json").write_text(json.dumps(dvm_out, indent=2) + "\n")
print(f"  => DVM3 ABBA: default={off_m} coding={on_m} delta={dvm_out['delta_pct']:+.2f}%", flush=True)
print("TRACK_7B3_DONE", flush=True)
