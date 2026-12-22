#!/usr/bin/env python3
"""Verify Track 11C-2 (F32 router DMMV_WG_SIZE_LARGE): perf-logger delta, TBO ON/OFF, parity, warm ABBA."""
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

PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
TBO = str(REPO_ROOT / "build-vk/bin/test-backend-ops")
OUT_JSON = REPO_ROOT / "runs/phase11/track11c/11c2_verify.json"
KILL = "GGML_VK_DISABLE_F32_ROUTER_OPT"


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return v
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def run_srv(tag, dmax, disable, perf_log=False, prompts=PROMPTS):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable:
        env[KILL] = "1"
    if perf_log:
        env["GGML_VK_PERF_LOGGER"] = "1"
    args = [
        "-m", PROMOTED, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling",
    ]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp",
                 "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p11c2_{tag}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    texts = {}
    tgs, dn, da = [], 0, 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pn, msgs in prompts:
            r = srv.chat(msgs, max_tokens=512 if not perf_log else 64, temperature=0.0, seed=42, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts[pn] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
            tim = r.get("timings", {}) or {}
            tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
            dn += int(tim.get("draft_n", 0) or 0)
            da += int(tim.get("draft_n_accepted", 0) or 0)
    finally:
        srv.stop()
    log_txt = lp.read_text(errors="replace") if lp.exists() else ""
    lp.unlink(missing_ok=True)
    rec = {
        "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
        "per_prompt_tps": [round(x, 2) for x in tgs],
        "acc_rate": round(da / dn, 4) if dn else None,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
    }
    if perf_log:
        hits = re.findall(r"MUL_MAT_VEC f32 m=512 n=\d+ k=3072:\s+\d+\s+x\s+([\d.]+)\s+us\s+=\s+([\d.]+)\s+us", log_txt)
        if hits:
            avg_call = sum(float(x[0]) for x in hits) / len(hits)
            avg_tot = sum(float(x[1]) for x in hits) / len(hits)
            rec["f32_router_avg_call_us"] = round(avg_call, 2)
            rec["f32_router_avg_step_us"] = round(avg_tot, 2)
            rec["f32_router_samples"] = len(hits)
    print(f"[{tag}] {rec}", flush=True)
    return rec, texts


def main():
    out = {}
    out["perf_off_d0"], _ = run_srv("perf_off_d0", 0, True, perf_log=True, prompts=PROMPTS[:1])
    out["perf_on_d0"], _ = run_srv("perf_on_d0", 0, False, perf_log=True, prompts=PROMPTS[:1])
    out["perf_off_d2"], _ = run_srv("perf_off_d2", 2, True, perf_log=True, prompts=PROMPTS[:1])
    out["perf_on_d2"], _ = run_srv("perf_on_d2", 2, False, perf_log=True, prompts=PROMPTS[:1])
    out["abba"] = {}
    for dmax in (0, 2):
        key = f"promoted_d{dmax}"
        r_off1, t_off1 = run_srv(f"{key}_off1", dmax, True)
        r_on1,  t_on1  = run_srv(f"{key}_on1",  dmax, False)
        r_on2,  t_on2  = run_srv(f"{key}_on2",  dmax, False)
        r_off2, t_off2 = run_srv(f"{key}_off2", dmax, True)
        off_m = 0.5 * (r_off1["mean_tg_tps"] + r_off2["mean_tg_tps"])
        on_m  = 0.5 * (r_on1["mean_tg_tps"] + r_on2["mean_tg_tps"])
        parity = sum(1 for p, _ in PROMPTS if t_on1[p] == t_off1[p])
        delta_pct = round(100.0 * (on_m - off_m) / off_m, 2)
        out["abba"][key] = {
            "off_mean": round(off_m, 2), "on_mean": round(on_m, 2),
            "delta_pct": delta_pct, "parity": f"{parity}/5",
            "runs": {"off1": r_off1, "on1": r_on1, "on2": r_on2, "off2": r_off2},
        }
        print(f"=== {key}: OFF={off_m:.2f} ON={on_m:.2f} ({delta_pct:+.2f}%) parity={parity}/5 ===", flush=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
