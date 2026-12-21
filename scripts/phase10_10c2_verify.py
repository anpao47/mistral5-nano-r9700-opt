#!/usr/bin/env python3
"""Track 10C-2 verification: perf logger, 32K vs 16K vs OFF sweep, acc_rate, VRAM, and 5/5 greedy parity."""
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OUT_JSON = REPO_ROOT / "runs/phase10/track10c/10c2_verify.json"
KILL = "GGML_VK_DISABLE_DRAFT_PROXY_HEAD"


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


def run_canon5(model_path, dmax, disable, tag, rows=None, max_tokens=512, perf=False, prompts=None):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable:
        env[KILL] = "1"
    if rows is not None:
        env["GGML_VK_DRAFT_PROXY_ROWS"] = str(rows)
    if perf:
        env["GGML_VK_PERF_LOGGER"] = "1"
    log_p = Path(f"/tmp/phase10_10c2_{tag}.log")
    log_p.unlink(missing_ok=True)
    srv = start_server("vk", server_args(model_path, dmax), log_p, port=18080, extra_env=env, wait_timeout=240)
    tgs, texts, dn, da = [], {}, 0, 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in (prompts if prompts is not None else PROMPTS):
            r = srv.chat(msgs, max_tokens=max_tokens, temperature=0.0, seed=42, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts[pname] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
            tim = r.get("timings", {}) or {}
            tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
            dn += int(tim.get("draft_n", 0) or 0)
            da += int(tim.get("draft_n_accepted", 0) or 0)
    finally:
        srv.stop()
    log_txt = log_p.read_text(errors="replace") if log_p.exists() else ""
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
    print(f"[c5 {tag}] {rec}", flush=True)
    return rec, texts, log_txt


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "sweep"
    res = {}
    if mode == "sweep":
        # 1. Perf logger check (confirm proxy fires and measure us)
        for label, dis, rows in [("perf_off", True, None), ("perf_32k", False, 32768), ("perf_16k", False, 16384)]:
            rec, _, txt = run_canon5(PROMOTED, 2, dis, label, rows=rows, max_tokens=64, perf=True, prompts=PROMPTS[:1])
            hits = [ln.strip() for ln in txt.splitlines() if "32768" in ln and "3072" in ln]
            us = [float(m.group(1)) for ln in hits for m in [re.search(r"=\s*([0-9.]+)\s*us", ln)] if m]
            res[label] = {
                "rec": rec,
                "count": len(us),
                "mean_us": round(sum(us)/len(us), 2) if us else None,
                "min_us": round(min(us), 2) if us else None,
                "max_us": round(max(us), 2) if us else None,
                "sample": hits[-6:],
            }
            print(f"[{label}] count={len(us)} mean_us={res[label]['mean_us']} min={res[label]['min_us']}", flush=True)

        # 2. canon5 sweep on promoted_d2: OFF vs 32768 vs 16384
        r_off, t_off, _ = run_canon5(PROMOTED, 2, True,  "sw_off")
        r_32k, t_32k, _ = run_canon5(PROMOTED, 2, False, "sw_32k", rows=32768)
        r_16k, t_16k, _ = run_canon5(PROMOTED, 2, False, "sw_16k", rows=16384)
        res["sweep"] = {
            "off": r_off,
            "32k": {**r_32k, "delta_pct": round((r_32k["mean_tg_tps"]/r_off["mean_tg_tps"]-1)*100, 2),
                    "acc_delta": round(r_32k["acc_rate"] - r_off["acc_rate"], 4),
                    "parity": f"{sum(1 for p,_ in PROMPTS if t_off[p]==t_32k[p])}/5"},
            "16k": {**r_16k, "delta_pct": round((r_16k["mean_tg_tps"]/r_off["mean_tg_tps"]-1)*100, 2),
                    "acc_delta": round(r_16k["acc_rate"] - r_off["acc_rate"], 4),
                    "parity": f"{sum(1 for p,_ in PROMPTS if t_off[p]==t_16k[p])}/5"},
        }
        print("[SWEEP]", json.dumps(res["sweep"], indent=2), flush=True)
    elif mode == "abba":
        rows = int(sys.argv[2])
        res["rows"] = rows
        res["abba"] = {}
        res["parity"] = {}
        for mname, mpath in [("promoted", PROMOTED), ("stock", STOCK)]:
            key = f"{mname}_d2"
            r_a1, t_a1, _ = run_canon5(mpath, 2, True,  f"{key}_off1", rows=rows)
            r_b1, t_b1, _ = run_canon5(mpath, 2, False, f"{key}_on1",  rows=rows)
            r_b2, t_b2, _ = run_canon5(mpath, 2, False, f"{key}_on2",  rows=rows)
            r_a2, t_a2, _ = run_canon5(mpath, 2, True,  f"{key}_off2", rows=rows)
            ex = sum(1 for p, _ in PROMPTS if t_a1[p] == t_b1[p])
            off_m = round((r_a1["mean_tg_tps"] + r_a2["mean_tg_tps"]) / 2.0, 2)
            on_m  = round((r_b1["mean_tg_tps"] + r_b2["mean_tg_tps"]) / 2.0, 2)
            res["abba"][key] = {"off_mean": off_m, "on_mean": on_m, "delta_pct": round((on_m/off_m-1)*100, 2), "off": [r_a1, r_a2], "on": [r_b1, r_b2]}
            res["parity"][key] = f"{ex}/5"
            print(f"[ABBA {key}] OFF={off_m} ON={on_m} ({(on_m/off_m-1)*100:+.2f}%) parity={ex}/5", flush=True)
            # d0 sanity parity
            r0_a, t0_a, _ = run_canon5(mpath, 0, True,  f"{mname}_d0_off", rows=rows)
            r0_b, t0_b, _ = run_canon5(mpath, 0, False, f"{mname}_d0_on",  rows=rows)
            res["parity"][f"{mname}_d0"] = f"{sum(1 for p,_ in PROMPTS if t0_a[p]==t0_b[p])}/5"

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    if OUT_JSON.exists():
        old = json.loads(OUT_JSON.read_text())
        old.update(res)
        res = old
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(f"WROTE {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
