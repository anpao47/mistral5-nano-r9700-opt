#!/usr/bin/env python3
"""Track 7B-2 verification: dual-projection q5_K decode matvec."""
import json
import os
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
BENCH = str(REPO_ROOT / "build-vk/bin/llama-bench")
OUT_DIR = REPO_ROOT / "runs/phase7/track7b"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def run_perf(cfg: str, disable_dual: bool):
    wait_idle()
    env = os.environ.copy()
    if disable_dual:
        env["GGML_VK_DISABLE_DECODE_MULTI_PROJ"] = "1"
    else:
        env.pop("GGML_VK_DISABLE_DECODE_MULTI_PROJ", None)
    args = cfg.split()
    subprocess.run(
        [BENCH, "-m", STOCK, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024"] + args + ["-r", "2"],
        env=env, capture_output=True, check=True,
    )
    env["GGML_VK_PERF_LOGGER"] = "1"
    p = subprocess.run(
        [BENCH, "-m", STOCK, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024"] + args + ["-r", "1"],
        env=env, capture_output=True, text=True, check=True,
    )
    last = (p.stdout + "\n" + p.stderr).split("Vulkan Timings:")[-1]
    markers = (
        "GDP_QKV_CONV_SILU",
        "MUL_MAT_VEC_DUAL",
        "MUL_MAT_VEC q4_K m=9216",
        "MUL_MAT_VEC q5_K m=3072",
        "MUL_MAT_VEC q5_K m=4608",
        "Total time:",
    )
    return [ln.strip() for ln in last.splitlines() if any(k in ln for k in markers)]


def run_bench(tag: str, disable_dual: bool):
    wait_idle()
    env = os.environ.copy()
    if disable_dual:
        env["GGML_VK_DISABLE_DECODE_MULTI_PROJ"] = "1"
    else:
        env.pop("GGML_VK_DISABLE_DECODE_MULTI_PROJ", None)
    res = {}
    for fp, fn, key in [("0", "128", "tg128"), ("1", "0", "pp1"), ("2", "0", "pp2"), ("3", "0", "pp3"), ("1024", "0", "pp1024")]:
        c = [BENCH, "-m", STOCK, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024", "-r", "5", "-o", "json"]
        if fp != "0":
            c += ["-p", fp, "-n", "0"]
        else:
            c += ["-p", "0", "-n", fn]
        p = subprocess.run(c, env=env, capture_output=True, text=True, check=True)
        res[key] = round(float(json.loads(p.stdout)[0]["avg_ts"]), 2)
    print(f"  [bench {tag}] {res}", flush=True)
    return res


def run_canon5(tag: str, mpath: str, dmax: int, disable_dual: bool):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable_dual:
        env["GGML_VK_DISABLE_DECODE_MULTI_PROJ"] = "1"
    args = [
        "-m", mpath, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling",
    ]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    log_p = OUT_DIR / f"7b2_c5_{tag}.log"
    srv = start_server("vk", args, log_p, port=18080, extra_env=env, wait_timeout=240)
    tgs = []
    texts = {}
    tot_dn = 0
    tot_da = 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in PROMPTS:
            r = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts[pname] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
            tim = r.get("timings", {})
            tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
            tot_dn += int(tim.get("draft_n", 0) or 0)
            tot_da += int(tim.get("draft_n_accepted", 0) or 0)
    finally:
        srv.stop()
    log_p.unlink(missing_ok=True)
    rec = {
        "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
        "acc_rate": round(tot_da / tot_dn, 4) if tot_dn else None,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
    }
    print(f"  [c5 {tag}] {rec}", flush=True)
    return rec, texts


print("=== [1/3] Warm PERF_LOGGER OFF vs ON ===", flush=True)
perf = {}
for cfg in ("-p 1 -n 0", "-p 2 -n 0", "-p 3 -n 0", "-p 0 -n 16"):
    po = run_perf(cfg, True)
    pn = run_perf(cfg, False)
    perf[cfg] = {"off": po, "on": pn}
    print(f"  [{cfg}] OFF Total: {po[-1] if po else None} | ON Total: {pn[-1] if pn else None}", flush=True)
    for ln in po:
        print(f"    OFF: {ln}", flush=True)
    for ln in pn:
        print(f"    ON : {ln}", flush=True)

print("=== [2/3] Warm llama-bench ABBA (-r 5, stock UD-IQ2_XXS) ===", flush=True)
a1 = run_bench("A1_OFF", True)
b1 = run_bench("B1_ON", False)
b2 = run_bench("B2_ON", False)
a2 = run_bench("A2_OFF", True)
bsum = {}
for k in ("tg128", "pp1", "pp2", "pp3", "pp1024"):
    off = round((a1[k] + a2[k]) / 2, 2)
    on = round((b1[k] + b2[k]) / 2, 2)
    dp = round(100 * (on - off) / off, 2)
    bsum[k] = {"off": off, "on": on, "delta_pct": dp}
    print(f"  => {k}: OFF={off:.2f}  ON={on:.2f}  delta={dp:+.2f}%", flush=True)

print("=== [3/3] Parity (dmax=0 & dmax=2) + canon5 warm ABBA (stock & BF16NoIQ1S) ===", flush=True)
r0_off, t0_off = run_canon5("d0_OFF", STOCK, 0, True)
r0_on, t0_on = run_canon5("d0_ON", STOCK, 0, False)
par_d0 = {p: (t0_off[p] == t0_on[p]) for p in t0_off}
print(f"  => parity dmax=0: {sum(par_d0.values())}/{len(par_d0)} {par_d0}", flush=True)

c5 = {}
for mtag, mp in [("stock", STOCK), ("bf16noiq1s", PROMOTED)]:
    ca1, ta1 = run_canon5(f"{mtag}_A1_OFF", mp, 2, True)
    cb1, tb1 = run_canon5(f"{mtag}_B1_ON", mp, 2, False)
    cb2, _ = run_canon5(f"{mtag}_B2_ON", mp, 2, False)
    ca2, _ = run_canon5(f"{mtag}_A2_OFF", mp, 2, True)
    off_c = round((ca1["mean_tg_tps"] + ca2["mean_tg_tps"]) / 2, 2)
    on_c = round((cb1["mean_tg_tps"] + cb2["mean_tg_tps"]) / 2, 2)
    dp = round(100 * (on_c - off_c) / off_c, 2)
    par = {p: (ta1[p] == tb1[p]) for p in ta1}
    n_eq = sum(par.values())
    n_tot = len(par)
    print(f"  => canon5 {mtag}: OFF={off_c:.2f}  ON={on_c:.2f}  delta={dp:+.2f}%  parity={n_eq}/{n_tot}", flush=True)
    c5[mtag] = {
        "off": off_c, "on": on_c, "delta_pct": dp,
        "parity_exact": f"{n_eq}/{n_tot}", "parity_by_prompt": par,
        "runs": {"A1_OFF": ca1, "B1_ON": cb1, "B2_ON": cb2, "A2_OFF": ca2},
    }

out = {
    "perf": perf,
    "bench_summary": bsum,
    "bench_runs": {"A1_OFF": a1, "B1_ON": b1, "B2_ON": b2, "A2_OFF": a2},
    "parity_dmax0": {"exact": f"{sum(par_d0.values())}/{len(par_d0)}", "by_prompt": par_d0, "off": r0_off, "on": r0_on},
    "canon5_mtp": c5,
}
(OUT_DIR / "7b2_dual_proj_verify.json").write_text(json.dumps(out, indent=2) + "\n")
print("TRACK_7B2_DONE", flush=True)
