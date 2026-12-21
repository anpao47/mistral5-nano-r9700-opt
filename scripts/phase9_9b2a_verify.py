#!/usr/bin/env python3
"""Track 9B-2a verification: FUSED_QKV_CONCAT min_tok 64->32."""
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
from phase8_8c_itl_sweep import srv_args, extract_metrics, ITL_PY, OPT6_DUAL_STOCK, OPT6_DUAL_BF16

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BENCH = str(REPO_ROOT / "build-vk/bin/llama-bench")
TBO = str(REPO_ROOT / "build-vk/bin/test-backend-ops")
OUT_JSON = REPO_ROOT / "runs/phase9/track9b/9b2a_qkv_concat32_verify.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def wait_idle():
    for _ in range(60):
        if int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError("GPU busy")


def run_tbo(disable):
    wait_idle()
    env = os.environ.copy()
    if disable: env["GGML_VK_DISABLE_QKV_CONCAT_32"] = "1"
    else: env.pop("GGML_VK_DISABLE_QKV_CONCAT_32", None)
    out = {}
    for op in ("MUL_MAT", "CONCAT"):
        p = subprocess.run([TBO, "test", "-b", "Vulkan1", "-o", op], env=env, capture_output=True, text=True)
        txt = ANSI_RE.sub("", p.stdout + "\n" + p.stderr)
        fails = [ln.strip() for ln in txt.splitlines() if "FAIL" in ln]
        summ = [ln.strip() for ln in txt.splitlines() if "tests passed" in ln or "backends passed" in ln]
        out[op] = {"rc": p.returncode, "passed": (p.returncode == 0 and not fails), "summary": summ}
        print(f"[tbo {op} {'OFF' if disable else 'ON'}] {out[op]}", flush=True)
    return out


def run_bench(mp, disable, tag):
    wait_idle()
    env = os.environ.copy()
    if disable: env["GGML_VK_DISABLE_QKV_CONCAT_32"] = "1"
    else: env.pop("GGML_VK_DISABLE_QKV_CONCAT_32", None)
    out = {}
    for k, args in [("pp32", ["-p", "32", "-n", "0"]), ("pp64", ["-p", "64", "-n", "0"]), ("pp1024", ["-p", "1024", "-n", "0"])]:
        p = subprocess.run([BENCH, "-m", mp, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024", "-r", "5", "-o", "json"] + args, env=env, capture_output=True, text=True, check=True)
        out[k] = round(float(json.loads(p.stdout)[0]["avg_ts"]), 2)
    print(f"[bench {tag}] {out}", flush=True)
    return out


def run_parity(mp, dmax, disable, tag):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable: env["GGML_VK_DISABLE_QKV_CONCAT_32"] = "1"
    args = ["-m", mp, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024", "--backend-sampling"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/phase9_9b2a_{tag}.log")
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=240)
    texts = {}
    try:
        for pname, msgs in PROMPTS:
            r = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=240)
            m = r["choices"][0]["message"]
            texts[pname] = (m.get("reasoning_content") or "") + "\n<<C>>\n" + (m.get("content") or "")
    finally:
        srv.stop()
        lp.unlink(missing_ok=True)
    return texts


def run_itl(mname, mp, disable, tag):
    wait_idle()
    base_dual = OPT6_DUAL_BF16 if mname == "bf16_noiq1s" else OPT6_DUAL_STOCK
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable: env["GGML_VK_DISABLE_QKV_CONCAT_32"] = "1"
    tmp_j = Path(f"/tmp/phase9_9b2a_itl_{tag}.json")
    lp = Path(f"/tmp/phase9_9b2a_itl_{tag}.log")
    srv = start_server("vk", srv_args(mp, 80, 32), lp, port=18080, extra_env=env, wait_timeout=300)
    try:
        subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", tag, "--out-json", str(tmp_j)], check=True, capture_output=True)
    finally:
        srv.stop()
        lp.unlink(missing_ok=True)
    raw = json.loads(tmp_j.read_text())
    tmp_j.unlink(missing_ok=True)
    m = extract_metrics(raw, base_dual)
    m["peak_vram_mib"] = round(srv.peak_vram_mib, 1)
    m["peak_swap_delta_mib"] = round(srv.peak_swap_delta_mib, 1)
    print(f"[ITL {tag}] c16={m['conc_16k_p99_ms']}ms c32={m['conc_32k_p99_ms']}ms dual={m['dual_32k_wall_s']}s vram={m['peak_vram_mib']}", flush=True)
    return m


def mean_d(ds):
    return {k: round(sum(d[k] for d in ds) / len(ds), 2) for k in ds[0]}


def main():
    res = {"tbo_on": run_tbo(False), "tbo_off": run_tbo(True)}
    assert all(v["passed"] for v in res["tbo_on"].values()) and all(v["passed"] for v in res["tbo_off"].values())

    res["llama_bench_abba"] = {}
    for mname, mp in [("stock", STOCK), ("bf16_noiq1s", PROMOTED)]:
        a1 = run_bench(mp, True, f"{mname}_off1")
        b1 = run_bench(mp, False, f"{mname}_on1")
        b2 = run_bench(mp, False, f"{mname}_on2")
        a2 = run_bench(mp, True, f"{mname}_off2")
        off_m, on_m = mean_d([a1, a2]), mean_d([b1, b2])
        dlt = {k: round(100.0 * (on_m[k] - off_m[k]) / off_m[k], 2) for k in off_m}
        res["llama_bench_abba"][mname] = {"off_mean": off_m, "on_mean": on_m, "delta_pct": dlt}
        print(f"[ABBA {mname}] OFF={off_m} ON={on_m} DELTA%={dlt}", flush=True)

    res["parity"] = {}
    for mname, mp in [("stock", STOCK), ("bf16_noiq1s", PROMOTED)]:
        for dmax in (0, 2):
            t_off = run_parity(mp, dmax, True, f"{mname}_d{dmax}_off")
            t_on  = run_parity(mp, dmax, False, f"{mname}_d{dmax}_on")
            ex = sum(1 for k in t_off if t_off[k] == t_on[k])
            res["parity"][f"{mname}_d{dmax}"] = f"{ex}/{len(t_off)}"
            print(f"[parity {mname} d{dmax}] {ex}/{len(t_off)}", flush=True)

    res["itl_2x64k_t80_mc32"] = {}
    for mname, mp in [("stock", STOCK), ("bf16_noiq1s", PROMOTED)]:
        off1 = run_itl(mname, mp, True, f"{mname}_off1")
        on1  = run_itl(mname, mp, False, f"{mname}_on1")
        res["itl_2x64k_t80_mc32"][mname] = {"off": off1, "on": on1}

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"=== Wrote {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
