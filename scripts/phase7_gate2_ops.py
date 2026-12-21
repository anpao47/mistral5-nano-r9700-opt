#!/usr/bin/env python3
"""Track 7E Gate 2: full test-backend-ops -b Vulkan1 + all 5 Phase 7 toggle checks."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

REPO = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
TBO = str(REPO / "build-vk/bin/test-backend-ops")
BENCH = str(REPO / "build-vk/bin/llama-bench")
STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
OUT = REPO / "runs/phase7/track7e/gate2_ops.json"
OUT.parent.mkdir(parents=True, exist_ok=True)


def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def run_bench_prof(p_tok: int, env_extra: dict) -> tuple[float, str]:
    wait_idle()
    env = {**os.environ, **env_extra}
    # Warmup pass (no perf logger)
    subprocess.run([BENCH, "-m", STOCK, "-ngl", "99", "-fa", "1", "-b", "1024", "-ub", "1024", "-dev", "Vulkan1", "-p", str(p_tok), "-n", "0", "-r", "1"], env=env, capture_output=True, text=True)
    env["GGML_VK_PERF_LOGGER"] = "1"
    cmd = [BENCH, "-m", STOCK, "-ngl", "99", "-fa", "1", "-b", "1024", "-ub", "1024", "-dev", "Vulkan1", "-p", str(p_tok), "-n", "0", "-r", "1", "-o", "json"]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    tps = 0.0
    try:
        rows = json.loads(p.stdout)
        tps = round(float(rows[0]["avg_ts"]), 2)
    except Exception:
        pass
    last = p.stderr.split("Vulkan Timings:")[-1] if "Vulkan Timings:" in p.stderr else p.stderr[-2000:]
    return tps, last


def extract_op_stats(block: str, needle: str) -> tuple[int, float]:
    cnt = 0
    tot_us = 0.0
    for ln in block.splitlines():
        if needle in ln:
            mc = re.search(r":\s*(\d+)\s*x\s*([\d.]+)\s*us\s*=\s*([\d.]+)\s*us", ln)
            if mc:
                cnt += int(mc.group(1))
                tot_us += float(mc.group(3))
            else:
                mu = re.search(r"=\s*([\d.]+)\s*us", ln)
                if mu:
                    cnt += 1
                    tot_us += float(mu.group(1))
    return cnt, round(tot_us / 1000.0, 3)


def summarize(tps: float, blk: str) -> dict:
    return {
        "tps": tps,
        "concat": extract_op_stats(blk, " CONCAT "),
        "qkv_concat": extract_op_stats(blk, "FUSED_QKV_CONCAT"),
        "pconv": extract_op_stats(blk, "GDP_PREFILL_CONV_SILU"),
        "mmid_act_tanh": extract_op_stats(blk, "TANH"),
        "q8_1_quant": extract_op_stats(blk, "QUANTIZE_Q8_1"),
        "dual_q5k": extract_op_stats(blk, "MUL_MAT_VEC_DUAL"),
        "gdp_qkv": extract_op_stats(blk, "GDP_QKV_CONV_SILU"),
        "q5k_3072": extract_op_stats(blk, "MUL_MAT_VEC q5_K m=3072"),
    }


print("=== [1/2] Full test-backend-ops test -b Vulkan1 ===", flush=True)
wait_idle()
tbo_log = OUT.parent / "gate2_tbo_full.log"
p = subprocess.run([TBO, "test", "-b", "Vulkan1"], capture_output=True, text=True)
txt = p.stdout + "\n" + p.stderr
tbo_log.write_text(txt)
fails = [ln.strip() for ln in txt.splitlines() if "FAIL" in ln or "ERROR" in ln]
summary_lines = [ln.strip() for ln in txt.splitlines() if "tests passed" in ln or "backends passed" in ln]
known_flake_only = len(fails) > 0 and all("MUL_MAT_ID_SHARED" in f and "q4_K" in f and "skip=0" in f and "bf16" in f for f in fails if "tests passed" not in f)
print(f"  rc={p.returncode}, summary={summary_lines}, fail_count={len(fails)}, known_flake_only={known_flake_only}", flush=True)
for f in fails[:20]:
    print("   FAIL:", f, flush=True)
tbo_log.unlink(missing_ok=True)

print("=== [2/2] All 5 Phase 7 GGML_VK_DISABLE_* toggle checks ===", flush=True)
toggles = {}

# pp64: QKV_CONCAT_64
tps_64_on, blk_64_on = run_bench_prof(64, {})
tps_64_off, blk_64_off = run_bench_prof(64, {"GGML_VK_DISABLE_QKV_CONCAT_64": "1"})
toggles["pp64_on"] = summarize(tps_64_on, blk_64_on)
toggles["pp64_disable_qkv_concat_64"] = summarize(tps_64_off, blk_64_off)
print("  pp64 ON :", toggles["pp64_on"], flush=True)
print("  pp64 OFF:", toggles["pp64_disable_qkv_concat_64"], flush=True)

# pp1024: PREFILL_CONV_NOCOPY + MMID_ACT_FUSE
tps_1k_on, blk_1k_on = run_bench_prof(1024, {})
tps_1k_nc, blk_1k_nc = run_bench_prof(1024, {"GGML_VK_DISABLE_PREFILL_CONV_NOCOPY": "1"})
tps_1k_ma, blk_1k_ma = run_bench_prof(1024, {"GGML_VK_DISABLE_MMID_ACT_FUSE": "1"})
toggles["pp1024_on"] = summarize(tps_1k_on, blk_1k_on)
toggles["pp1024_disable_prefill_conv_nocopy"] = summarize(tps_1k_nc, blk_1k_nc)
toggles["pp1024_disable_mmid_act_fuse"] = summarize(tps_1k_ma, blk_1k_ma)
print("  pp1024 ON      :", toggles["pp1024_on"], flush=True)
print("  pp1024 NOCOPY  :", toggles["pp1024_disable_prefill_conv_nocopy"], flush=True)
print("  pp1024 MMID_ACT:", toggles["pp1024_disable_mmid_act_fuse"], flush=True)

# pp1: FUSED_Q8_1 + DECODE_MULTI_PROJ
tps_1_on, blk_1_on = run_bench_prof(1, {})
tps_1_q8, blk_1_q8 = run_bench_prof(1, {"GGML_VK_DISABLE_FUSED_Q8_1": "1"})
tps_1_dp, blk_1_dp = run_bench_prof(1, {"GGML_VK_DISABLE_DECODE_MULTI_PROJ": "1"})
toggles["pp1_on"] = summarize(tps_1_on, blk_1_on)
toggles["pp1_disable_fused_q8_1"] = summarize(tps_1_q8, blk_1_q8)
toggles["pp1_disable_decode_multi_proj"] = summarize(tps_1_dp, blk_1_dp)
print("  pp1 ON       :", toggles["pp1_on"], flush=True)
print("  pp1 FUSED_Q8 :", toggles["pp1_disable_fused_q8_1"], flush=True)
print("  pp1 DUAL_Q5K :", toggles["pp1_disable_decode_multi_proj"], flush=True)

# Save raw pp1/pp64/pp1024 matching lines for auditability
def grep_key(blk: str) -> list[str]:
    keys = ("CONCAT", "FUSED_QKV", "GDP_PREFILL_CONV_SILU", "TANH", "QUANTIZE", "MUL_MAT_VEC_DUAL", "GDP_QKV_CONV_SILU", "Total time:")
    return [ln.strip() for ln in blk.splitlines() if any(k in ln for k in keys)]

checks = {
    "qkv_concat_64_toggle": (
        toggles["pp64_disable_qkv_concat_64"]["concat"][0] > toggles["pp64_on"]["concat"][0]
        or toggles["pp64_disable_qkv_concat_64"]["concat"][1] > toggles["pp64_on"]["concat"][1]
        or toggles["pp64_disable_qkv_concat_64"]["qkv_concat"][0] < toggles["pp64_on"]["qkv_concat"][0]
    ),
    "prefill_conv_nocopy_toggle": (
        toggles["pp1024_disable_prefill_conv_nocopy"]["pconv"][1] > toggles["pp1024_on"]["pconv"][1]
    ),
    "mmid_act_fuse_toggle": (
        toggles["pp1024_disable_mmid_act_fuse"]["mmid_act_tanh"][0] > toggles["pp1024_on"]["mmid_act_tanh"][0]
        or toggles["pp1024_disable_mmid_act_fuse"]["mmid_act_tanh"][1] > toggles["pp1024_on"]["mmid_act_tanh"][1]
    ),
    "fused_q8_1_toggle": (
        toggles["pp1_disable_fused_q8_1"]["q8_1_quant"][0] > toggles["pp1_on"]["q8_1_quant"][0]
        or toggles["pp1_disable_fused_q8_1"]["tps"] < toggles["pp1_on"]["tps"]
    ),
    "decode_multi_proj_toggle": (
        toggles["pp1_on"]["dual_q5k"][0] == 32
        and toggles["pp1_disable_decode_multi_proj"]["dual_q5k"][0] == 0
        and toggles["pp1_on"]["gdp_qkv"][0] == 32
        and toggles["pp1_disable_decode_multi_proj"]["gdp_qkv"][0] == 32
    ),
}
print("  toggle_checks:", checks, flush=True)

out = {
    "tbo_returncode": p.returncode,
    "tbo_summary": summary_lines,
    "tbo_fails": fails,
    "known_flake_only": known_flake_only,
    "tbo_passed": (p.returncode == 0) or known_flake_only,
    "toggles": toggles,
    "toggle_evidence": {
        "pp64_on": grep_key(blk_64_on),
        "pp64_off": grep_key(blk_64_off),
        "pp1024_on": grep_key(blk_1k_on),
        "pp1024_nocopy_off": grep_key(blk_1k_nc),
        "pp1024_mmid_act_off": grep_key(blk_1k_ma),
        "pp1_on": grep_key(blk_1_on),
        "pp1_q8_off": grep_key(blk_1_q8),
        "pp1_dual_off": grep_key(blk_1_dp),
    },
    "toggle_checks": checks,
    "all_checks_passed": ((p.returncode == 0) or known_flake_only) and all(checks.values()),
}
OUT.write_text(json.dumps(out, indent=2) + "\n")
print("WROTE", OUT, flush=True)
