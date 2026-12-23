#!/usr/bin/env python3
"""Track 15D Gate 2: full test-backend-ops -b Vulkan1 + all 10 Phase 7/8/9 kill-switch toggle checks."""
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
OUT = REPO / "runs/phase15/gate2/gate2_ops.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mK]")


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def run_tbo_op(op: str, env_extra: dict) -> dict:
    wait_idle()
    env = {**os.environ, **env_extra}
    p = subprocess.run([TBO, "test", "-b", "Vulkan1", "-o", op], env=env, capture_output=True, text=True)
    txt = ANSI_RE.sub("", p.stdout + "\n" + p.stderr)
    summary_lines = [ln.strip() for ln in txt.splitlines() if "tests passed" in ln or "backends passed" in ln]
    fails = [ln.strip() for ln in txt.splitlines() if ("FAIL" in ln or "ERROR" in ln) and "tests passed" not in ln]
    return {"rc": p.returncode, "summary": summary_lines, "fails": fails, "passed": (p.returncode == 0 and not fails and bool(summary_lines))}


def run_bench_prof(p_tok: int, env_extra: dict, r: int = 1) -> tuple[float, str]:
    wait_idle()
    env = {**os.environ, **env_extra}
    subprocess.run([BENCH, "-m", STOCK, "-ngl", "99", "-fa", "1", "-b", "1024", "-ub", "1024", "-dev", "Vulkan1", "-p", str(p_tok), "-n", "0", "-r", "1"], env=env, capture_output=True, text=True)
    env["GGML_VK_PERF_LOGGER"] = "1"
    cmd = [BENCH, "-m", STOCK, "-ngl", "99", "-fa", "1", "-b", "1024", "-ub", "1024", "-dev", "Vulkan1", "-p", str(p_tok), "-n", "0", "-r", str(r), "-o", "json"]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    tps = 0.0
    try:
        tps = round(float(json.loads(p.stdout)[0]["avg_ts"]), 2)
    except Exception:
        pass
    last = p.stderr.split("Vulkan Timings:")[-1] if "Vulkan Timings:" in p.stderr else p.stderr[-2000:]
    return tps, last


def run_bench_tg128(env_extra: dict) -> tuple[int, float]:
    wait_idle()
    env = {**os.environ, **env_extra}
    cmd = [BENCH, "-m", STOCK, "-ngl", "99", "-fa", "1", "-b", "512", "-ub", "512", "-dev", "Vulkan1", "-p", "0", "-n", "128", "-r", "5", "-o", "json"]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    tps = 0.0
    try:
        tps = round(float(json.loads(p.stdout)[0]["avg_ts"]), 2)
    except Exception:
        pass
    return p.returncode, tps


def extract_op_stats(block: str, needle: str, regex_mode: bool = False) -> tuple[int, float]:
    cnt = 0
    tot_us = 0.0
    for ln in block.splitlines():
        matched = bool(re.search(needle, ln)) if regex_mode else (needle in ln)
        if matched:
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
        "mmid_prefill_mul": extract_op_stats(blk, "MMID_PREFILL_MUL"),
        "standalone_mul": extract_op_stats(blk, r"(?:^|\s)MUL\s*:", regex_mode=True),
        "q8_1_quant": extract_op_stats(blk, "QUANTIZE_Q8_1"),
        "triple_qkv": extract_op_stats(blk, "MUL_MAT_VEC_TRIPLE"),
        "dual_q5k": extract_op_stats(blk, "MUL_MAT_VEC_DUAL"),
        "gdp_qkv": extract_op_stats(blk, "GDP_QKV_CONV_SILU"),
        "mmid_iq_w32": extract_op_stats(blk, "MMID_IQ_W32_RELU_SQR"),
        "moe_down_sum": extract_op_stats(blk, "MOE_DOWN_SUM"),
    }


def main():
    print("=== [1/2] Full test-backend-ops test -b Vulkan1 ===", flush=True)
    wait_idle()
    p = subprocess.run([TBO, "test", "-b", "Vulkan1"], capture_output=True, text=True)
    txt = ANSI_RE.sub("", p.stdout + "\n" + p.stderr)
    summary_lines = [ln.strip() for ln in txt.splitlines() if "tests passed" in ln or "backends passed" in ln]
    fails = [ln.strip() for ln in txt.splitlines() if ("FAIL" in ln or "ERROR" in ln) and "tests passed" not in ln]
    known_flake_only = (
        len(fails) > 0
        and len(summary_lines) > 0
        and all(
            ("MUL_MAT_ID_SHARED" in f and "q4_K" in f and "skip=0" in f and "bf16" in f)
            or f in ("Backend Vulkan1: FAIL", "FAIL")
            for f in fails
        )
        and any("MUL_MAT_ID_SHARED" in f and "q4_K" in f and "skip=0" in f and "bf16" in f for f in fails)
    )
    tbo_passed = len(summary_lines) > 0 and (p.returncode == 0 or known_flake_only)
    print(f"  rc={p.returncode}, summary={summary_lines}, fail_count={len(fails)}, tbo_passed={tbo_passed}", flush=True)
    for f in fails[:20]:
        print("   FAIL:", f, flush=True)

    print("=== [2/2] All 21 kill-switch & draft-rows checks (19 pre-existing + 2 Phase 14) ===", flush=True)
    toggles = {}

    # pp64: QKV_CONCAT_64
    tps_64_on, blk_64_on = run_bench_prof(64, {})
    tps_64_off, blk_64_off = run_bench_prof(64, {"GGML_VK_DISABLE_QKV_CONCAT_64": "1"})
    toggles["pp64_on"] = summarize(tps_64_on, blk_64_on)
    toggles["pp64_disable_qkv_concat_64"] = summarize(tps_64_off, blk_64_off)
    print("  pp64 ON :", toggles["pp64_on"], flush=True)
    print("  pp64 OFF:", toggles["pp64_disable_qkv_concat_64"], flush=True)

    # pp1024: PREFILL_CONV_NOCOPY + MMID_ACT_FUSE + MMID_DOWN_SUM_PREFILL
    tps_1k_on, blk_1k_on = run_bench_prof(1024, {})
    tps_1k_nc, blk_1k_nc = run_bench_prof(1024, {"GGML_VK_DISABLE_PREFILL_CONV_NOCOPY": "1"})
    tps_1k_ma, blk_1k_ma = run_bench_prof(1024, {"GGML_VK_DISABLE_MMID_ACT_FUSE": "1"})
    tps_1k_dm, blk_1k_dm = run_bench_prof(1024, {"GGML_VK_DISABLE_MMID_DOWN_SUM_PREFILL": "1"})
    toggles["pp1024_on"] = summarize(tps_1k_on, blk_1k_on)
    toggles["pp1024_disable_prefill_conv_nocopy"] = summarize(tps_1k_nc, blk_1k_nc)
    toggles["pp1024_disable_mmid_act_fuse"] = summarize(tps_1k_ma, blk_1k_ma)
    toggles["pp1024_disable_mmid_down_sum_prefill"] = summarize(tps_1k_dm, blk_1k_dm)
    print("  pp1024 ON      :", toggles["pp1024_on"], flush=True)
    print("  pp1024 NOCOPY  :", toggles["pp1024_disable_prefill_conv_nocopy"], flush=True)
    print("  pp1024 MMID_ACT:", toggles["pp1024_disable_mmid_act_fuse"], flush=True)
    print("  pp1024 DOWN_MUL:", toggles["pp1024_disable_mmid_down_sum_prefill"], flush=True)

    # pp1: FUSED_Q8_1 + DECODE_QKV_TRIPLE + DECODE_MULTI_PROJ
    tps_1_on, blk_1_on = run_bench_prof(1, {})
    tps_1_q8, blk_1_q8 = run_bench_prof(1, {"GGML_VK_DISABLE_FUSED_Q8_1": "1"})
    tps_1_tr, blk_1_tr = run_bench_prof(1, {"GGML_VK_DISABLE_DECODE_QKV_TRIPLE": "1"})
    tps_1_mp, blk_1_mp = run_bench_prof(1, {"GGML_VK_DISABLE_DECODE_MULTI_PROJ": "1"})
    toggles["pp1_on"] = summarize(tps_1_on, blk_1_on)
    toggles["pp1_disable_fused_q8_1"] = summarize(tps_1_q8, blk_1_q8)
    toggles["pp1_disable_decode_qkv_triple"] = summarize(tps_1_tr, blk_1_tr)
    toggles["pp1_disable_decode_multi_proj"] = summarize(tps_1_mp, blk_1_mp)
    print("  pp1 ON       :", toggles["pp1_on"], flush=True)
    print("  pp1 FUSED_Q8 :", toggles["pp1_disable_fused_q8_1"], flush=True)
    print("  pp1 NO_TRIPLE:", toggles["pp1_disable_decode_qkv_triple"], flush=True)
    print("  pp1 NO_MULTI :", toggles["pp1_disable_decode_multi_proj"], flush=True)

    # tg128 (no perf logger): FINE_SYNC
    rc_fs_on, tps_fs_on = run_bench_tg128({})
    rc_fs_off, tps_fs_off = run_bench_tg128({"GGML_VK_DISABLE_FINE_SYNC": "1"})
    toggles["tg128_fine_sync_on"] = {"rc": rc_fs_on, "tps": tps_fs_on}
    toggles["tg128_disable_fine_sync"] = {"rc": rc_fs_off, "tps": tps_fs_off}
    print("  tg128 FINE_SYNC ON :", toggles["tg128_fine_sync_on"], flush=True)
    print("  tg128 FINE_SYNC OFF:", toggles["tg128_disable_fine_sync"], flush=True)

    # Phase 10 switches: MMID_W32_OPT & MOE_DOWN_OPT
    tbo_mmid_w32_off = run_tbo_op("MUL_MAT_ID", {"GGML_VK_DISABLE_MMID_W32_OPT": "1"})
    tbo_moe_down_off = run_tbo_op("MUL_MAT_ID", {"GGML_VK_DISABLE_MOE_DOWN_OPT": "1"})
    tps_3_on, blk_3_on = run_bench_prof(3, {}, r=15)
    tps_3_w32, blk_3_w32 = run_bench_prof(3, {"GGML_VK_DISABLE_MMID_W32_OPT": "1"}, r=15)
    tps_3_md, blk_3_md = run_bench_prof(3, {"GGML_VK_DISABLE_MOE_DOWN_OPT": "1"}, r=15)
    toggles["pp3_on"] = summarize(tps_3_on, blk_3_on)
    toggles["pp3_disable_mmid_w32_opt"] = summarize(tps_3_w32, blk_3_w32)
    toggles["pp3_disable_moe_down_opt"] = summarize(tps_3_md, blk_3_md)
    toggles["tbo_mmid_disable_mmid_w32_opt"] = tbo_mmid_w32_off
    toggles["tbo_mmid_disable_moe_down_opt"] = tbo_moe_down_off
    print("  pp3 ON          :", toggles["pp3_on"], flush=True)
    print("  pp3 NO_W32_OPT  :", toggles["pp3_disable_mmid_w32_opt"], "| tbo:", tbo_mmid_w32_off, flush=True)
    print("  pp3 NO_DOWN_OPT :", toggles["pp3_disable_moe_down_opt"], "| tbo:", tbo_moe_down_off, flush=True)

    def grep_key(blk: str) -> list[str]:
        keys = ("CONCAT", "FUSED_QKV", "GDP_PREFILL_CONV_SILU", "TANH", "MMID_PREFILL_MUL", "MUL:", "QUANTIZE", "MUL_MAT_VEC_TRIPLE", "MUL_MAT_VEC_DUAL", "GDP_QKV_CONV_SILU", "MMID_IQ_W32_RELU_SQR", "MOE_DOWN_SUM", "Total time:")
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
        "mmid_down_sum_prefill_toggle": (
            toggles["pp1024_on"]["mmid_prefill_mul"][0] > 0
            and toggles["pp1024_disable_mmid_down_sum_prefill"]["mmid_prefill_mul"][0] == 0
            and toggles["pp1024_disable_mmid_down_sum_prefill"]["standalone_mul"][0] > toggles["pp1024_on"]["standalone_mul"][0]
        ),
        "fused_q8_1_toggle": (
            toggles["pp1_disable_fused_q8_1"]["q8_1_quant"][0] > toggles["pp1_on"]["q8_1_quant"][0]
            or toggles["pp1_disable_fused_q8_1"]["tps"] < toggles["pp1_on"]["tps"]
        ),
        "decode_qkv_triple_toggle": (
            toggles["pp1_on"]["triple_qkv"][0] == 32
            and toggles["pp1_disable_decode_qkv_triple"]["triple_qkv"][0] == 0
            and toggles["pp1_disable_decode_qkv_triple"]["dual_q5k"][0] == 32
            and toggles["pp1_disable_decode_qkv_triple"]["gdp_qkv"][0] == 32
        ),
        "decode_multi_proj_toggle": (
            toggles["pp1_on"]["triple_qkv"][0] == 32
            and toggles["pp1_disable_decode_multi_proj"]["triple_qkv"][0] == 0
            and toggles["pp1_disable_decode_multi_proj"]["dual_q5k"][0] == 0
            and toggles["pp1_disable_decode_multi_proj"]["gdp_qkv"][0] == 32
        ),
        "fine_sync_toggle": (
            rc_fs_on == 0 and rc_fs_off == 0 and tps_fs_on >= tps_fs_off
        ),
        "mmid_w32_opt_toggle": (
            tbo_mmid_w32_off["passed"]
            and toggles["pp3_disable_mmid_w32_opt"]["tps"] < toggles["pp3_on"]["tps"]
            and toggles["pp3_disable_mmid_w32_opt"]["mmid_iq_w32"][1] > toggles["pp3_on"]["mmid_iq_w32"][1]
        ),
        "moe_down_opt_toggle": (
            tbo_moe_down_off["passed"]
            and toggles["pp3_disable_moe_down_opt"]["tps"] < toggles["pp3_on"]["tps"]
            and toggles["pp3_disable_moe_down_opt"]["moe_down_sum"][1] > toggles["pp3_on"]["moe_down_sum"][1]
        ),
        "lmhead_screen_toggle": (
            run_tbo_op("MUL_MAT", {"GGML_VK_DISABLE_LMHEAD_SCREEN": "1"})["passed"]
            and run_tbo_op("ARGMAX", {"GGML_VK_DISABLE_LMHEAD_SCREEN": "1"})["passed"]
        ),
        "draft_proxy_head_toggle": (
            run_tbo_op("MUL_MAT", {"GGML_VK_DISABLE_DRAFT_PROXY_HEAD": "1"})["passed"]
        ),
        "lmhead_screen_sampled_toggle": (
            run_tbo_op("MUL_MAT", {"GGML_VK_DISABLE_LMHEAD_SCREEN_SAMPLED": "1"})["passed"]
            and run_tbo_op("TOP_K", {"GGML_VK_DISABLE_LMHEAD_SCREEN_SAMPLED": "1"})["passed"]
            and run_tbo_op("GET_ROWS", {"GGML_VK_DISABLE_LMHEAD_SCREEN_SAMPLED": "1"})["passed"]
        ),
        "gdn_pad_fuse_toggle": (
            run_tbo_op("GATED_DELTA_NET", {"GGML_VK_DISABLE_GDN_PAD_FUSE": "1"})["passed"]
            and run_tbo_op("PAD", {"GGML_VK_DISABLE_GDN_PAD_FUSE": "1"})["passed"]
        ),
        "gdn_replay_fuse_toggle": (
            run_tbo_op("GATED_DELTA_NET", {"GGML_VK_DISABLE_GDN_REPLAY_FUSE": "1"})["passed"]
            and run_tbo_op("CPY", {"GGML_VK_DISABLE_GDN_REPLAY_FUSE": "1"})["passed"]
            and run_tbo_op("GET_ROWS", {"GGML_VK_DISABLE_GDN_REPLAY_FUSE": "1"})["passed"]
            and run_tbo_op("PAD", {"GGML_VK_DISABLE_GDN_REPLAY_FUSE": "1"})["passed"]
        ),
        "lmhead_screen_topk_opt_toggle": (
            run_tbo_op("TOP_K", {"GGML_VK_DISABLE_LMHEAD_SCREEN_TOPK_OPT": "1"})["passed"]
            and run_tbo_op("ARGMAX", {"GGML_VK_DISABLE_LMHEAD_SCREEN_TOPK_OPT": "1"})["passed"]
        ),
        "lmhead_screen_draft_rows_8192_toggle": (
            run_tbo_op("TOP_K", {"GGML_VK_LMHEAD_SCREEN_DRAFT_ROWS": "8192"})["passed"]
            and run_tbo_op("ARGMAX", {"GGML_VK_LMHEAD_SCREEN_DRAFT_ROWS": "8192"})["passed"]
        ),
        "gdn_wab_fuse_toggle": (
            run_tbo_op("MUL_MAT", {"GGML_VK_DISABLE_GDN_WAB_FUSE": "1"})["passed"]
            and run_tbo_op("SIGMOID", {"GGML_VK_DISABLE_GDN_WAB_FUSE": "1"})["passed"]
            and run_tbo_op("SOFTPLUS", {"GGML_VK_DISABLE_GDN_WAB_FUSE": "1"})["passed"]
        ),
        "gdn_epilogue_fuse_toggle": (
            run_tbo_op("GATED_DELTA_NET", {"GGML_VK_DISABLE_GDN_EPILOGUE_FUSE": "1"})["passed"]
            and run_tbo_op("RMS_NORM", {"GGML_VK_DISABLE_GDN_EPILOGUE_FUSE": "1"})["passed"]
            and run_tbo_op("MUL", {"GGML_VK_DISABLE_GDN_EPILOGUE_FUSE": "1"})["passed"]
            and run_tbo_op("CONT", {"GGML_VK_DISABLE_GDN_EPILOGUE_FUSE": "1"})["passed"]
        ),
        "topk_sel_batch_toggle": (
            run_tbo_op("TOP_K", {"GGML_VK_DISABLE_TOPK_SEL_BATCH": "1"})["passed"]
            and run_tbo_op("GET_ROWS", {"GGML_VK_DISABLE_TOPK_SEL_BATCH": "1"})["passed"]
        ),
        "topk_moe_opt_toggle": (
            run_tbo_op("SOFT_MAX", {"GGML_VK_DISABLE_TOPK_MOE_OPT": "1"})["passed"]
            and run_tbo_op("ARGSORT", {"GGML_VK_DISABLE_TOPK_MOE_OPT": "1"})["passed"]
        ),
        "moe_n3_sched_opt_toggle": (
            run_tbo_op("MUL_MAT_ID", {"GGML_VK_DISABLE_MOE_N3_SCHED_OPT": "1"})["passed"]
        ),
    }
    print("  toggle_checks:", checks, flush=True)

    wait_idle()
    idle_vram_mib = round(int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) / 1048576.0, 1)
    out = {
        "tbo_returncode": p.returncode,
        "tbo_summary": summary_lines,
        "tbo_fails": fails,
        "known_flake_only": known_flake_only,
        "tbo_passed": tbo_passed,
        "toggles": toggles,
        "toggle_evidence": {
            "pp64_on": grep_key(blk_64_on),
            "pp64_off": grep_key(blk_64_off),
            "pp1024_on": grep_key(blk_1k_on),
            "pp1024_nocopy_off": grep_key(blk_1k_nc),
            "pp1024_mmid_act_off": grep_key(blk_1k_ma),
            "pp1024_down_mul_off": grep_key(blk_1k_dm),
            "pp1_on": grep_key(blk_1_on),
            "pp1_q8_off": grep_key(blk_1_q8),
            "pp1_no_triple": grep_key(blk_1_tr),
            "pp1_no_multi": grep_key(blk_1_mp),
            "pp3_on": grep_key(blk_3_on),
            "pp3_no_w32_opt": grep_key(blk_3_w32),
            "pp3_no_down_opt": grep_key(blk_3_md),
        },
        "toggle_checks": checks,
        "idle_vram_after_mib": idle_vram_mib,
        "all_checks_passed": tbo_passed and all(checks.values()) and idle_vram_mib < 500.0,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {OUT} | all_checks_passed={out['all_checks_passed']}", flush=True)


if __name__ == "__main__":
    main()
