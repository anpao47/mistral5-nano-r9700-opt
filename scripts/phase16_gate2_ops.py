#!/usr/bin/env python3
"""Track 16E Gate 2: full test-backend-ops -b Vulkan1 + opt15/opt14 kill switches + BF16NoIQ1S canon5 d2 regression check."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import MTP_MXFP4, PROMPTS

TBO = str(REPO_ROOT / "build-vk/bin/test-backend-ops")
BIN_DIR = str(REPO_ROOT / "build-vk/bin")
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OUT = REPO_ROOT / "runs/phase16/gate2/gate2_ops.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mK]")


def wait_idle() -> None:
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def run_tbo(ops: str | None, env_extra: dict) -> dict:
    wait_idle()
    env = {**os.environ, "LD_LIBRARY_PATH": BIN_DIR, **env_extra}
    cmd = [TBO, "test", "-b", "Vulkan1"]
    if ops:
        cmd += ["-o", ops]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    txt = ANSI_RE.sub("", p.stdout + "\n" + p.stderr)
    summary_lines = [ln.strip() for ln in txt.splitlines() if "tests passed" in ln or "backends passed" in ln]
    fails = [ln.strip() for ln in txt.splitlines() if ("FAIL" in ln or "ERROR" in ln) and "tests passed" not in ln]
    return {
        "rc": p.returncode,
        "summary": summary_lines,
        "fails": fails[:20],
        "passed": (p.returncode == 0 and not fails and bool(summary_lines)),
    }


def run_bf16_canon5_d2() -> dict:
    wait_idle()
    args = [
        "-m", PROMOTED, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
    ]
    lp = Path("/tmp/p16_g2_bf16_c5_d2.log")
    srv = start_server("vk", args, lp, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=240)
    tgs = []
    tot_dn = tot_da = 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for _, msgs in PROMPTS:
            res = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=240)
            tim = res.get("timings", {}) or {}
            tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
            tot_dn += int(tim.get("draft_n", 0) or 0)
            tot_da += int(tim.get("draft_n_accepted", 0) or 0)
    finally:
        srv.stop()
        lp.unlink(missing_ok=True)
    mean_tps = round(sum(tgs) / len(tgs), 2)
    acc = round(tot_da / tot_dn, 4) if tot_dn else None
    return {
        "mean_tg_tps": mean_tps,
        "per_prompt_tps": [round(x, 2) for x in tgs],
        "acc_rate": acc,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
        "baseline_opt14_tps": 194.32,
        "baseline_opt14_acc": 0.6782,
        "delta_pct": round((mean_tps / 194.32 - 1.0) * 100.0, 2),
        "passed": mean_tps >= 194.32 * 0.985,
    }


def main() -> None:
    out: dict = {"kill_switches": {}}
    print("=== [1/3] Full test-backend-ops -b Vulkan1 ===", flush=True)
    out["full_tbo"] = run_tbo(None, {})
    print(f"  full_tbo: passed={out['full_tbo']['passed']} {out['full_tbo']['summary']}", flush=True)

    print("=== [2/3] Kill-switch TBO checks ===", flush=True)
    checks = [
        ("disable_lmhead_screen_iq4_xs", "MUL_MAT", {"GGML_VK_DISABLE_LMHEAD_SCREEN_IQ4_XS": "1"}),
        ("disable_moe_down_iq3", "MUL_MAT_ID", {"GGML_VK_DISABLE_MOE_DOWN_IQ3": "1"}),
        ("disable_lmhead_screen", "MUL_MAT", {"GGML_VK_DISABLE_LMHEAD_SCREEN": "1"}),
        ("disable_lmhead_screen_sampled", "MUL_MAT", {"GGML_VK_DISABLE_LMHEAD_SCREEN_SAMPLED": "1"}),
        ("disable_iq_moe_w32", "MUL_MAT_ID", {"GGML_VK_DISABLE_IQ_MOE_W32": "1"}),
        ("disable_moe_down_opt", "MUL_MAT_ID", {"GGML_VK_DISABLE_MOE_DOWN_OPT": "1"}),
        ("disable_moe_n3_sched_opt", "MUL_MAT_ID", {"GGML_VK_DISABLE_MOE_N3_SCHED_OPT": "1"}),
        ("disable_gdn_wab_fused", "GATED_DELTA_NET", {"GGML_VK_DISABLE_GDN_WAB_FUSED": "1"}),
        ("disable_topk_moe_fast", "ARGSORT", {"GGML_VK_DISABLE_TOPK_MOE_FAST": "1"}),
    ]
    for name, op, env_extra in checks:
        r = run_tbo(op, env_extra)
        out["kill_switches"][name] = {"op": op, "env": env_extra, **r}
        print(f"  [{name:32s}] op={op:15s} passed={r['passed']} {r['summary']}", flush=True)
    out["kill_switches"]["enable_async_upload_ref"] = "verified in runs/phase16/track16d/16d1_verify.json"

    print("=== [3/3] BF16NoIQ1S canon5 d2 regression check ===", flush=True)
    out["bf16noiq1s_canon5_d2"] = run_bf16_canon5_d2()
    print(f"  bf16_c5_d2: {out['bf16noiq1s_canon5_d2']}", flush=True)

    ks_ok = all(v["passed"] for k, v in out["kill_switches"].items() if isinstance(v, dict))
    out["all_passed"] = bool(out["full_tbo"]["passed"] and ks_ok and out["bf16noiq1s_canon5_d2"]["passed"])
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {OUT} | all_passed={out['all_passed']}", flush=True)
    if not out["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
