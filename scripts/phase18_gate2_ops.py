#!/usr/bin/env python3
"""Track 18C Gate 2: full test-backend-ops -b Vulkan1 + ALL opt16 (18A) and inherited kill switches."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT

TBO = str(REPO_ROOT / "build-vk/bin/test-backend-ops")
BIN_DIR = str(REPO_ROOT / "build-vk/bin")
OUT = REPO_ROOT / "runs/phase18/gate2/gate2_ops.json"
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
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    txt = ANSI_RE.sub("", p.stdout + "\n" + p.stderr)
    summary_lines = [ln.strip() for ln in txt.splitlines() if "tests passed" in ln or "backends passed" in ln]
    fails = [ln.strip() for ln in txt.splitlines() if ("FAIL" in ln or "ERROR" in ln) and "tests passed" not in ln]
    return {
        "rc": p.returncode,
        "summary": summary_lines,
        "fails": fails[:20],
        "passed": (p.returncode == 0 and not fails and bool(summary_lines)),
    }


def main() -> None:
    out: dict = {"kill_switches": {}}
    print("=== [1/2] Full test-backend-ops -b Vulkan1 ===", flush=True)
    out["full_tbo"] = run_tbo(None, {})
    print(f"  full_tbo: passed={out['full_tbo']['passed']} {out['full_tbo']['summary']}", flush=True)

    print("=== [2/2] Kill-switch TBO checks (new 18A + inherited) ===", flush=True)
    checks = [
        # New Track 18A kill switches
        ("disable_prealloc_y_ring", "MUL_MAT", {"GGML_VK_DISABLE_PREALLOC_Y_RING": "1"}),
        ("disable_mmid_w32_iq3_nolds", "MUL_MAT_ID", {"GGML_VK_DISABLE_MMID_W32_IQ3_NOLDS": "1"}),
        ("disable_moe_router_opt_mm", "MUL_MAT", {"GGML_VK_DISABLE_MOE_ROUTER_OPT": "1"}),
        ("disable_moe_router_opt_argsort", "ARGSORT", {"GGML_VK_DISABLE_MOE_ROUTER_OPT": "1"}),
        ("disable_iq3_matvec_tpb16", "MUL_MAT", {"GGML_VK_DISABLE_IQ3_MATVEC_TPB16": "1"}),
        ("disable_q8_matvec_r2", "MUL_MAT", {"GGML_VK_DISABLE_Q8_MATVEC_R2": "1"}),
        # Inherited opt14/opt15 kill switches
        ("disable_lmhead_screen_iq4_xs", "MUL_MAT", {"GGML_VK_DISABLE_LMHEAD_SCREEN_IQ4_XS": "1"}),
        ("disable_moe_down_iq3", "MUL_MAT_ID", {"GGML_VK_DISABLE_MOE_DOWN_IQ3": "1"}),
        ("disable_mmid_w32_opt", "MUL_MAT_ID", {"GGML_VK_DISABLE_MMID_W32_OPT": "1"}),
        ("disable_fused_q8_1", "MUL_MAT", {"GGML_VK_DISABLE_FUSED_Q8_1": "1"}),
        ("disable_gdn_wab_fuse", "GATED_DELTA_NET", {"GGML_VK_DISABLE_GDN_WAB_FUSE": "1"}),
        ("disable_gdn_epilogue_fuse", "GATED_DELTA_NET", {"GGML_VK_DISABLE_GDN_EPILOGUE_FUSE": "1"}),
        ("disable_topk_moe_fast", "ARGSORT", {"GGML_VK_DISABLE_TOPK_MOE_FAST": "1"}),
    ]
    for name, op, env_extra in checks:
        r = run_tbo(op, env_extra)
        out["kill_switches"][name] = {"op": op, "env": env_extra, **r}
        print(f"  [{name:32s}] op={op:15s} passed={r['passed']} {r['summary']}", flush=True)

    ks_ok = all(v["passed"] for v in out["kill_switches"].values())
    out["all_passed"] = bool(out["full_tbo"]["passed"] and ks_ok)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {OUT} | all_passed={out['all_passed']}", flush=True)
    if not out["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
