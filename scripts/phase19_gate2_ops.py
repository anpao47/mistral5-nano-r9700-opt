#!/usr/bin/env python3
"""Track 19D Gate 2: full test-backend-ops -b Vulkan1 + ALL opt17 (Phase 19) and 13 inherited opt16 kill switches."""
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

TBO = str(REPO_ROOT / "build-vk/bin/test-backend-ops")
BIN_DIR = str(REPO_ROOT / "build-vk/bin")
MODEL = "/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"
OUT = REPO_ROOT / "runs/phase19/gate2/gate2_ops.json"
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


def run_server_smoke(label: str, env_extra: dict) -> dict:
    wait_idle()
    lp = Path(f"/tmp/p19_g2_{label}.log")
    args = [
        "-m", MODEL, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0", "--slot-prompt-similarity", "0.50",
        "--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32",
        "--backend-sampling", "--reasoning-budget", "16384",
    ]
    old_env = {k: os.environ.get(k) for k in env_extra}
    os.environ.update(env_extra)
    try:
        srv = start_server("vk", args, lp, port=18080, wait_timeout=300)
        try:
            r1 = srv.chat([{"role": "user", "content": "What is 17 * 23? Answer with just the number."}], max_tokens=24, temperature=0.0, seed=42, timeout_s=120)
            c1 = r1["choices"][0]["message"]["content"].strip()
            r2 = srv.chat([{"role": "user", "content": "Name two primary colors."}], max_tokens=24, temperature=0.7, seed=42, extra={"top_p": 0.95, "top_k": 40}, timeout_s=120)
            c2 = r2["choices"][0]["message"]["content"].strip()
            ok = ("391" in c1) and bool(c2)
            return {"passed": ok, "greedy": c1, "sampled": c2, "peak_vram_mib": round(srv.peak_vram_mib, 1)}
        finally:
            srv.stop()
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        lp.unlink(missing_ok=True)
        time.sleep(1.5)


def main() -> None:
    out: dict = {"kill_switches": {}, "server_smokes": {}}
    print("=== [1/3] Full test-backend-ops -b Vulkan1 ===", flush=True)
    out["full_tbo"] = run_tbo(None, {})
    print(f"  full_tbo: passed={out['full_tbo']['passed']} {out['full_tbo']['summary']}", flush=True)

    print("=== [2/3] Kill-switch TBO checks (new Phase 19 + 13 inherited opt16) ===", flush=True)
    checks = [
        # New Phase 19 kill switches
        ("disable_indexer_longctx_opt", "TOP_K,TOP_K_MASK,LIGHTNING_INDEXER", {"GGML_VK_DISABLE_INDEXER_LONGCTX_OPT": "1"}),
        ("disable_fa_longctx_opt", "FLASH_ATTN_EXT", {"GGML_VK_DISABLE_FA_LONGCTX_OPT": "1"}),
        # Inherited Track 18A kill switches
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
        print(f"  [{name:32s}] op={op:36s} passed={r['passed']} {r['summary']}", flush=True)

    print("=== [3/3] Live server smoke for LLAMA_SERVER_DISABLE_ITL_OPT ===", flush=True)
    for label, env_extra in [
        ("itl_opt_on", {}),
        ("itl_opt_off", {"LLAMA_SERVER_DISABLE_ITL_OPT": "1"}),
    ]:
        r = run_server_smoke(label, env_extra)
        out["server_smokes"][label] = r
        print(f"  [{label:16s}] passed={r['passed']} greedy={r['greedy']!r} vram={r['peak_vram_mib']}", flush=True)

    ks_ok = all(v["passed"] for v in out["kill_switches"].values())
    sm_ok = all(v["passed"] for v in out["server_smokes"].values())
    out["all_passed"] = bool(out["full_tbo"]["passed"] and ks_ok and sm_ok)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {OUT} | all_passed={out['all_passed']}", flush=True)
    if not out["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
