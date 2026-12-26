#!/usr/bin/env python3
"""Track 20E Gate 2: full test-backend-ops -b Vulkan1 + ALL 17 TBO kill switches + 4 live server smokes for opt18-rc1."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.dont_write_bytecode = True
sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server  # noqa: E402

TBO = str(REPO_ROOT / "build-vk/bin/test-backend-ops")
BIN_DIR = str(REPO_ROOT / "build-vk/bin")
MODEL = "/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"
OUT = REPO_ROOT / "runs/phase20/gate2/gate2_ops.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mK]")


def wait_idle() -> None:
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError("GPU busy: %d" % v)


def read_proc_vmswap_mib(pid: int) -> float:
    try:
        for line in Path("/proc/%d/status" % pid).read_text().splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def run_tbo(ops: Optional[str], env_extra: Dict[str, str]) -> Dict:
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


def run_server_smoke(label: str, spec_args: List[str], env_extra: Dict[str, str], expect_log: Optional[str] = None) -> Dict:
    wait_idle()
    lp = Path("/tmp/p20_g2_%s.log" % label)
    args = [
        "-m", MODEL, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0", "--slot-prompt-similarity", "0.50",
        "--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32",
        "--backend-sampling", "--reasoning-budget", "8192",
    ] + (["-lv", "4"] if expect_log is not None else []) + spec_args
    old_env = {k: os.environ.get(k) for k in env_extra}
    os.environ.update(env_extra)
    log_matched = False
    log_lines: List[str] = []
    max_vmswap = [0.0]
    try:
        srv = start_server("vk", args, lp, port=18080, wait_timeout=300)
        stop_sw = threading.Event()

        def sw_mon() -> None:
            while not stop_sw.is_set():
                s = read_proc_vmswap_mib(srv.proc.pid)
                if s > max_vmswap[0]:
                    max_vmswap[0] = s
                time.sleep(0.25)

        th = threading.Thread(target=sw_mon, daemon=True)
        th.start()
        try:
            extra_nt = {"chat_template_kwargs": {"enable_thinking": False}}
            r1 = srv.chat([{"role": "user", "content": "What is 17 * 23? Answer with just the number."}], max_tokens=32, temperature=0.0, seed=42, extra=extra_nt, timeout_s=120)
            c1 = (r1["choices"][0]["message"].get("content") or "").strip()
            r2 = srv.chat([{"role": "user", "content": "Name two primary colors."}], max_tokens=32, temperature=0.7, seed=42, extra={"top_p": 0.95, "top_k": 40, **extra_nt}, timeout_s=120)
            c2 = (r2["choices"][0]["message"].get("content") or "").strip()
        finally:
            stop_sw.set()
            th.join(timeout=2)
            srv.stop()
        if lp.exists():
            txt = lp.read_text(errors="replace")
            log_lines = [ln for ln in txt.splitlines() if "n_rs_seq" in ln or "rs_replay" in ln][:6]
            log_matched = True if expect_log is None else (re.search(expect_log, txt) is not None)
        ok = ("391" in c1) and bool(c2) and log_matched and srv.peak_vram_mib < 32300.0 and max_vmswap[0] == 0.0
        return {
            "passed": ok, "greedy": c1, "sampled": c2,
            "peak_vram_mib": round(srv.peak_vram_mib, 1),
            "proc_vmswap_mib": round(max_vmswap[0], 1),
            "expect_log": expect_log, "log_matched": log_matched, "log_lines": log_lines,
        }
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        lp.unlink(missing_ok=True)
        time.sleep(1.5)


def main() -> None:
    only_smokes = "--only-smokes" in sys.argv
    out: Dict = json.loads(OUT.read_text()) if (only_smokes and OUT.exists()) else {"kill_switches": {}, "server_smokes": {}}
    if not only_smokes:
        print("=== [1/3] Full test-backend-ops -b Vulkan1 ===", flush=True)
        out["full_tbo"] = run_tbo(None, {})
        print("  full_tbo: passed=%s %s" % (out["full_tbo"]["passed"], out["full_tbo"]["summary"]), flush=True)

        print("=== [2/3] Kill-switch TBO checks (2 new Phase 20 + 2 opt17 + 13 opt16 = 17 checks) ===", flush=True)
        checks = [
            # New Phase 20 kill switches (2)
            ("disable_indexer_k_quant", "LIGHTNING_INDEXER", {"GGML_VK_DISABLE_INDEXER_K_QUANT": "1"}),
            ("disable_gdn_replay_fuse", "GATED_DELTA_NET", {"GGML_VK_DISABLE_GDN_REPLAY_FUSE": "1"}),
            # Inherited Phase 19 (opt17) kill switches (2)
            ("disable_indexer_longctx_opt", "TOP_K,TOP_K_MASK,LIGHTNING_INDEXER", {"GGML_VK_DISABLE_INDEXER_LONGCTX_OPT": "1"}),
            ("disable_fa_longctx_opt", "FLASH_ATTN_EXT", {"GGML_VK_DISABLE_FA_LONGCTX_OPT": "1"}),
            # Inherited opt16 kill switches (13 checks across 12 unique env vars)
            ("disable_prealloc_y_ring", "MUL_MAT", {"GGML_VK_DISABLE_PREALLOC_Y_RING": "1"}),
            ("disable_mmid_w32_iq3_nolds", "MUL_MAT_ID", {"GGML_VK_DISABLE_MMID_W32_IQ3_NOLDS": "1"}),
            ("disable_moe_router_opt_mm", "MUL_MAT", {"GGML_VK_DISABLE_MOE_ROUTER_OPT": "1"}),
            ("disable_moe_router_opt_argsort", "ARGSORT", {"GGML_VK_DISABLE_MOE_ROUTER_OPT": "1"}),
            ("disable_iq3_matvec_tpb16", "MUL_MAT", {"GGML_VK_DISABLE_IQ3_MATVEC_TPB16": "1"}),
            ("disable_q8_matvec_r2", "MUL_MAT", {"GGML_VK_DISABLE_Q8_MATVEC_R2": "1"}),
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
            print("  [%s] op=%s passed=%s %s" % (name.ljust(30), op.ljust(34), r["passed"], r["summary"]), flush=True)

    out["server_smokes"] = {}

    print("=== [3/3] 4 Live server smokes (ITL_OPT + DRAFTLESS_SPEC_OPT) ===", flush=True)
    nm16_m12 = ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "12", "--spec-ngram-mod-n-match", "16"]
    for label, sargs, env_extra, exp_re in [
        ("itl_opt_on",             ["--spec-type", "none"], {}, None),
        ("itl_opt_off",            ["--spec-type", "none"], {"LLAMA_SERVER_DISABLE_ITL_OPT": "1"}, None),
        ("draftless_spec_opt_on",  nm16_m12, {}, r"n_rs_seq\s*=\s*12"),
        ("draftless_spec_opt_off", nm16_m12, {"LLAMA_SERVER_DISABLE_DRAFTLESS_SPEC_OPT": "1"}, r"n_rs_seq\s*=\s*0"),
    ]:
        r = run_server_smoke(label, sargs, env_extra, exp_re)
        out["server_smokes"][label] = r
        print("  [%s] passed=%s greedy=%r log_ok=%s vram=%s swap=%s" % (
            label.ljust(22), r["passed"], r["greedy"], r["log_matched"], r["peak_vram_mib"], r["proc_vmswap_mib"]), flush=True)

    ks_ok = all(v["passed"] for v in out["kill_switches"].values())
    sm_ok = all(v["passed"] for v in out["server_smokes"].values())
    out["all_passed"] = bool(out["full_tbo"]["passed"] and ks_ok and sm_ok)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE %s | all_passed=%s" % (OUT, out["all_passed"]), flush=True)
    if not out["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
