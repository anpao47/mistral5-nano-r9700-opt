#!/usr/bin/env python3
"""Phase 21 Gate 2: full test-backend-ops -b Vulkan1, kill switches, and tool-calling regression (10/10).

Public-safe: zero hardcoded IPs, personal paths, private repo names, or secrets.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from phase21_spec_hermes_bench import detect_gpu_vram_sysfs  # noqa: E402
import phase21_spec_hermes_bench as b21  # noqa: E402
import phase21_21d_21e_verify as v21  # noqa: E402

BIN_DIR = Path(os.environ.get("LLAMA_BIN_DIR", str(REPO_ROOT / "build-vk/bin")))
TBO = BIN_DIR / "test-backend-ops"
MODEL = os.environ.get(
    "MISTRAL5_MODEL_PATH",
    str(Path.home() / "Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"),
)
PORT = int(os.environ.get("TEST_PORT", "18080"))
VRAM_SYSFS = detect_gpu_vram_sysfs()
OUT = REPO_ROOT / "runs/phase21/gate2/gate2_ops.json"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mK]")
NM12_M6 = ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "2", "--spec-ngram-mod-n-max", "6", "--spec-ngram-mod-n-match", "12"]


def read_vram_mib() -> float:
    return int(VRAM_SYSFS.read_text().strip()) / 1048576.0


def wait_idle(max_mib: float = 500.0, timeout_s: int = 30) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if read_vram_mib() < max_mib:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy ({VRAM_SYSFS}): {read_vram_mib():.1f} MiB")


def read_proc_vmswap_mib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def run_tbo(ops: str | None, env_extra: dict[str, str]) -> dict[str, Any]:
    wait_idle()
    env = {**os.environ, "LD_LIBRARY_PATH": str(BIN_DIR), **env_extra}
    cmd = [str(TBO), "test", "-b", "Vulkan1"]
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


def start_raw_server(spec_args: list[str], env_extra: dict[str, str], log_path: Path, lv4: bool = False) -> tuple[subprocess.Popen, list[float], threading.Event, threading.Thread, Any]:
    wait_idle()
    args = [
        str(BIN_DIR / "llama-server"),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-m", MODEL, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "98304", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0",
        "--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32",
        "--backend-sampling", "--reasoning-budget", "4096",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ] + (["-lv", "4"] if lv4 else []) + spec_args
    env = {**os.environ, "LD_LIBRARY_PATH": str(BIN_DIR), "GGML_VK_MAX_CACHED_GRAPHS": "16", **env_extra}
    log_f = open(log_path, "w")
    proc = subprocess.Popen(args, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    stats = [read_vram_mib(), 0.0]  # peak_vram, peak_vmswap
    stop = threading.Event()

    def mon() -> None:
        while not stop.is_set():
            v = read_vram_mib()
            if v > stats[0]:
                stats[0] = v
            ps = read_proc_vmswap_mib(proc.pid)
            if ps > stats[1]:
                stats[1] = ps
            stop.wait(0.25)

    th = threading.Thread(target=mon, daemon=True)
    th.start()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 300:
        if proc.poll() is not None:
            stop.set()
            th.join(timeout=2)
            log_f.close()
            tail = log_path.read_text(errors="replace")[-1200:]
            raise RuntimeError(f"llama-server exited rc={proc.returncode}: {tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    return proc, stats, stop, th, log_f
        except Exception:
            pass
        time.sleep(1.0)
    stop.set()
    proc.kill()
    proc.wait(timeout=10)
    th.join(timeout=2)
    log_f.close()
    raise RuntimeError("llama-server not healthy within 300s")


def stop_raw_server(proc: subprocess.Popen, stop: threading.Event, th: threading.Thread, log_f: Any) -> None:
    stop.set()
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    th.join(timeout=2)
    log_f.close()
    time.sleep(1.5)


def smoke_chat(label: str, spec_args: list[str], env_extra: dict[str, str], expect_log: str | None = None) -> dict[str, Any]:
    lp = Path(f"/tmp/p21_g2_{label}.log")
    proc, stats, stop, th, log_f = start_raw_server(spec_args, env_extra, lp, lv4=(expect_log is not None))
    try:
        def post(msg: str, temp: float, extra: dict[str, Any]) -> str:
            payload = {
                "messages": [{"role": "user", "content": msg}],
                "max_tokens": 32, "temperature": temp, "seed": 42,
                "chat_template_kwargs": {"enable_thinking": False},
                **extra,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            return ((obj["choices"][0]["message"].get("content") or "").strip())

        c1 = post("What is 17 * 23? Answer with just the number.", 0.0, {})
        c2 = post("Name two primary colors.", 0.7, {"top_p": 0.95, "top_k": 40})
    finally:
        stop_raw_server(proc, stop, th, log_f)
    log_matched = True
    if expect_log is not None and lp.exists():
        log_matched = re.search(expect_log, lp.read_text(errors="replace")) is not None
    lp.unlink(missing_ok=True)
    ok = ("391" in c1) and bool(c2) and log_matched and stats[0] < 32300.0 and stats[1] == 0.0
    return {
        "passed": ok, "greedy": c1, "sampled": c2, "expect_log": expect_log,
        "log_matched": log_matched, "peak_vram_mib": round(stats[0], 1), "proc_vmswap_mib": round(stats[1], 1),
    }


def smoke_shadow_ngram_toggle(enabled: bool) -> dict[str, Any]:
    env_extra = {} if enabled else {"LLAMA_SERVER_DISABLE_SHADOW_NGRAM": "1"}
    lp = Path(f"/tmp/p21_g2_shadow_{'on' if enabled else 'off'}.log")
    proc, stats, stop, th, log_f = start_raw_server(NM12_M6, env_extra, lp, lv4=True)
    try:
        item = b21.HERMES_NUMBERED_EDITS[0]
        r, dt = b21.post_chat(PORT, {
            "model": "mistral5-nano-max",
            "messages": item["messages"],
            "tools": item["tools"],
            "max_tokens": item["max_tokens"],
            "temperature": 0.0,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        st = b21.extract_stats(r, dt)
    finally:
        stop_raw_server(proc, stop, th, log_f)
    log_matched = False
    if lp.exists():
        log_matched = re.search(r"n_rs_seq\s*=\s*6", lp.read_text(errors="replace")) is not None
    lp.unlink(missing_ok=True)
    acc = int(st.get("draft_n_accepted", 0))
    dn = int(st.get("draft_n", 0))
    acc_pct = (100.0 * acc / dn) if dn > 0 else 0.0
    ok_thresh = (acc >= 700 and acc_pct >= 85.0) if enabled else (acc < 400)
    ok = ok_thresh and log_matched and stats[0] < 32300.0 and stats[1] == 0.0
    return {
        "enabled": enabled, "passed": ok, "task": item["name"],
        "draft_n": dn, "draft_n_accepted": acc, "acc_pct": round(acc_pct, 2),
        "tg_tps": round(float(st.get("tg_tps", 0.0)), 2),
        "log_matched": log_matched,
        "peak_vram_mib": round(stats[0], 1), "proc_vmswap_mib": round(stats[1], 1),
    }


def smoke_canonical_toggle(enabled: bool) -> dict[str, Any]:
    env_extra = {} if enabled else {"LLAMA_SERVER_DISABLE_CANONICAL_MSG_CACHE": "1"}
    lp = Path(f"/tmp/p21_g2_canon_{'on' if enabled else 'off'}.log")
    proc, stats, stop, th, log_f = start_raw_server(["--spec-type", "none"], env_extra, lp, lv4=False)
    try:
        res = v21.run_3turn_canonical(PORT, stream_t1=False)
    finally:
        stop_raw_server(proc, stop, th, log_f)
    lp.unlink(missing_ok=True)
    perts = res["perturbations"]
    rev_pct = perts["reverse_pretty"]["turn2_retention_pct"]
    sem_pct = perts["semantic_change"]["turn2_retention_pct"]
    ok = ((rev_pct > 95.0) if enabled else (rev_pct < 80.0)) and (sem_pct < 80.0) and stats[0] < 32300.0 and stats[1] == 0.0
    return {
        "enabled": enabled, "passed": ok,
        "exact_cache_pct": perts["exact"]["turn2_retention_pct"],
        "reverse_pretty_cache_pct": rev_pct,
        "semantic_change_cache_pct": sem_pct,
        "reverse_pretty_prompt_ms": perts["reverse_pretty"]["prompt_ms"],
        "peak_vram_mib": round(stats[0], 1),
        "proc_vmswap_mib": round(stats[1], 1),
    }


def run_tool_regression(label: str, spec_args: list[str], runs: int = 10) -> dict[str, Any]:
    lp = Path(f"/tmp/p21_g2_toolreg_{label}.log")
    proc, stats, stop, th, log_f = start_raw_server(spec_args, {}, lp, lv4=False)
    out_json = OUT.parent / f"tool_reg_{label}.json"
    try:
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts/phase20_tool_calling_regression.py"),
            "--no-auth",
            "--base-url", f"http://127.0.0.1:{PORT}/v1",
            "--runs", str(runs),
            "--out", str(out_json),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        summary = (p.stdout or "").strip().splitlines()[-12:]
        data = json.loads(out_json.read_text()) if out_json.exists() else {}
        n_res = len(data.get("results") or [])
        err_n = int(data.get("errors", -1))
        corrupt_n = int(data.get("corrupt_failures", -1))
        ok = (
            p.returncode == 0
            and data.get("passed") is True
            and err_n == 0
            and corrupt_n == 0
            and n_res == runs
        )
        return {
            "passed": ok,
            "rc": p.returncode,
            "summary": summary,
            "data_summary": {
                "passed": data.get("passed"),
                "errors": err_n,
                "corrupt_failures": corrupt_n,
                "total_runs": n_res,
            },
            "peak_vram_mib": round(stats[0], 1),
            "proc_vmswap_mib": round(stats[1], 1),
            "out_json": str(out_json.relative_to(REPO_ROOT)),
        }
    finally:
        stop_raw_server(proc, stop, th, log_f)
        lp.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "tbo", "smokes", "tools"], default="all")
    args = ap.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = json.loads(OUT.read_text()) if OUT.exists() else {"kill_switches": {}, "server_smokes": {}, "tool_regression": {}}
    rel_bin = str(BIN_DIR.relative_to(REPO_ROOT)) if BIN_DIR.is_relative_to(REPO_ROOT) else BIN_DIR.name
    out["bin_dir"] = rel_bin
    out["vram_sysfs"] = str(VRAM_SYSFS)

    if args.part in ("all", "tbo"):
        print("=== [1/3] Full test-backend-ops -b Vulkan1 ===", flush=True)
        out["full_tbo"] = run_tbo(None, {})
        print(f"  full_tbo: passed={out['full_tbo']['passed']} {out['full_tbo']['summary']}", flush=True)

        print("=== [1b/3] Key inherited Vulkan kill switches (9 checks) ===", flush=True)
        checks = [
            ("disable_indexer_k_quant", "LIGHTNING_INDEXER", {"GGML_VK_DISABLE_INDEXER_K_QUANT": "1"}),
            ("disable_gdn_replay_fuse", "GATED_DELTA_NET", {"GGML_VK_DISABLE_GDN_REPLAY_FUSE": "1"}),
            ("disable_indexer_longctx_opt", "TOP_K,TOP_K_MASK,LIGHTNING_INDEXER", {"GGML_VK_DISABLE_INDEXER_LONGCTX_OPT": "1"}),
            ("disable_fa_longctx_opt", "FLASH_ATTN_EXT", {"GGML_VK_DISABLE_FA_LONGCTX_OPT": "1"}),
            ("disable_prealloc_y_ring", "MUL_MAT", {"GGML_VK_DISABLE_PREALLOC_Y_RING": "1"}),
            ("disable_lmhead_screen_iq4_xs", "MUL_MAT", {"GGML_VK_DISABLE_LMHEAD_SCREEN_IQ4_XS": "1"}),
            ("disable_moe_router_opt_mm", "MUL_MAT", {"GGML_VK_DISABLE_MOE_ROUTER_OPT": "1"}),
            ("disable_mmid_w32_opt", "MUL_MAT_ID", {"GGML_VK_DISABLE_MMID_W32_OPT": "1"}),
            ("disable_graph_retire_stale", "MUL_MAT", {"GGML_VK_DISABLE_GRAPH_RETIRE_STALE": "1"}),
        ]
        for name, op, env_extra in checks:
            r = run_tbo(op, env_extra)
            out["kill_switches"][name] = {"op": op, "env": env_extra, **r}
            print(f"  [{name:30s}] op={op:34s} passed={r['passed']} {r['summary']}", flush=True)

    if args.part in ("all", "smokes"):
        print("=== [2/3] Server kill-switch smokes (21C, 21D, DRAFTLESS_SPEC_OPT, ITL_OPT) ===", flush=True)
        for enabled in (True, False):
            tag = f"shadow_ngram_{'on' if enabled else 'off'}"
            r = smoke_shadow_ngram_toggle(enabled)
            out["server_smokes"][tag] = r
            print(f"  [{tag:24s}] passed={r['passed']} acc={r['draft_n_accepted']}/{r['draft_n']} ({r['acc_pct']}%) tg={r['tg_tps']} log_ok={r['log_matched']} vram={r['peak_vram_mib']}", flush=True)

        for label, sargs, env_extra, exp_re in [
            ("draftless_spec_opt_off", NM12_M6, {"LLAMA_SERVER_DISABLE_DRAFTLESS_SPEC_OPT": "1"}, r"n_rs_seq\s*=\s*0"),
            ("itl_opt_on",             ["--spec-type", "none"], {},                              None),
            ("itl_opt_off",            ["--spec-type", "none"], {"LLAMA_SERVER_DISABLE_ITL_OPT": "1"}, None),
        ]:
            r = smoke_chat(label, sargs, env_extra, exp_re)
            out["server_smokes"][label] = r
            print(f"  [{label:24s}] passed={r['passed']} greedy={r['greedy']!r} log_ok={r['log_matched']} vram={r['peak_vram_mib']} swap={r['proc_vmswap_mib']}", flush=True)

        for enabled in (True, False):
            tag = f"canonical_cache_{'on' if enabled else 'off'}"
            r = smoke_canonical_toggle(enabled)
            out["server_smokes"][tag] = r
            print(f"  [{tag:24s}] passed={r['passed']} rev={r['reverse_pretty_cache_pct']}% sem={r['semantic_change_cache_pct']}% ms={r['reverse_pretty_prompt_ms']} vram={r['peak_vram_mib']}", flush=True)

    if args.part in ("all", "tools"):
        print("=== [3/3] Tool-calling regression (10/10) on 1x96K mod_nm12_m6 & none ===", flush=True)
        for label, sargs in [("mod_nm12_m6", NM12_M6), ("none", ["--spec-type", "none"])]:
            r = run_tool_regression(label, sargs, runs=10)
            out["tool_regression"][label] = r
            print(f"  [toolreg {label:12s}] passed={r['passed']} rc={r['rc']} vram={r['peak_vram_mib']} swap={r['proc_vmswap_mib']} {r['data_summary']}", flush=True)

    full_ok = bool(out.get("full_tbo", {}).get("passed"))
    ks_ok = bool(out.get("kill_switches")) and all(v["passed"] for v in out["kill_switches"].values())
    sm_ok = bool(out.get("server_smokes")) and all(v["passed"] for v in out["server_smokes"].values())
    tr_ok = bool(out.get("tool_regression")) and all(v["passed"] for v in out["tool_regression"].values())
    out["all_passed"] = full_ok and ks_ok and sm_ok and tr_ok
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {OUT} | all_passed={out['all_passed']} (tbo={full_ok} ks={ks_ok} sm={sm_ok} tr={tr_ok})", flush=True)
    if not out["all_passed"] and args.part == "all":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
