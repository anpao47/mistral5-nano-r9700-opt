#!/usr/bin/env python3
"""Phase 21 Gate 3: PPL, llama-bench ABBA (opt18-rc3 vs opt19-rc1), 2x64K suite, Qualify10, needle64k & spec bench.

Public-safe: zero hardcoded IPs, personal paths, private repo names, or secrets.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "harness"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from phase21_spec_hermes_bench import detect_gpu_vram_sysfs  # noqa: E402
VRAM_SYSFS = detect_gpu_vram_sysfs()
VRAM_TOTAL_SYSFS = VRAM_SYSFS.with_name("mem_info_vram_total")

# Patch legacy card1 paths inside imported Phase 0/20 modules before use.
import phase0_common as p0c  # noqa: E402
p0c.CARD1_VRAM_USED = VRAM_SYSFS
p0c.CARD1_VRAM_TOTAL = VRAM_TOTAL_SYSFS
p0c.REPO_ROOT = REPO_ROOT

from phase0_common import read_swap_used_mib, read_vram_used_mib, start_server  # noqa: E402
from phase0_gate3_mtp import PROMPTS  # noqa: E402
import phase0_qualify10 as q10_mod  # noqa: E402
import phase20_step0_diag as d0  # noqa: E402
d0.CARD1_VRAM_USED = VRAM_SYSFS
d0.REPO_ROOT = REPO_ROOT

BIN_19 = REPO_ROOT / "build-vk/bin"
BIN_18 = REPO_ROOT / "builds/mistral5-nano-opt18-rc3/bin"
MODEL = os.environ.get(
    "MISTRAL5_MODEL_PATH",
    str(Path.home() / "Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"),
)
EVAL_TXT = os.environ.get(
    "EVAL_WIKITEXT_PATH",
    str(Path.home() / "experiments/realtime1-mini-viability/calib/eval_wikitext_test.txt"),
)
ITL_PY = os.environ.get(
    "BENCH_ITL_PY",
    str(Path.home() / "Projects/Qwen4_35B_A3B Optimization/scripts/bench_concurrent_itl.py"),
)
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
STEP1B = str(REPO_ROOT / "scripts/phase4_step1b_existing.py")
OUT_DIR = REPO_ROOT / "runs/phase21/gate3"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wait_idle() -> None:
    v = 0.0
    for _ in range(60):
        v = read_vram_used_mib()
        if v < 500.0:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy ({VRAM_SYSFS}): {v:.1f} MiB")


def read_proc_vmswap_mib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def run_ppl() -> dict[str, Any]:
    wait_idle()
    env = {**os.environ, "LD_LIBRARY_PATH": str(BIN_19)}
    cmd = [
        str(BIN_19 / "llama-perplexity"), "-m", MODEL, "-ngl", "99", "-dev", "Vulkan1",
        "-fa", "on", "-c", "512", "--chunks", "25", "-f", EVAL_TXT, "--check-tensors",
    ]
    sw0 = read_swap_used_mib()
    peak_v = [read_vram_used_mib()]
    peak_sw = [0.0]
    stop = threading.Event()

    def mon() -> None:
        while not stop.is_set():
            v = read_vram_used_mib()
            if v > peak_v[0]:
                peak_v[0] = v
            sd = read_swap_used_mib() - sw0
            if sd > peak_sw[0]:
                peak_sw[0] = sd
            time.sleep(0.25)

    t0 = time.monotonic()
    th = threading.Thread(target=mon, daemon=True)
    th.start()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    finally:
        stop.set()
        th.join(timeout=2)
    txt = p.stdout + "\n" + p.stderr
    if p.returncode != 0:
        raise RuntimeError(f"PPL failed rc={p.returncode}:\n{txt[-1200:]}")
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    if not m:
        raise RuntimeError(f"PPL parse failed:\n{txt[-600:]}")
    ppl = float(m.group(1))
    se = float(m.group(2))
    rec = {
        "ppl": ppl,
        "se": se,
        "delta_vs_opt18": round(ppl - 6.5940, 4),
        "passed": abs(ppl - 6.5940) < 0.005,
        "peak_vram_mib": round(peak_v[0], 1),
        "peak_swap_delta_mib": round(peak_sw[0], 1),
        "wall_s": round(time.monotonic() - t0, 2),
    }
    (OUT_DIR / "ppl.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(
        f"  [PPL] {ppl:.4f} +/- {se:.4f} (delta={rec['delta_vs_opt18']:+.4f}) "
        f"vram={rec['peak_vram_mib']} swap_d={rec['peak_swap_delta_mib']} wall={rec['wall_s']}s",
        flush=True,
    )
    return rec


def run_bench_cmd(bin_dir: Path, extra_args: list[str]) -> float:
    wait_idle()
    env = {**os.environ, "LD_LIBRARY_PATH": str(bin_dir)}
    cmd = [
        str(bin_dir / "llama-bench"), "-m", MODEL, "-dev", "Vulkan1",
        "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-o", "json",
    ] + extra_args
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    if p.returncode != 0:
        raise RuntimeError(f"llama-bench failed ({extra_args}):\n{(p.stdout + p.stderr)[-800:]}")
    rows = json.loads(p.stdout)
    return float(rows[0]["avg_ts"])


def run_bench_abba() -> dict[str, Any]:
    out: dict[str, Any] = {"tg128_abba": {}, "pp1024_abba": {}}
    print("  [bench] tg128 ABBA (opt18-rc3 vs opt19-rc1) d=0,8192,32768,61440 r=5...", flush=True)
    for d in (0, 8192, 32768, 61440):
        ea = ["-p", "0", "-n", "128", "-r", "5"] + (["-d", str(d)] if d > 0 else [])
        a1 = run_bench_cmd(BIN_18, ea)
        b1 = run_bench_cmd(BIN_19, ea)
        b2 = run_bench_cmd(BIN_19, ea)
        a2 = run_bench_cmd(BIN_18, ea)
        am, bm = (a1 + a2) / 2.0, (b1 + b2) / 2.0
        pct = (bm / am - 1.0) * 100.0
        out["tg128_abba"][str(d)] = {
            "opt18_runs": [round(a1, 2), round(a2, 2)],
            "opt19_runs": [round(b1, 2), round(b2, 2)],
            "opt18_mean": round(am, 2),
            "opt19_mean": round(bm, 2),
            "delta_pct": round(pct, 2),
        }
        print(f"    tg128 d={d:5d}: opt18={am:.2f} -> opt19={bm:.2f} ({pct:+.2f}%)", flush=True)

    print("  [bench] pp1024 ABBA (opt18-rc3 vs opt19-rc1) d=0,16384 r=5...", flush=True)
    for d in (0, 16384):
        ea = ["-b", "1024", "-ub", "1024", "-p", "1024", "-n", "0", "-r", "5"] + (["-d", str(d)] if d > 0 else [])
        a1 = run_bench_cmd(BIN_18, ea)
        b1 = run_bench_cmd(BIN_19, ea)
        b2 = run_bench_cmd(BIN_19, ea)
        a2 = run_bench_cmd(BIN_18, ea)
        am, bm = (a1 + a2) / 2.0, (b1 + b2) / 2.0
        pct = (bm / am - 1.0) * 100.0
        out["pp1024_abba"][str(d)] = {
            "opt18_runs": [round(a1, 2), round(a2, 2)],
            "opt19_runs": [round(b1, 2), round(b2, 2)],
            "opt18_mean": round(am, 2),
            "opt19_mean": round(bm, 2),
            "delta_pct": round(pct, 2),
        }
        print(f"    pp1024 d={d:5d}: opt18={am:.2f} -> opt19={bm:.2f} ({pct:+.2f}%)", flush=True)

    (OUT_DIR / "bench_abba.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def run_canon5() -> dict[str, Any]:
    wait_idle()
    args = [
        "-m", MODEL, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling", "--spec-type", "none",
    ]
    lp = Path("/tmp/p21_g3_canon5.log")
    srv = start_server("vk", args, lp, port=18080, wait_timeout=240)
    res: dict[str, Any] = {}
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for mode, temp, extra in [
            ("greedy", 0.0, {}),
            ("sampled", 0.7, {"top_p": 0.95, "top_k": 40}),
        ]:
            tgs, tok_tot, ms_tot = [], 0, 0.0
            for _, msgs in PROMPTS:
                r = srv.chat(msgs, max_tokens=512, temperature=temp, seed=42, extra=extra, timeout_s=240)
                tim = r.get("timings", {}) or {}
                tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
                tok_tot += int(tim.get("predicted_n", 0) or 0)
                ms_tot += float(tim.get("predicted_ms", 0.0) or 0.0)
            res[mode] = {
                "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
                "agg_tg_tps": round(tok_tot / (ms_tot / 1000.0), 2) if ms_tot > 0 else 0.0,
                "per_prompt_tps": [round(x, 2) for x in tgs],
            }
            print(f"  [canon5_d0 {mode}] mean={res[mode]['mean_tg_tps']:.2f} agg={res[mode]['agg_tg_tps']:.2f}", flush=True)
    finally:
        srv.stop()
        lp.unlink(missing_ok=True)
    res["peak_vram_mib"] = round(srv.peak_vram_mib, 1)
    res["peak_swap_delta_mib"] = round(srv.peak_swap_delta_mib, 1)
    (OUT_DIR / "canon5_d0.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def run_2x64k_suite() -> dict[str, Any]:
    wait_idle()
    args = [
        "-m", MODEL, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0", "--slot-prompt-similarity", "0.50",
        "--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32",
        "--backend-sampling", "--spec-type", "none",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]
    lp = Path("/tmp/p21_g3_2x64k.log")
    srv = start_server("vk", args, lp, port=18080, wait_timeout=300)
    max_vmswap = [0.0]
    stop_sw = threading.Event()

    def sw_mon() -> None:
        while not stop_sw.is_set():
            s = read_proc_vmswap_mib(srv.proc.pid)
            if s > max_vmswap[0]:
                max_vmswap[0] = s
            time.sleep(0.25)

    th = threading.Thread(target=sw_mon, daemon=True)
    th.start()
    summary: dict[str, Any] = {}
    try:
        steps = [
            ("step1b_16k", [sys.executable, STEP1B, "--port", "18080", "--label", "opt19_rc1", "--max-tokens", "16384", "--out-json", str(OUT_DIR / "step1b_16k.json")]),
            ("spb40",      [sys.executable, WRAPPER, "--suite", "spb", "--port", "18080", "--label", "opt19_rc1", "--reasoning-budget", "8192", "--max-tokens", "16384", "--concurrency", "2", "--out-json", str(OUT_DIR / "spb40.json")]),
            ("qwen4_q10",  [sys.executable, WRAPPER, "--suite", "q10", "--port", "18080", "--label", "opt19_rc1", "--out-json", str(OUT_DIR / "qwen4_q10.json")]),
            ("hermes",     [sys.executable, WRAPPER, "--suite", "hermes", "--port", "18080", "--label", "opt19_rc1", "--out-json", str(OUT_DIR / "hermes.json")]),
            ("itl",        [sys.executable, ITL_PY, "--existing-port", "18080", "--label", "opt19_rc1", "--out-json", str(OUT_DIR / "itl.json")]),
        ]
        for name, cmd in steps:
            print(f"  [2x64k] running {name}...", flush=True)
            subprocess.run(cmd, check=True)
            jp = OUT_DIR / f"{name}.json"
            d = json.loads(jp.read_text())
            d["server_telemetry"] = {
                "peak_vram_mib": round(srv.peak_vram_mib, 1),
                "peak_rss_gib": round(srv.peak_rss_gib, 2),
                "proc_vmswap_mib": round(max_vmswap[0], 1),
                "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
            }
            jp.write_text(json.dumps(d, indent=2) + "\n")
            summary[name] = d["server_telemetry"]
            print(f"    -> {name} done | vram={srv.peak_vram_mib:.1f} proc_sw={max_vmswap[0]:.1f}", flush=True)
    finally:
        stop_sw.set()
        th.join(timeout=2)
        srv.stop()
        lp.unlink(missing_ok=True)
    summary["final_peak_vram_mib"] = round(srv.peak_vram_mib, 1)
    summary["final_proc_vmswap_mib"] = round(max_vmswap[0], 1)
    (OUT_DIR / "suite_2x64k_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_qualify10() -> dict[str, Any]:
    wait_idle()
    q_args = [
        "-m", MODEL, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling", "--spec-type", "none",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]
    q_log = Path("/tmp/p21_g3_q10.log")
    q_res = q10_mod.run_suite("opt19_rc1_q10", "vk", q_args, q_log)
    q_log.unlink(missing_ok=True)
    (OUT_DIR / "qualify10.json").write_text(json.dumps(q_res, indent=2) + "\n")
    failed = [t.get("id", t.get("task", t.get("name"))) for t in q_res.get("tasks", []) if not t.get("passed")]
    print(f"  [qualify10 @ 1024] {q_res.get('passed')}/{q_res.get('total')} failed={failed}", flush=True)
    diag = None
    if failed:
        wait_idle()
        d_log = Path("/tmp/p21_g3_q10_4096.log")
        srv = start_server("vk", q_args, d_log, port=18080, wait_timeout=240)
        diag = {"max_tokens": 4096, "tasks": {}}
        try:
            tmap = {t["id"]: t for t in q10_mod.TASKS}
            for fname in failed:
                task = tmap[fname]
                r = srv.chat([{"role": "user", "content": task["prompt"]}], max_tokens=4096, temperature=0.0, seed=42, timeout_s=240)
                content = (r["choices"][0]["message"].get("content") or "")
                tim = r.get("timings", {}) or {}
                ok, err = False, None
                try:
                    ok = bool(task["check"](content))
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                diag["tasks"][fname] = {"passed": ok, "error": err, "pred_n": tim.get("predicted_n"), "tg_tps": round(float(tim.get("predicted_per_second", 0) or 0), 2)}
                print(f"    [q10@4096 {fname}] passed={ok} pred_n={tim.get('predicted_n')}", flush=True)
        finally:
            srv.stop()
            d_log.unlink(missing_ok=True)
        (OUT_DIR / "qualify10_4096_diag.json").write_text(json.dumps(diag, indent=2) + "\n")
    return {"q10": q_res, "diag_4096": diag}


def run_needle64k() -> dict[str, Any]:
    # Run phase20_needle64k logic with patched VRAM sysfs path (card0)
    import phase20_needle64k as n64
    n64.d0.BIN_DIR = BIN_19
    n64.d0.CARD1_VRAM_USED = VRAM_SYSFS
    n64.d0.REPO_ROOT = REPO_ROOT
    out_json = OUT_DIR / "needle64k.json"
    sys.argv = ["phase20_needle64k.py", "--bin-dir", str(BIN_19), "--out-json", str(out_json)]
    n64.main()
    return json.loads(out_json.read_text())


def run_final_spec_hermes() -> None:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/phase21_spec_hermes_bench.py"),
        "--bin-dir", str(BIN_19),
        "--label", "opt19_rc1_final",
        "--presets", "none", "mod_nm12_m6",
        "--out", str(OUT_DIR / "spec_hermes_final.json"),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "a", "b"], default="all",
                    help="a=ppl+bench+canon5+2x64k+q10, b=needle64k+spec_hermes_final")
    args = ap.parse_args()
    print(f"=== Phase 21 Gate 3 (part={args.part}, vram_sysfs={VRAM_SYSFS}) ===", flush=True)
    if args.part in ("all", "a"):
        print("=== [Gate 3.1] WikiText-2 PPL ===", flush=True)
        run_ppl()
        print("=== [Gate 3.2] llama-bench ABBA (opt18-rc3 vs opt19-rc1) ===", flush=True)
        run_bench_abba()
        print("=== [Gate 3.3] canon5 d0 ===", flush=True)
        run_canon5()
        print("=== [Gate 3.4] 2x64K Live Suite (step1b_16k, spb40, qwen4_q10, hermes, itl) ===", flush=True)
        run_2x64k_suite()
        print("=== [Gate 3.5] qualify10 @ 1024 / 4096 ===", flush=True)
        run_qualify10()
    if args.part in ("all", "b"):
        print("=== [Gate 3.6] 64K Needle-in-a-Haystack ===", flush=True)
        run_needle64k()
        print("=== [Gate 3.7] Final 1x96K Hermes & Speculation Suite (none, mod_nm12_m6) ===", flush=True)
        run_final_spec_hermes()
    print(f"PHASE 21 GATE 3 ({args.part}) DONE!", flush=True)


if __name__ == "__main__":
    main()
