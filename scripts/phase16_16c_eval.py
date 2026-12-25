#!/usr/bin/env python3
"""Track 16C: Full Accuracy, Quality & Speed Shootout for GSQ-RCO 2x64K d=0 candidates.

Runs serially with card1 idle (< 500 MiB) enforced between steps:
  1. WikiText-2 PPL (raw base + grafted candidate)
  2. llama-bench r=5 (d=0, d=8192) on candidate (+ d0_tg128 on raw base for GDN_WAB_FUSED delta)
  3. canon5 d=0 (greedy temp=0.0 + sampled temp=0.7, top_p=0.95, top_k=40)
  4. 2x64K d=0 live server: Step 1B 16K, spb40 (rb8192, c=2), qwen4_q10, hermes, itl
  5. Qualify10 @ 1024 (+ @ 4096 diagnostic for any failed task)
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
from typing import Dict, List, Optional

REPO_ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
sys.path.insert(0, str(REPO_ROOT / "harness"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from phase0_common import read_swap_used_mib, read_vram_used_mib, start_server
from phase0_gate3_mtp import PROMPTS
import phase0_qualify10 as q10_mod

BIN_DIR = REPO_ROOT / "build-vk/bin"
PPL_BIN = str(BIN_DIR / "llama-perplexity")
BENCH_BIN = str(BIN_DIR / "llama-bench")
EVAL_TXT = "/home/<user>/experiments/realtime1-mini-viability/calib/eval_wikitext_test.txt"
ITL_PY = "/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_concurrent_itl.py"
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
STEP1B = str(REPO_ROOT / "scripts/phase4_step1b_existing.py")

DEFAULT_LOAD_FLAGS = ["--load-mode", "none", "--check-tensors", "--cache-ram", "0"]


def wait_idle(max_mib: float = 500.0, polls: int = 60, sleep_s: float = 0.5) -> None:
    v = 0.0
    for _ in range(polls):
        v = read_vram_used_mib()
        if v < max_mib:
            return
        time.sleep(sleep_s)
    raise AssertionError(f"GPU busy: {v:.1f} MiB used on card1")


def stamp_telem(jpath: Path, srv) -> None:
    d = json.loads(jpath.read_text())
    d["server_telemetry"] = {
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_rss_gib": round(srv.peak_rss_gib, 2),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
    }
    jpath.write_text(json.dumps(d, indent=2) + "\n")


def run_ppl(tag: str, mpath: str, ppl_extra_flags: List[str]) -> Dict:
    wait_idle()
    sw0 = read_swap_used_mib()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(BIN_DIR)
    cmd = [
        PPL_BIN, "-m", mpath, "-ngl", "99", "-dev", "Vulkan1",
        "-fa", "on", "-c", "512", "--chunks", "25", "-f", EVAL_TXT,
    ] + ppl_extra_flags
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

    t0 = time.time()
    th = threading.Thread(target=mon, daemon=True)
    th.start()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    finally:
        stop.set()
        th.join(timeout=2)
    wall_s = round(time.time() - t0, 2)
    txt = p.stdout + "\n" + p.stderr
    if p.returncode != 0:
        raise RuntimeError(f"PPL failed ({tag}) rc={p.returncode}:\n{txt[-1200:]}")
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    if not m:
        raise RuntimeError(f"PPL parse failed ({tag}):\n{txt[-600:]}")
    rec = {
        "model": mpath,
        "ppl": float(m.group(1)),
        "se": float(m.group(2)),
        "peak_vram_mib": round(peak_v[0], 1),
        "peak_swap_delta_mib": round(peak_sw[0], 1),
        "wall_s": wall_s,
        "flags": ppl_extra_flags,
    }
    print(f"  [PPL {tag}] {rec['ppl']:.4f} +/- {rec['se']:.4f} | vram={rec['peak_vram_mib']} MiB swap_d={rec['peak_swap_delta_mib']} wall={wall_s}s", flush=True)
    return rec


def run_bench_one(mpath: str, d: int, p_tok: int, n_tok: int, bsz: int) -> Dict:
    wait_idle()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(BIN_DIR)
    cmd = [BENCH_BIN, "-m", mpath, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-r", "5", "-o", "json"]
    if p_tok > 0:
        cmd += ["-b", str(bsz), "-ub", str(bsz), "-p", str(p_tok), "-n", "0"]
    else:
        cmd += ["-p", "0", "-n", str(n_tok)]
    if d > 0:
        cmd += ["-d", str(d)]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(f"llama-bench failed rc={p.returncode}:\n{p.stderr[-800:]}")
    rows = json.loads(p.stdout)
    return {
        "avg_ts": round(float(rows[0]["avg_ts"]), 2),
        "stddev_ts": round(float(rows[0].get("stddev_ts", 0.0)), 2),
    }


def run_bench_suite(mpath: str, raw_path: Optional[str], bsz: int) -> Dict:
    out: Dict = {"cand_batch": bsz, "cand": {}, "cand_b1024_pp": {}, "raw": {}}
    for d in (0, 8192):
        for p_tok, n_tok, key in [
            (512, 0, f"d{d}_pp512"),
            (1024, 0, f"d{d}_pp1024"),
            (2048, 0, f"d{d}_pp2048"),
            (0, 128, f"d{d}_tg128"),
        ]:
            r = run_bench_one(mpath, d, p_tok, n_tok, bsz)
            out["cand"][key] = r["avg_ts"]
            print(f"  [bench cand b{bsz} {key}] {r['avg_ts']:.2f} +/- {r['stddev_ts']:.2f} t/s", flush=True)
    if bsz != 1024:
        for d in (0, 8192):
            for p_tok, key in [(512, f"d{d}_pp512"), (1024, f"d{d}_pp1024"), (2048, f"d{d}_pp2048")]:
                r = run_bench_one(mpath, d, p_tok, 0, 1024)
                out["cand_b1024_pp"][key] = r["avg_ts"]
                print(f"  [bench cand b1024 {key}] {r['avg_ts']:.2f} +/- {r['stddev_ts']:.2f} t/s", flush=True)
    if raw_path:
        r = run_bench_one(raw_path, 0, 0, 128, bsz)
        out["raw"]["d0_tg128"] = r["avg_ts"]
        delta = round(out["cand"]["d0_tg128"] - r["avg_ts"], 2)
        pct = round((out["cand"]["d0_tg128"] / r["avg_ts"] - 1.0) * 100.0, 2) if r["avg_ts"] > 0 else 0.0
        out["wab_q8_tg_delta_tps"] = delta
        out["wab_q8_tg_delta_pct"] = pct
        print(f"  [bench raw d0_tg128] {r['avg_ts']:.2f} t/s (WabQ8 delta: {delta:+.2f} t/s, {pct:+.2f}%)", flush=True)
    return out


def run_canon5_d0(mpath: str, bsz: int, load_flags: List[str], out_dir: Path) -> Dict:
    res: Dict = {}
    for mode, temp, extra in [
        ("greedy", 0.0, None),
        ("sampled", 0.7, {"top_p": 0.95, "top_k": 40}),
    ]:
        wait_idle()
        args = [
            "-m", mpath, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
            "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
            "--jinja", "-fa", "on", "-b", str(bsz), "-ub", str(bsz),
            "--backend-sampling",
        ] + load_flags
        lp = out_dir / f"canon5_d0_{mode}.log"
        srv = start_server("vk", args, lp, port=18080, wait_timeout=240)
        tgs = []
        tok_total = 0
        ms_total = 0.0
        try:
            srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
            for pname, msgs in PROMPTS:
                r = srv.chat(msgs, max_tokens=512, temperature=temp, seed=42, extra=extra, timeout_s=240)
                tim = r.get("timings", {}) or {}
                tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
                tok_total += int(tim.get("predicted_n", 0) or 0)
                ms_total += float(tim.get("predicted_ms", 0.0) or 0.0)
        finally:
            srv.stop()
            lp.unlink(missing_ok=True)
        res[mode] = {
            "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
            "agg_tg_tps": round(tok_total / (ms_total / 1000.0), 2) if ms_total > 0 else 0.0,
            "per_prompt_tps": [round(x, 2) for x in tgs],
            "peak_vram_mib": round(srv.peak_vram_mib, 1),
            "peak_rss_gib": round(srv.peak_rss_gib, 2),
            "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
        }
        print(f"  [canon5_d0 {mode}] {res[mode]}", flush=True)
    return res


def run_2x64k_suite(mpath: str, bsz: int, label: str, load_flags: List[str], out_dir: Path) -> Dict:
    wait_idle()
    args = [
        "-m", mpath, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--jinja", "-fa", "on", "-b", str(bsz), "-ub", str(bsz),
        "--no-context-shift", "--cache-reuse", "0", "--slot-prompt-similarity", "0.50",
        "--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32",
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ] + load_flags
    lp = out_dir / f"{label}_2x64k.log"
    srv = start_server("vk", args, lp, port=18080, wait_timeout=300)
    summary: Dict = {}
    try:
        steps = [
            ("step1b_16k", [sys.executable, STEP1B, "--port", "18080", "--label", label, "--max-tokens", "16384", "--out-json", str(out_dir / "step1b_16k.json")]),
            ("spb40", [sys.executable, WRAPPER, "--suite", "spb", "--port", "18080", "--label", label, "--reasoning-budget", "8192", "--max-tokens", "16384", "--concurrency", "2", "--out-json", str(out_dir / "spb40.json")]),
            ("qwen4_q10", [sys.executable, WRAPPER, "--suite", "q10", "--port", "18080", "--label", label, "--out-json", str(out_dir / "qwen4_q10.json")]),
            ("hermes", [sys.executable, WRAPPER, "--suite", "hermes", "--port", "18080", "--label", label, "--out-json", str(out_dir / "hermes.json")]),
            ("itl", [sys.executable, ITL_PY, "--existing-port", "18080", "--label", label, "--out-json", str(out_dir / "itl.json")]),
        ]
        for name, cmd in steps:
            print(f"  [2x64k] running {name}...", flush=True)
            subprocess.run(cmd, check=True)
            jpath = out_dir / f"{name}.json"
            stamp_telem(jpath, srv)
            d = json.loads(jpath.read_text())
            summary[name] = {
                "server_telemetry": d["server_telemetry"],
                "passed": d.get("total_passed", d.get("passed")),
                "total": d.get("total_n", d.get("total")),
            }
            print(f"    -> {name} telem={d['server_telemetry']}", flush=True)
    finally:
        srv.stop()
        lp.unlink(missing_ok=True)
    summary["final_peak_vram_mib"] = round(srv.peak_vram_mib, 1)
    summary["final_peak_rss_gib"] = round(srv.peak_rss_gib, 2)
    summary["final_peak_swap_delta_mib"] = round(srv.peak_swap_delta_mib, 1)
    return summary


def run_qualify10(mpath: str, bsz: int, label: str, load_flags: List[str], out_dir: Path) -> Dict:
    wait_idle()
    q_args = [
        "-m", mpath, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--jinja", "-fa", "on", "-b", str(bsz), "-ub", str(bsz),
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ] + load_flags
    q_log = out_dir / f"{label}_qualify10.log"
    q_res = q10_mod.run_suite(f"{label}_q10", "vk", q_args, q_log)
    q_log.unlink(missing_ok=True)
    (out_dir / "qualify10.json").write_text(json.dumps(q_res, indent=2) + "\n")
    failed_names = [t.get("id", t.get("task", t.get("name"))) for t in q_res.get("tasks", []) if not t.get("passed")]
    print(f"  [qualify10 @ 1024] {q_res.get('passed')}/{q_res.get('total')} failed={failed_names}", flush=True)

    diag = None
    if failed_names:
        wait_idle()
        d_log = out_dir / f"{label}_q10_4096.log"
        srv = start_server("vk", q_args, d_log, port=18080, wait_timeout=240)
        diag = {"label": label, "max_tokens": 4096, "tasks": {}}
        try:
            tmap = {t["id"]: t for t in q10_mod.TASKS}
            for fname in failed_names:
                task = tmap[fname]
                r = srv.chat([{"role": "user", "content": task["prompt"]}], max_tokens=4096, temperature=0.0, seed=42, timeout_s=240)
                content = r["choices"][0]["message"].get("content") or ""
                fr = r["choices"][0].get("finish_reason")
                tim = r.get("timings", {}) or {}
                ok, err = False, None
                try:
                    ok = bool(task["check"](content))
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                diag["tasks"][fname] = {
                    "passed": bool(ok),
                    "error": err,
                    "pred_n": tim.get("predicted_n"),
                    "finish_reason": fr,
                    "tg_tps": round(float(tim.get("predicted_per_second", 0.0) or 0.0), 2),
                }
                print(f"    [q10@4096 {fname}] passed={ok} pred_n={tim.get('predicted_n')} err={err}", flush=True)
        finally:
            srv.stop()
            d_log.unlink(missing_ok=True)
        (out_dir / "qualify10_4096_diag.json").write_text(json.dumps(diag, indent=2) + "\n")
    return {"q10": q_res, "diag_4096": diag}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--raw-path", default=None)
    ap.add_argument("--batch", type=int, required=True, choices=[512, 1024])
    ap.add_argument("--label", default="p16_iq2s_wabq8")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs/phase16/track16c"))
    ap.add_argument("--load-flags", default=None, help="Override space-separated load flags")
    ap.add_argument("--ppl-flags", default="--check-tensors", help="Extra flags for llama-perplexity")
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--skip-canon5", action="store_true")
    ap.add_argument("--skip-2x64k", action="store_true")
    ap.add_argument("--skip-q10", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    load_flags = args.load_flags.split() if args.load_flags is not None else list(DEFAULT_LOAD_FLAGS)
    ppl_flags = args.ppl_flags.split() if args.ppl_flags.strip() else []

    print(f"=== Track 16C Eval | label={args.label} batch={args.batch} load_flags={load_flags} ===", flush=True)
    print(f"  model={args.model_path}", flush=True)
    print(f"  raw  ={args.raw_path}", flush=True)

    if not args.skip_ppl:
        print("\n=== [1/5] WikiText-2 PPL (-c 512 --chunks 25) ===", flush=True)
        ppl_out: Dict = {}
        if args.raw_path:
            ppl_out["raw"] = run_ppl("raw", args.raw_path, ppl_flags)
        ppl_out["cand"] = run_ppl(args.label, args.model_path, ppl_flags)
        if "raw" in ppl_out:
            ppl_out["wab_q8_delta"] = round(ppl_out["cand"]["ppl"] - ppl_out["raw"]["ppl"], 4)
        ppl_out["vs_bf16noiq1s_7_3552"] = round(ppl_out["cand"]["ppl"] - 7.3552, 4)
        (out_dir / "ppl.json").write_text(json.dumps(ppl_out, indent=2) + "\n")

    if not args.skip_bench:
        print("\n=== [2/5] llama-bench r=5 (d=0, d=8192) ===", flush=True)
        b_out = run_bench_suite(args.model_path, args.raw_path, args.batch)
        (out_dir / "llama_bench.json").write_text(json.dumps(b_out, indent=2) + "\n")

    if not args.skip_canon5:
        print("\n=== [3/5] canon5 d=0 (greedy + sampled) ===", flush=True)
        c5_out = run_canon5_d0(args.model_path, args.batch, load_flags, out_dir)
        (out_dir / "canon5_d0.json").write_text(json.dumps(c5_out, indent=2) + "\n")

    if not args.skip_2x64k:
        print("\n=== [4/5] 2x64K d=0 Suite (step1b_16k, spb40, qwen4_q10, hermes, itl) ===", flush=True)
        s_out = run_2x64k_suite(args.model_path, args.batch, args.label, load_flags, out_dir)
        (out_dir / "suite_2x64k_summary.json").write_text(json.dumps(s_out, indent=2) + "\n")

    if not args.skip_q10:
        print("\n=== [5/5] Qualify10 @ 1024 (+ @ 4096 diag) ===", flush=True)
        run_qualify10(args.model_path, args.batch, args.label, load_flags, out_dir)

    print("\nTRACK 16C EVAL COMPLETE", flush=True)


if __name__ == "__main__":
    main()
