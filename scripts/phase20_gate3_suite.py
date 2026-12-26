#!/usr/bin/env python3
"""Track 20E Gate 3: full certified eval, long-ctx ABBA, c=2 ABBA, needle64k & spec suite for opt18-rc1."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

sys.dont_write_bytecode = True
REPO_ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
sys.path.insert(0, str(REPO_ROOT / "harness"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from phase0_common import read_swap_used_mib, read_vram_used_mib, start_server  # noqa: E402
from phase0_gate3_mtp import PROMPTS  # noqa: E402
import phase0_qualify10 as q10_mod  # noqa: E402
import phase20_step0_diag as d0  # noqa: E402
import phase20_20c_spec_bench as sb  # noqa: E402

BIN_18 = REPO_ROOT / "build-vk/bin"
BIN_17 = REPO_ROOT / "builds/mistral5-nano-opt17-rc1/bin"
MODEL = "/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"
EVAL_TXT = "/home/<user>/experiments/realtime1-mini-viability/calib/eval_wikitext_test.txt"
ITL_PY = "/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_concurrent_itl.py"
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
STEP1B = str(REPO_ROOT / "scripts/phase4_step1b_existing.py")
OUT_DIR = REPO_ROOT / "runs/phase20/gate3"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wait_idle() -> None:
    v = 0.0
    for _ in range(60):
        v = read_vram_used_mib()
        if v < 500.0:
            return
        time.sleep(0.5)
    raise AssertionError("GPU busy: %.1f MiB" % v)


def read_proc_vmswap_mib(pid: int) -> float:
    try:
        for line in Path("/proc/%d/status" % pid).read_text().splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def run_ppl() -> Dict:
    wait_idle()
    env = {**os.environ, "LD_LIBRARY_PATH": str(BIN_18)}
    cmd = [
        str(BIN_18 / "llama-perplexity"), "-m", MODEL, "-ngl", "99", "-dev", "Vulkan1",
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

    t0 = time.time()
    th = threading.Thread(target=mon, daemon=True)
    th.start()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    finally:
        stop.set()
        th.join(timeout=2)
    txt = p.stdout + "\n" + p.stderr
    if p.returncode != 0:
        raise RuntimeError("PPL failed rc=%d:\n%s" % (p.returncode, txt[-1200:]))
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    if not m:
        raise RuntimeError("PPL parse failed:\n%s" % txt[-600:])
    rec = {
        "ppl": float(m.group(1)),
        "se": float(m.group(2)),
        "delta_vs_opt17": round(float(m.group(1)) - 6.5940, 4),
        "peak_vram_mib": round(peak_v[0], 1),
        "peak_swap_delta_mib": round(peak_sw[0], 1),
        "wall_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "ppl.json").write_text(json.dumps(rec, indent=2) + "\n")
    print("  [PPL] %.4f +/- %.4f (delta=%+.4f) vram=%.1f swap_d=%.1f wall=%.1fs" % (
        rec["ppl"], rec["se"], rec["delta_vs_opt17"], rec["peak_vram_mib"], rec["peak_swap_delta_mib"], rec["wall_s"]), flush=True)
    return rec


def run_bench_cmd(bin_dir: Path, extra_args: List[str]) -> float:
    wait_idle()
    env = {**os.environ, "LD_LIBRARY_PATH": str(bin_dir)}
    cmd = [
        str(bin_dir / "llama-bench"), "-m", MODEL, "-dev", "Vulkan1",
        "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-o", "json",
    ] + extra_args
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    if p.returncode != 0:
        raise RuntimeError("llama-bench failed (%s):\n%s" % (extra_args, (p.stdout + p.stderr)[-800:]))
    rows = json.loads(p.stdout)
    return float(rows[0]["avg_ts"])


def run_bench_abba() -> Dict:
    out: Dict = {"tg128_abba": {}, "pp1024_abba": {}, "pp_grid_opt18": {}, "prefill_sweep_opt18": {}}
    print("  [bench] tg128 ABBA (opt17 vs opt18) d=0..61440...", flush=True)
    for d in (0, 8192, 16384, 32768, 49152, 61440):
        ea = ["-p", "0", "-n", "128", "-r", "5"] + (["-d", str(d)] if d > 0 else [])
        a1 = run_bench_cmd(BIN_17, ea)
        b1 = run_bench_cmd(BIN_18, ea)
        b2 = run_bench_cmd(BIN_18, ea)
        a2 = run_bench_cmd(BIN_17, ea)
        am = (a1 + a2) / 2.0
        bm = (b1 + b2) / 2.0
        pct = (bm / am - 1.0) * 100.0
        out["tg128_abba"][str(d)] = {
            "opt17_runs": [round(a1, 2), round(a2, 2)], "opt18_runs": [round(b1, 2), round(b2, 2)],
            "opt17_mean": round(am, 2), "opt18_mean": round(bm, 2), "delta_pct": round(pct, 2),
        }
        print("    tg128 d=%5d: opt17=%.2f -> opt18=%.2f (%+.2f%%)" % (d, am, bm, pct), flush=True)

    print("  [bench] pp1024 ABBA (opt17 vs opt18) d=0, 16384...", flush=True)
    for d in (0, 16384):
        ea = ["-b", "1024", "-ub", "1024", "-p", "1024", "-n", "0", "-r", "5"] + (["-d", str(d)] if d > 0 else [])
        a1 = run_bench_cmd(BIN_17, ea)
        b1 = run_bench_cmd(BIN_18, ea)
        b2 = run_bench_cmd(BIN_18, ea)
        a2 = run_bench_cmd(BIN_17, ea)
        am = (a1 + a2) / 2.0
        bm = (b1 + b2) / 2.0
        pct = (bm / am - 1.0) * 100.0
        out["pp1024_abba"][str(d)] = {
            "opt17_mean": round(am, 2), "opt18_mean": round(bm, 2), "delta_pct": round(pct, 2),
        }
        print("    pp1024 d=%5d: opt17=%.2f -> opt18=%.2f (%+.2f%%)" % (d, am, bm, pct), flush=True)

    print("  [bench] pp grid (opt18)...", flush=True)
    for d in (0, 8192, 16384):
        for p_tok in (512, 1024, 2048):
            ea = ["-b", "1024", "-ub", "1024", "-p", str(p_tok), "-n", "0", "-r", "5"] + (["-d", str(d)] if d > 0 else [])
            val = round(run_bench_cmd(BIN_18, ea), 2)
            out["pp_grid_opt18"]["d%d_pp%d" % (d, p_tok)] = val
            print("    d%d_pp%d = %.2f" % (d, p_tok, val), flush=True)

    print("  [bench] prefill_sweep b=ub=64..1024 (opt18)...", flush=True)
    for bsz in (64, 128, 256, 512, 1024):
        val = round(run_bench_cmd(BIN_18, ["-b", str(bsz), "-ub", str(bsz), "-p", "1024", "-n", "0", "-r", "3"]), 2)
        out["prefill_sweep_opt18"][str(bsz)] = val
        print("    b=%4d pp1024 = %.2f" % (bsz, val), flush=True)

    (OUT_DIR / "bench_abba.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def run_canon5() -> Dict:
    wait_idle()
    d0.BIN_DIR = BIN_18
    args = [
        "-m", MODEL, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling", "--spec-type", "none",
    ]
    lp = Path("/tmp/p20_g3_canon5.log")
    srv = start_server("vk", args, lp, port=18080, wait_timeout=240)
    res: Dict = {}
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for mode, temp, extra in [
            ("greedy", 0.0, {}),
            ("sampled", 0.7, {"top_p": 0.95, "top_k": 40}),
        ]:
            tgs, tok_tot, ms_tot = [], 0, 0.0
            for pname, msgs in PROMPTS:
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
            print("  [canon5_d0 %s] mean=%.2f agg=%.2f" % (mode, res[mode]["mean_tg_tps"], res[mode]["agg_tg_tps"]), flush=True)
    finally:
        srv.stop()
        lp.unlink(missing_ok=True)
    res["peak_vram_mib"] = round(srv.peak_vram_mib, 1)
    res["peak_swap_delta_mib"] = round(srv.peak_swap_delta_mib, 1)
    (OUT_DIR / "canon5_d0.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def run_2x64k_suite() -> Dict:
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
    lp = Path("/tmp/p20_g3_2x64k.log")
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
    summary: Dict = {}
    try:
        steps = [
            ("step1b_16k", [sys.executable, STEP1B, "--port", "18080", "--label", "opt18_rc1", "--max-tokens", "16384", "--out-json", str(OUT_DIR / "step1b_16k.json")]),
            ("spb40",      [sys.executable, WRAPPER, "--suite", "spb", "--port", "18080", "--label", "opt18_rc1", "--reasoning-budget", "8192", "--max-tokens", "16384", "--concurrency", "2", "--out-json", str(OUT_DIR / "spb40.json")]),
            ("qwen4_q10",  [sys.executable, WRAPPER, "--suite", "q10", "--port", "18080", "--label", "opt18_rc1", "--out-json", str(OUT_DIR / "qwen4_q10.json")]),
            ("hermes",     [sys.executable, WRAPPER, "--suite", "hermes", "--port", "18080", "--label", "opt18_rc1", "--out-json", str(OUT_DIR / "hermes.json")]),
            ("itl",        [sys.executable, ITL_PY, "--existing-port", "18080", "--label", "opt18_rc1", "--out-json", str(OUT_DIR / "itl.json")]),
        ]
        for name, cmd in steps:
            print("  [2x64k] running %s..." % name, flush=True)
            subprocess.run(cmd, check=True)
            jp = OUT_DIR / ("%s.json" % name)
            d = json.loads(jp.read_text())
            d["server_telemetry"] = {
                "peak_vram_mib": round(srv.peak_vram_mib, 1),
                "peak_rss_gib": round(srv.peak_rss_gib, 2),
                "proc_vmswap_mib": round(max_vmswap[0], 1),
                "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
            }
            jp.write_text(json.dumps(d, indent=2) + "\n")
            summary[name] = d["server_telemetry"]
            print("    -> %s done | vram=%.1f proc_sw=%.1f" % (name, srv.peak_vram_mib, max_vmswap[0]), flush=True)
    finally:
        stop_sw.set()
        th.join(timeout=2)
        srv.stop()
        lp.unlink(missing_ok=True)
    summary["final_peak_vram_mib"] = round(srv.peak_vram_mib, 1)
    summary["final_proc_vmswap_mib"] = round(max_vmswap[0], 1)
    return summary


def run_qualify10() -> Dict:
    wait_idle()
    q_args = [
        "-m", MODEL, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling", "--spec-type", "none",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]
    q_log = Path("/tmp/p20_g3_q10.log")
    q_res = q10_mod.run_suite("opt18_rc1_q10", "vk", q_args, q_log)
    q_log.unlink(missing_ok=True)
    (OUT_DIR / "qualify10.json").write_text(json.dumps(q_res, indent=2) + "\n")
    failed = [t.get("id", t.get("task", t.get("name"))) for t in q_res.get("tasks", []) if not t.get("passed")]
    print("  [qualify10 @ 1024] %s/%s failed=%s" % (q_res.get("passed"), q_res.get("total"), failed), flush=True)
    diag = None
    if failed:
        wait_idle()
        d_log = Path("/tmp/p20_g3_q10_4096.log")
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
                    err = "%s: %s" % (type(e).__name__, e)
                diag["tasks"][fname] = {"passed": ok, "error": err, "pred_n": tim.get("predicted_n"), "tg_tps": round(float(tim.get("predicted_per_second", 0) or 0), 2)}
                print("    [q10@4096 %s] passed=%s pred_n=%s" % (fname, ok, tim.get("predicted_n")), flush=True)
        finally:
            srv.stop()
            d_log.unlink(missing_ok=True)
        (OUT_DIR / "qualify10_4096_diag.json").write_text(json.dumps(diag, indent=2) + "\n")
    return {"q10": q_res, "diag_4096": diag}


def run_c2_longctx_abba(depth_tokens: int = 32768, gen_tokens: int = 192) -> Dict:
    # Build identical ~32K prefix for pure cached n=2 concurrent decode ABBA
    unit = "Telemetry node checks channel refresh timing, queue depth, DRAM bank intervals, and cache coherence metrics during steady scanning.\n"
    prompt_text = "Context archive:\n" + (unit * (depth_tokens // 22)) + "\nSummarize the key operational themes in clear structured technical bullets."
    msgs = [{"role": "user", "content": prompt_text}]
    extra = {"chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
    legs = [("A1_opt17", "A", BIN_17), ("B1_opt18", "B", BIN_18), ("B2_opt18", "B", BIN_18), ("A2_opt17", "A", BIN_17)]
    results = []
    for label, side, bd in legs:
        wait_idle()
        d0.BIN_DIR = bd
        lp = OUT_DIR / ("c2_d32k_%s.log" % label)
        srv = d0.TrackedServer(["--spec-type", "none"], lp, abort_vram_mib=32300.0)
        try:
            # Prefill both slots cleanly with same prefix into slot 0 and slot 1
            srv.chat(msgs, 8, 0.0, 42, {**extra, "id_slot": 0}, 360)
            srv.chat(msgs, 8, 0.0, 42, {**extra, "id_slot": 1}, 360)
            # Now launch pure cached c=2 decode
            t0 = time.monotonic()
            with ThreadPoolExecutor(max_workers=2) as ex:
                f0 = ex.submit(srv.chat, msgs, gen_tokens, 0.0, 42, {**extra, "id_slot": 0}, 240)
                f1 = ex.submit(srv.chat, msgs, gen_tokens, 0.0, 43, {**extra, "id_slot": 1}, 240)
                r0, r1 = f0.result(), f1.result()
            wall = time.monotonic() - t0
            tim0 = r0.get("timings") or {}
            tim1 = r1.get("timings") or {}
            n0 = int(tim0.get("predicted_n", 0) or 0)
            n1 = int(tim1.get("predicted_n", 0) or 0)
            tg0 = float(tim0.get("predicted_per_second", 0.0) or 0.0)
            tg1 = float(tim1.get("predicted_per_second", 0.0) or 0.0)
            agg = (n0 + n1) / wall if wall > 0 else 0.0
            rec = {
                "label": label, "side": side, "cache_n0": tim0.get("cache_n"), "cache_n1": tim1.get("cache_n"),
                "n0": n0, "n1": n1, "tg0": round(tg0, 2), "tg1": round(tg1, 2),
                "mean_stream_tps": round((tg0 + tg1) / 2.0, 2),
                "agg_tps": round(agg, 2), "wall_s": round(wall, 3),
            }
        finally:
            srv.stop()
            lp.unlink(missing_ok=True)
        rec["telemetry"] = srv.telemetry()
        results.append(rec)
        print("    [c2_d32k %s] agg=%.2f stream=%.2f (%.2f/%.2f) cache=%s/%s vram=%.1f swap=%.1f" % (
            label, rec["agg_tps"], rec["mean_stream_tps"], tg0, tg1, rec["cache_n0"], rec["cache_n1"],
            rec["telemetry"]["peak_vram_mib"], rec["telemetry"]["proc_vmswap_mib"]), flush=True)
        time.sleep(1.5)
    am = sum(r["agg_tps"] for r in results if r["side"] == "A") / 2.0
    bm = sum(r["agg_tps"] for r in results if r["side"] == "B") / 2.0
    as_m = sum(r["mean_stream_tps"] for r in results if r["side"] == "A") / 2.0
    bs_m = sum(r["mean_stream_tps"] for r in results if r["side"] == "B") / 2.0
    out = {
        "depth_target": depth_tokens,
        "opt17_agg_mean": round(am, 2), "opt18_agg_mean": round(bm, 2),
        "agg_delta_pct": round((bm / am - 1.0) * 100.0, 2) if am > 0 else 0.0,
        "opt17_stream_mean": round(as_m, 2), "opt18_stream_mean": round(bs_m, 2),
        "stream_delta_pct": round((bs_m / as_m - 1.0) * 100.0, 2) if as_m > 0 else 0.0,
        "legs": results,
    }
    (OUT_DIR / "c2_abba_d32768.json").write_text(json.dumps(out, indent=2) + "\n")
    print("  [c2_d32k ABBA] agg: %.2f -> %.2f (%+.2f%%) | stream: %.2f -> %.2f (%+.2f%%)" % (
        am, bm, out["agg_delta_pct"], as_m, bs_m, out["stream_delta_pct"]), flush=True)
    return out


def run_spec_code_edit() -> Dict:
    d0.BIN_DIR = BIN_18
    legs = [
        ("baseline",     ["--spec-type", "none"]),
        ("mod_nm16_m12", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "12", "--spec-ngram-mod-n-match", "16"]),
        ("mod_nm12_m3",  ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "2", "--spec-ngram-mod-n-max", "3", "--spec-ngram-mod-n-match", "12"]),
    ]
    out: Dict = {"legs": {}}
    base_shas = None
    for name, sargs in legs:
        rec = sb.run_leg("g3_" + name, sargs, {}, OUT_DIR, base_shas)
        if name == "baseline" and rec.get("ok"):
            base_shas = rec.get("shas")
        rec.pop("shas", None)
        out["legs"][name] = rec
    (OUT_DIR / "spec_code_edit.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "a", "b"], default="all",
                    help="a=ppl+bench+canon5+2x64k+q10, b=c2_d0+c2_d32k+needle64k+spec")
    args = ap.parse_args()
    if args.part in ("all", "a"):
        print("=== [Gate 3.1] WikiText-2 PPL ===", flush=True)
        run_ppl()
        print("=== [Gate 3.2] llama-bench ABBA + Prefill Sweep ===", flush=True)
        run_bench_abba()
        print("=== [Gate 3.3] canon5 d0 ===", flush=True)
        run_canon5()
        print("=== [Gate 3.4] 2x64K Live Suite (step1b_16k, spb40, qwen4_q10, hermes, itl) ===", flush=True)
        run_2x64k_suite()
        print("=== [Gate 3.5] qualify10 @ 1024 / 4096 ===", flush=True)
        run_qualify10()
    if args.part in ("all", "b"):
        print("=== [Gate 3.6a] c=2 Warm ABBA d=0 ===", flush=True)
        subprocess.run([
            sys.executable, str(REPO_ROOT / "scripts/phase19_c2_abba.py"),
            "--name-a", "opt17", "--bin-a", str(BIN_17),
            "--name-b", "opt18", "--bin-b", str(BIN_18),
            "--order", "abba", "--out-json", str(OUT_DIR / "c2_abba_d0.json"),
        ], check=True)
        print("=== [Gate 3.6b] c=2 Warm ABBA d=32768 ===", flush=True)
        run_c2_longctx_abba(32768, 192)
        print("=== [Gate 3.7] 64K Needle-in-a-Haystack ===", flush=True)
        subprocess.run([
            sys.executable, str(REPO_ROOT / "scripts/phase20_needle64k.py"),
            "--bin-dir", str(BIN_18), "--out-json", str(OUT_DIR / "needle64k.json"),
        ], check=True)
        print("=== [Gate 3.8] Code-Edit Draftless Spec Benchmark (build 13713) ===", flush=True)
        run_spec_code_edit()
    print("GATE 3 (%s) DONE!" % args.part, flush=True)


if __name__ == "__main__":
    main()
