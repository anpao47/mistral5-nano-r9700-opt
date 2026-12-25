#!/usr/bin/env python3
"""Track 17A: Warm ABBA (OFF -> ON -> ON -> OFF) verification for llama-bench d0_tg128 & canon5 d0 + TBO."""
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
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from phase0_common import read_vram_used_mib, start_server, wait_idle_vram  # noqa: E402
from phase0_gate3_mtp import PROMPTS  # noqa: E402

BIN_DIR = REPO_ROOT / "build-vk/bin"
MODEL = "/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mK]")


def read_proc_vmswap_mib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def run_tbo(env_extra: Dict[str, str], op: str = "MUL_MAT") -> Dict:
    wait_idle_vram(500.0, 60)
    env = {**os.environ, "LD_LIBRARY_PATH": str(BIN_DIR), **env_extra}
    p = subprocess.run([str(BIN_DIR / "test-backend-ops"), "test", "-b", "Vulkan1", "-o", op],
                       env=env, capture_output=True, text=True, timeout=600)
    txt = ANSI_RE.sub("", p.stdout + "\n" + p.stderr)
    summ = [ln.strip() for ln in txt.splitlines() if "tests passed" in ln]
    fails = [ln.strip() for ln in txt.splitlines() if ("FAIL" in ln or "ERROR" in ln) and "tests passed" not in ln]
    return {"rc": p.returncode, "passed": (p.returncode == 0 and not fails and bool(summ)), "summary": summ, "fails": fails[:10]}


def run_bench_tg128(env_extra: Dict[str, str], reps: int = 5) -> float:
    wait_idle_vram(500.0, 60)
    env = {**os.environ, "LD_LIBRARY_PATH": str(BIN_DIR), **env_extra}
    p = subprocess.run(
        [str(BIN_DIR / "llama-bench"), "-m", MODEL, "-ngl", "99", "-dev", "Vulkan1",
         "-fa", "1", "-p", "0", "-n", "128", "-r", str(reps), "-o", "json"],
        env=env, capture_output=True, text=True, timeout=300,
    )
    if p.returncode != 0:
        raise RuntimeError(f"llama-bench failed rc={p.returncode}:\n{p.stderr[-800:]}")
    rows = json.loads(p.stdout)
    return round(float(rows[0]["avg_ts"]), 2)


def run_canon5(lbl: str, env_extra: Dict[str, str], include_sampled: bool = False) -> Dict:
    wait_idle_vram(500.0, 60)
    args = [
        "-m", MODEL, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling",
    ]
    lp = Path(f"/tmp/p17_abba_{lbl}.log")
    srv = start_server("vk", args, lp, port=18080, extra_env=env_extra, wait_timeout=240)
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
    tgs: List[float] = []
    shas: List[str] = []
    tot_n = 0
    tot_ms = 0.0
    sampled_tgs: List[float] = []
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for _, msgs in PROMPTS:
            res = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=240)
            tim = res.get("timings", {}) or {}
            tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
            tot_n += int(tim.get("predicted_n", 0) or 0)
            tot_ms += float(tim.get("predicted_ms", 0.0) or 0.0)
            msg = res["choices"][0]["message"]
            full_txt = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
            shas.append(hashlib.sha256(full_txt.encode("utf-8")).hexdigest())
        if include_sampled:
            for _, msgs in PROMPTS:
                res = srv.chat(msgs, max_tokens=512, temperature=0.7, seed=42,
                               extra={"top_p": 0.95, "top_k": 40}, timeout_s=240)
                tim = res.get("timings", {}) or {}
                sampled_tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
    finally:
        stop_sw.set()
        th.join(timeout=2)
        srv.stop()
        lp.unlink(missing_ok=True)
    rec = {
        "lbl": lbl,
        "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
        "agg_tg_tps": round(1000.0 * tot_n / tot_ms, 2) if tot_ms > 0 else 0.0,
        "per_prompt_tps": [round(x, 2) for x in tgs],
        "shas": shas,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "proc_vmswap_mib": round(max_vmswap[0], 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
        "idle_after_mib": round(read_vram_used_mib(), 1),
    }
    if include_sampled:
        rec["sampled_mean_tg_tps"] = round(sum(sampled_tgs) / len(sampled_tgs), 2)
        rec["sampled_per_prompt_tps"] = [round(x, 2) for x in sampled_tgs]
    return rec


def parse_kv(s: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not s:
        return out
    for part in s.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--off-env", required=True, help="Comma-separated KEY=VAL for OFF arm")
    ap.add_argument("--on-env", default="", help="Comma-separated KEY=VAL for ON arm")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--sampled", action="store_true")
    ap.add_argument("--skip-tbo", action="store_true")
    args = ap.parse_args()

    off_env = parse_kv(args.off_env)
    on_env = parse_kv(args.on_env)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    out: Dict = {"off_env": off_env, "on_env": on_env}

    if not args.skip_tbo:
        print("=== [1/3] TBO MUL_MAT ON / OFF ===", flush=True)
        out["tbo_on"] = run_tbo(on_env, "MUL_MAT")
        out["tbo_off"] = run_tbo(off_env, "MUL_MAT")
        print(f"  TBO ON:  {out['tbo_on']}", flush=True)
        print(f"  TBO OFF: {out['tbo_off']}", flush=True)

    print("=== [2/3] Warm ABBA llama-bench d0_tg128 (r=5) ===", flush=True)
    # Warmup GPU first
    _ = run_bench_tg128(off_env, reps=1)
    bench_runs = []
    for lbl, env in [("off1", off_env), ("on1", on_env), ("on2", on_env), ("off2", off_env)]:
        ts = run_bench_tg128(env, reps=5)
        bench_runs.append([lbl, ts])
        print(f"  bench {lbl}: {ts:.2f} t/s", flush=True)
    off_b = round((bench_runs[0][1] + bench_runs[3][1]) / 2.0, 2)
    on_b = round((bench_runs[1][1] + bench_runs[2][1]) / 2.0, 2)
    out["bench_abba"] = {
        "runs": bench_runs,
        "off_mean": off_b,
        "on_mean": on_b,
        "delta_tps": round(on_b - off_b, 2),
        "delta_pct": round((on_b / off_b - 1.0) * 100.0, 2),
    }
    print(f"  bench ABBA: OFF={off_b} ON={on_b} delta={out['bench_abba']['delta_tps']:+.2f} ({out['bench_abba']['delta_pct']:+.2f}%)", flush=True)

    print("=== [3/3] Warm ABBA canon5 d0 ===", flush=True)
    c5_runs = []
    for lbl, env in [("off1", off_env), ("on1", on_env), ("on2", on_env), ("off2", off_env)]:
        r = run_canon5(lbl, env, include_sampled=args.sampled)
        c5_runs.append(r)
        print(f"  canon5 {lbl}: greedy={r['mean_tg_tps']} agg={r['agg_tg_tps']} sampled={r.get('sampled_mean_tg_tps')} vram={r['peak_vram_mib']} vmswap={r['proc_vmswap_mib']}", flush=True)

    off_c = round((c5_runs[0]["mean_tg_tps"] + c5_runs[3]["mean_tg_tps"]) / 2.0, 2)
    on_c = round((c5_runs[1]["mean_tg_tps"] + c5_runs[2]["mean_tg_tps"]) / 2.0, 2)
    parity_n = sum(1 for a, b in zip(c5_runs[0]["shas"], c5_runs[1]["shas"]) if a == b)
    parity_on12 = sum(1 for a, b in zip(c5_runs[1]["shas"], c5_runs[2]["shas"]) if a == b)
    out["canon5_abba"] = {
        "runs": c5_runs,
        "off_mean": off_c,
        "on_mean": on_c,
        "delta_tps": round(on_c - off_c, 2),
        "delta_pct": round((on_c / off_c - 1.0) * 100.0, 2),
        "parity_vs_off": f"{parity_n}/5",
        "parity_on_self": f"{parity_on12}/5",
    }
    if args.sampled:
        off_s = round((c5_runs[0]["sampled_mean_tg_tps"] + c5_runs[3]["sampled_mean_tg_tps"]) / 2.0, 2)
        on_s = round((c5_runs[1]["sampled_mean_tg_tps"] + c5_runs[2]["sampled_mean_tg_tps"]) / 2.0, 2)
        out["canon5_abba"]["sampled_off_mean"] = off_s
        out["canon5_abba"]["sampled_on_mean"] = on_s
        out["canon5_abba"]["sampled_delta_tps"] = round(on_s - off_s, 2)
        out["canon5_abba"]["sampled_delta_pct"] = round((on_s / off_s - 1.0) * 100.0, 2)

    print(f"  canon5 ABBA: OFF={off_c} ON={on_c} delta={out['canon5_abba']['delta_tps']:+.2f} ({out['canon5_abba']['delta_pct']:+.2f}%) parity={parity_n}/5", flush=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
