#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

MODEL = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"

def read_vram_mib():
    return int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) / (1024 * 1024)

def read_swap_used_mib():
    vals = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("SwapTotal:") or line.startswith("SwapFree:"):
            k, v = line.split(":")
            vals[k] = int(v.strip().split()[0])
    return (vals["SwapTotal"] - vals["SwapFree"]) / 1024.0

def run_bench(bin_dir: Path, bench_args: list[str], extra_env: dict | None = None):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(bin_dir) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if extra_env:
        env.update(extra_env)
    cmd = [
        str(bin_dir / "llama-bench"),
        "-m", MODEL,
        "--device", "Vulkan1",
        "-ngl", "999",
        "-fa", "1",
    ] + bench_args + ["-o", "json"]

    deadline = time.time() + 15.0
    vram_start = read_vram_mib()
    while vram_start >= 500.0 and time.time() < deadline:
        time.sleep(0.5)
        vram_start = read_vram_mib()
    if vram_start >= 500.0:
        raise RuntimeError(f"card1 VRAM not idle after 15s: {vram_start:.1f} MiB")
    swap_start = read_swap_used_mib()
    peak_vram = vram_start
    peak_swap = swap_start
    stop = threading.Event()

    def sampler():
        nonlocal peak_vram, peak_swap
        while not stop.is_set():
            v = read_vram_mib()
            s = read_swap_used_mib()
            if v > peak_vram: peak_vram = v
            if s > peak_swap: peak_swap = s
            time.sleep(0.25)

    t = threading.Thread(target=sampler, daemon=True)
    t.start()
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    finally:
        stop.set()
        t.join(timeout=2.0)

    rows = json.loads(proc.stdout)
    out = {}
    for r in rows:
        key = f"p{r['n_prompt']}_n{r['n_gen']}_d{r['n_depth']}"
        out[key] = round(r["avg_ts"], 2)
    return {
        "metrics": out,
        "peak_vram_mib": round(peak_vram, 1),
        "swap_delta_mib": round(peak_swap - swap_start, 1),
        "commit": rows[0].get("build_commit", "?") if rows else "?",
        "raw": rows,
    }

def main():
    out_json = Path(sys.argv[1])
    dir_a = Path(sys.argv[2]).resolve()
    dir_b = Path(sys.argv[3]).resolve()
    bench_args = sys.argv[4:] if len(sys.argv) > 4 else ["-p", "512,2048", "-n", "128", "-d", "0,8192", "-r", "3"]
    seq = [("A1", dir_a), ("B1", dir_b), ("B2", dir_b), ("A2", dir_a)]
    runs = {}
    for label, d in seq:
        print(f"Running {label} ({d}) ...", flush=True)
        runs[label] = run_bench(d, bench_args)
        print(f"  {label} [{runs[label]['commit']}] vram={runs[label]['peak_vram_mib']} MiB swap_d={runs[label]['swap_delta_mib']} MiB {runs[label]['metrics']}", flush=True)

    keys = list(runs["A1"]["metrics"].keys())
    summary = {}
    print("\n=== ABBA SUMMARY (mean A vs mean B) ===", flush=True)
    for k in keys:
        ma = (runs["A1"]["metrics"][k] + runs["A2"]["metrics"][k]) / 2.0
        mb = (runs["B1"]["metrics"][k] + runs["B2"]["metrics"][k]) / 2.0
        pct = (mb - ma) / ma * 100.0 if ma else 0.0
        summary[k] = {"mean_a": round(ma, 2), "mean_b": round(mb, 2), "delta_pct": round(pct, 2)}
        print(f"  {k:16s}: A={ma:8.2f}  B={mb:8.2f}  ({pct:+6.2f}%)", flush=True)

    out_json.write_text(json.dumps({"bench_args": bench_args, "runs": runs, "summary": summary}, indent=2))
    print(f"Wrote {out_json}", flush=True)

if __name__ == "__main__":
    main()
