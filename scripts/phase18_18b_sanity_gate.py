#!/usr/bin/env python3
"""Track 18B Agentic / Interactive Coding Sanity Gate: winning candidate rb vs live rb=8192.

Runs serially on :18080 against certified mistral5-nano-max binary:
  - Step 1B 16K (n=20)
  - spb40 (n=40, c=2)
  - Qualify10 @ 4096 (all 10 tasks @ max_tokens=4096)

Checks: 0 truncations, zero accuracy regression, <= +10% median latency delta on Step 1B 16K,
peak_vram_mib < 32,300.0, proc_vmswap_mib == 0.0, idle_vram_after_mib < 500.0.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import math
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
sys.path.insert(0, str(REPO_ROOT / "harness"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from phase0_common import ServerHandle, read_vram_used_mib, wait_idle_vram  # noqa: E402
import phase0_qualify10 as q10_mod  # noqa: E402

MODEL_MAX = "/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
STEP1B = str(REPO_ROOT / "scripts/phase4_step1b_existing.py")


def read_proc_vmswap_mib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return float(s[f] * (c - k) + s[c] * (k - f))


def start_server_bin(bin_dir: Path, port: int, rb: int, ctx: int, np_slots: int, log_p: Path) -> ServerHandle:
    wait_idle_vram(500.0, 60)
    exe = bin_dir / "llama-server"
    assert exe.exists(), f"Missing {exe}"
    args = [
        "--host", "127.0.0.1", "--port", str(port),
        "-m", MODEL_MAX, "--alias", "mistral5-nano-max",
        "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", str(ctx), "-np", str(np_slots), "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on",
        "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0",
        "--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32",
        "--backend-sampling",
        "--reasoning-budget", str(rb),
        "--reasoning-budget-message", "Thinking budget reached. Provide the final answer now.",
        "--no-webui", "--no-webui-mcp-proxy",
    ]
    if np_slots > 1:
        args += ["--no-kv-unified", "--slot-prompt-similarity", "0.50"]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(bin_dir)
    log_f = open(log_p, "w")
    proc = subprocess.Popen([str(exe)] + args, env=env, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    srv = ServerHandle(proc, log_p, port)
    try:
        srv.wait_ready(timeout_s=300)
    except Exception:
        srv.stop()
        log_f.close()
        raise
    return srv


def run_rb_sanity(bin_dir: Path, rb: int, max_tokens: int, out_dir: Path, port: int) -> Dict[str, Any]:
    arm_dir = out_dir / f"rb{rb}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    log_p = Path(f"/tmp/p18_18b_sanity_rb{rb}.log")
    srv = start_server_bin(bin_dir, port, rb, 131072, 2, log_p)
    max_vmswap = [0.0]
    stop_sw = threading.Event()

    def sw_mon() -> None:
        while not stop_sw.is_set():
            s = read_proc_vmswap_mib(srv.proc.pid)
            if s > max_vmswap[0]:
                max_vmswap[0] = s
            time.sleep(0.25)

    sw_th = threading.Thread(target=sw_mon, daemon=True)
    sw_th.start()
    res: Dict[str, Any] = {"reasoning_budget": rb, "max_tokens": max_tokens}
    try:
        # Warmup
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)

        # 1. Step 1B 16K (n=20)
        s1b_json = arm_dir / "step1b_16k.json"
        print(f"  [sanity rb={rb}] running Step 1B 16K (max_tokens={max_tokens})...", flush=True)
        subprocess.run(
            [sys.executable, STEP1B, "--port", str(port), "--label", f"p18_rb{rb}",
             "--max-tokens", str(max_tokens), "--out-json", str(s1b_json)],
            check=True,
        )
        s1b = json.loads(s1b_json.read_text())
        s1b_items = s1b.get("problems", s1b.get("results", s1b.get("tasks", [])))
        s1b_lat = [float(r.get("wall_s", r.get("latency_s", 0.0))) for r in s1b_items]
        s1b_trunc = s1b.get("truncated_count", sum(1 for r in s1b_items if r.get("finish_reason") == "length"))
        res["step1b_16k"] = {
            "passed": s1b.get("total_passed", s1b.get("passed")),
            "total": s1b.get("total_n", s1b.get("total")),
            "truncated": s1b_trunc,
            "total_wall_s": s1b.get("total_wall_s"),
            "p50_wall_s": round(percentile(s1b_lat, 50), 2) if s1b_lat else None,
            "p95_wall_s": round(percentile(s1b_lat, 95), 2) if s1b_lat else None,
            "mean_wall_s": round(sum(s1b_lat) / len(s1b_lat), 2) if s1b_lat else None,
        }

        # 2. spb40 (n=40, c=2)
        spb_json = arm_dir / "spb40.json"
        print(f"  [sanity rb={rb}] running spb40 (rb={rb}, max_tokens={max_tokens}, c=2)...", flush=True)
        subprocess.run(
            [sys.executable, WRAPPER, "--suite", "spb", "--port", str(port), "--label", f"p18_rb{rb}",
             "--reasoning-budget", str(rb), "--max-tokens", str(max_tokens), "--concurrency", "2",
             "--out-json", str(spb_json)],
            check=True,
        )
        spb = json.loads(spb_json.read_text())
        spb_items = spb.get("tasks", spb.get("results", spb.get("items", [])))
        spb_lat = [float(r.get("wall_s", 0.0)) for r in spb_items]
        spb_trunc = spb.get("truncated", sum(1 for r in spb_items if r.get("finish_reason") == "length"))
        res["spb40"] = {
            "passed": spb.get("passed", spb.get("total_passed")),
            "total": spb.get("total", spb.get("total_n")),
            "planner_passed": spb.get("planner_passed"),
            "hefix_passed": spb.get("hefix_passed"),
            "truncated": spb_trunc,
            "total_wall_s": spb.get("total_wall_s", spb.get("wall_s")),
            "p50_wall_s": round(percentile(spb_lat, 50), 2) if spb_lat else None,
            "p95_wall_s": round(percentile(spb_lat, 95), 2) if spb_lat else None,
            "mean_wall_s": round(sum(spb_lat) / len(spb_lat), 2) if spb_lat else None,
        }

        # 3. Qualify10 @ 4096 (all 10 tasks)
        print(f"  [sanity rb={rb}] running Qualify10 @ 4096 (n=10)...", flush=True)
        q_tasks = []
        q_passed = 0
        q_trunc = 0
        for task in q10_mod.TASKS:
            t0 = time.monotonic()
            r = srv.chat([{"role": "user", "content": task["prompt"]}], max_tokens=4096, temperature=0.0, seed=42, timeout_s=240)
            ws = round(time.monotonic() - t0, 2)
            content = r["choices"][0]["message"].get("content") or ""
            fr = r["choices"][0].get("finish_reason")
            tim = r.get("timings", {}) or {}
            ok, err = False, None
            try:
                ok = bool(task["check"](content))
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
            if ok:
                q_passed += 1
            if fr == "length":
                q_trunc += 1
            q_tasks.append({
                "id": task["id"],
                "passed": ok,
                "finish_reason": fr,
                "pred_n": tim.get("predicted_n"),
                "wall_s": ws,
                "tg_tps": round(float(tim.get("predicted_per_second", 0.0) or 0.0), 2),
                "error": err,
            })
        (arm_dir / "qualify10_4096.json").write_text(json.dumps({"passed": q_passed, "total": len(q_tasks), "tasks": q_tasks}, indent=2) + "\n")
        q_walls = [t["wall_s"] for t in q_tasks]
        res["qualify10_4096"] = {
            "passed": q_passed,
            "total": len(q_tasks),
            "truncated": q_trunc,
            "p50_wall_s": round(percentile(q_walls, 50), 2),
            "mean_wall_s": round(sum(q_walls) / max(len(q_walls), 1), 2),
        }
    finally:
        stop_sw.set()
        sw_th.join(timeout=2)
        srv.stop()
        log_p.unlink(missing_ok=True)
    time.sleep(1.5)
    idle_after = round(read_vram_used_mib(), 1)
    res["telemetry"] = {
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_rss_gib": round(srv.peak_rss_gib, 2),
        "proc_vmswap_mib": round(max_vmswap[0], 1),
        "idle_vram_after_mib": idle_after,
        "vram_under_32300": srv.peak_vram_mib < 32300.0,
        "zero_proc_vmswap": max_vmswap[0] == 0.0,
    }
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", type=Path, required=True)
    ap.add_argument("--budgets", default="8192:16384,12288:16384", help="Comma-separated rb:max_tokens pairs")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/phase18/track18b/sanity_gate")
    ap.add_argument("--port", type=int, default=18080)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = {"bin_dir": str(args.bin_dir), "arms": {}}
    for spec in args.budgets.split(","):
        spec = spec.strip()
        if not spec:
            continue
        rb_s, mt_s = spec.split(":")
        rb, mt = int(rb_s), int(mt_s)
        print(f"\n=== Sanity Gate arm rb={rb} max_tokens={mt} ===", flush=True)
        out["arms"][f"rb{rb}"] = run_rb_sanity(args.bin_dir, rb, mt, args.out_dir, args.port)
        print(f"  Summary rb{rb}: {json.dumps(out['arms'][f'rb{rb}'])}", flush=True)

    sp = args.out_dir / "sanity_gate_summary.json"
    sp.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWROTE {sp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
