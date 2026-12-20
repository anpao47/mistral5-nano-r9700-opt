#!/usr/bin/env python3
"""Phase 3 Track 3F Gate 3B: exact Phase-2-matched llama-bench r=5, Step 1B 16K (rb8192), Long-ctx Needles."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
BIN_DIR = ROOT / "build-vk/bin"
SRV_BIN = BIN_DIR / "llama-server"
BENCH_BIN = BIN_DIR / "llama-bench"
MODEL = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
MTP = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3 = str(ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OUT_DIR = ROOT / "runs/phase3/track3f"
DEV = Path("/sys/class/drm/card1/device")
PORT = 18080
URL = f"http://127.0.0.1:{PORT}"

sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "scripts"))
import phase1_hard_quality_gate as hq


def vram_mib() -> float:
    return int((DEV / "mem_info_vram_used").read_text().strip()) / (1024 * 1024)


def swap_mib() -> float:
    d = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        d[k] = int(v.strip().split()[0])
    return (d["SwapTotal"] - d["SwapFree"]) / 1024.0


def proc_rss_gib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / (1024 * 1024)
    except Exception:
        pass
    return 0.0


def wait_idle(limit=500.0, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if vram_mib() < limit:
            return
        time.sleep(1.0)
    raise RuntimeError(f"VRAM not idle: {vram_mib():.1f}")


def wait_health(proc, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("health timeout")


def run_llama_bench_matched():
    wait_idle()
    # Preserve the earlier -b 512 -ctk q8_0 run
    old = OUT_DIR / "gate3_llama_bench.json"
    if old.exists() and not (OUT_DIR / "gate3_llama_bench_q8b512.json").exists():
        shutil.copy2(old, OUT_DIR / "gate3_llama_bench_q8b512.json")

    print("=== Gate 3B-1: llama-bench r=5 (exact Phase 2 defaults: -b 2048 -ub 512 -ctk f16 -ctv f16 -fa 1) ===", flush=True)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(BIN_DIR)
    rows_all = []
    summary = {}
    for depth in (0, 8192):
        cmd = [
            str(BENCH_BIN), "-m", MODEL, "-dev", "Vulkan1", "-ngl", "999",
            "-fa", "1", "-p", "512,2048", "-n", "128", "-d", str(depth), "-r", "5", "-o", "json",
        ]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        rows = json.loads(p.stdout)
        rows_all.extend(rows)
        rec = {}
        for r in rows:
            key = f"pp{r['n_prompt']}" if r["n_prompt"] > 0 else f"tg{r['n_gen']}"
            rec[key] = {
                "avg_ts": round(r["avg_ts"], 2),
                "stddev_ts": round(r["stddev_ts"], 2),
                "samples_ts": [round(x, 2) for x in r.get("samples_ts", [])],
            }
        summary[f"d{depth}"] = rec
        print(f"  d={depth}: {rec}", flush=True)
    (OUT_DIR / "gate3_llama_bench_raw.json").write_text(json.dumps(rows_all, indent=2))
    (OUT_DIR / "gate3_llama_bench.json").write_text(json.dumps(summary, indent=2))


def run_step1b_16k():
    wait_idle()
    print("\n=== Gate 3B-2: Step 1B 16K Hard Quality Gate (rb8192, -np 1, dmax=2, DVM3, --backend-sampling) ===", flush=True)
    probs = hq.select_problems()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(BIN_DIR)
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = DVM3
    log_path = OUT_DIR / "gate3_step1b_16k.log"
    srv_args = [
        "-m", hq.MODEL_IQ2, "--device", "Vulkan1", "-ngl", "999",
        "-c", "32768", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja",
        "-fa", "on", "-b", "512", "-ub", "512",
        "-md", hq.MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    sw0 = swap_mib()
    peak_vram = 0.0
    peak_rss = 0.0
    peak_swap_d = 0.0
    results = []
    tgs = []
    counts = {s: {"passed": 0, "total": 0, "completed": 0, "completed_passed": 0, "truncated": 0} for s in ("lcb_medium", "lcb_hard", "hefix")}
    with open(log_path, "w") as lf:
        proc = subprocess.Popen([str(SRV_BIN)] + srv_args, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            wait_health(proc)
            peak_vram = max(peak_vram, vram_mib())
            peak_rss = max(peak_rss, proc_rss_gib(proc.pid))
            for idx, p in enumerate(probs):
                body = {
                    "model": "nemochonk",
                    "messages": [{"role": "user", "content": p["prompt"]}],
                    "temperature": 0.0, "seed": 42, "max_tokens": 16384, "cache_prompt": False,
                }
                req = urllib.request.Request(
                    f"{URL}/v1/chat/completions",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=900) as r:
                    d = json.loads(r.read().decode())
                wall_s = round(time.time() - t0, 2)
                choice = d["choices"][0]
                msg = choice["message"]
                fr = choice.get("finish_reason")
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or ""
                tim = d.get("timings", {})
                pred_n = tim.get("predicted_n", 0) or 0
                tg = float(tim.get("predicted_per_second", 0.0) or 0.0)
                tgs.append(tg)
                completed = (fr == "stop")
                empty_trunc = (fr == "length" and not content.strip())
                code = hq.extract_python_code(content)
                if p["suite"].startswith("lcb_"):
                    ok, detail = hq.grade_lcb_problem(p["raw"], code)
                else:
                    ok, detail = hq.grade_hefix_problem(p["raw"], code)
                c = counts[p["suite"]]
                c["total"] += 1
                if ok:
                    c["passed"] += 1
                if completed:
                    c["completed"] += 1
                    if ok:
                        c["completed_passed"] += 1
                else:
                    c["truncated"] += 1
                peak_vram = max(peak_vram, vram_mib())
                peak_rss = max(peak_rss, proc_rss_gib(proc.pid))
                peak_swap_d = max(peak_swap_d, swap_mib() - sw0)
                results.append({
                    "id": p["id"], "suite": p["suite"], "passed": bool(ok),
                    "detail": str(detail), "finish_reason": fr, "completed": completed,
                    "empty_trunc": empty_trunc, "pred_n": pred_n,
                    "reasoning_chars": len(reasoning), "content_chars": len(content),
                    "tg_tps": round(tg, 2), "wall_s": wall_s,
                })
                st = "PASS" if ok else f"FAIL({str(detail)[:32]})"
                print(f"  [{idx+1:02d}/{len(probs)}] {p['id'].ljust(26)} {st.ljust(40)} tok={str(pred_n).rjust(5)} fr={str(fr).ljust(6)} tg={tg:5.1f} w={wall_s:5.1f}s", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            time.sleep(2.5)

    tot_pass = sum(v["passed"] for v in counts.values())
    tot_n = sum(v["total"] for v in counts.values())
    tot_comp = sum(v["completed"] for v in counts.values())
    tot_comp_pass = sum(v["completed_passed"] for v in counts.values())
    tot_trunc = sum(v["truncated"] for v in counts.values())
    summary = {
        "name": "iq2xxs_vk_opt2_d2_rb8192_16k",
        "args": srv_args,
        "total_passed": tot_pass, "total_n": tot_n,
        "total_completed": tot_comp, "total_completed_passed": tot_comp_pass,
        "total_completed_pct": round(100.0 * tot_comp_pass / max(1, tot_comp), 1),
        "truncated_count": tot_trunc,
        "empty_trunc_count": sum(1 for r in results if r["empty_trunc"]),
        "by_suite": counts,
        "mean_tg_tps": round(sum(tgs) / max(len(tgs), 1), 2),
        "peak_vram_mib": round(peak_vram, 1),
        "peak_rss_gib": round(peak_rss, 2),
        "peak_swap_delta_mib": round(peak_swap_d, 1),
        "problems": results,
    }
    med, hrd, hfx = counts["lcb_medium"], counts["lcb_hard"], counts["hefix"]
    print(f"  STEP1B TOTAL: {tot_pass}/{tot_n} (comp {tot_comp_pass}/{tot_comp}={summary['total_completed_pct']}%, trunc={tot_trunc}, empty_trunc={summary['empty_trunc_count']}) "
          f"med={med['passed']}/{med['total']} hard={hrd['passed']}/{hrd['total']} hefix={hfx['passed']}/{hfx['total']} mean_tg={summary['mean_tg_tps']}", flush=True)
    (OUT_DIR / "gate3_step1b_16k.json").write_text(json.dumps(summary, indent=2))
    return summary


def run_needles():
    print("\n=== Gate 3B-3: Long-context Needles (29K/58K/108K/200K) ===", flush=True)
    src = (ROOT / "runs/phase2/track2e/gate3_longctx_needle.py").read_text()
    src = src.replace("runs/phase2/track2e", "runs/phase3/track3f")
    dst = OUT_DIR / "run_needles.py"
    dst.write_text(src)
    subprocess.run([sys.executable, str(dst)], check=True)


def main():
    run_llama_bench_matched()
    run_step1b_16k()
    run_needles()
    print("\nGate 3B COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
