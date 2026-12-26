#!/usr/bin/env python3
"""Track 18B: Production --reasoning-budget Sweep for mistral5-nano-max.

Reuses Qwen4's read-only bench_lcb_aime_paired.py grading/dataset helpers (with
sys.dont_write_bytecode = True so nothing under Qwen4_35B_A3B Optimization/ is touched).

Evaluates reasoning-budget tiers serially on :18080 against IQ2_S-TrimR1-WabQ8.gguf
with identical 2x64K production flags:
  - rb4096:  --reasoning-budget 4096,  max_tokens=12288 (optional floor)
  - rb8192:  --reasoning-budget 8192,  max_tokens=16384 (live production baseline)
  - rb12288: --reasoning-budget 12288, max_tokens=16384 (Phase 17B baseline)
  - rb16384: --reasoning-budget 16384, max_tokens=24576 (primary upgrade candidate)
  - rb20480: --reasoning-budget 20480, max_tokens=28672 (conditional only)

Resumable via per-problem JSON checkpointing.
"""

from __future__ import annotations

import sys

# Must be set before importing anything from Qwen4_35B_A3B Optimization/
sys.dont_write_bytecode = True

import argparse
import concurrent.futures
import importlib.util
import json
import math
import os
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
QWEN4_ROOT = Path("/home/<user>/Projects/Qwen4_35B_A3B Optimization")
QWEN4_BENCH_PY = QWEN4_ROOT / "scripts/bench_lcb_aime_paired.py"
DEFAULT_DATASET_DIR = QWEN4_ROOT / "runs/phase13_opt13/13c2/datasets"

MODEL_MAX = "/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"

ARM_SPECS: Dict[str, Tuple[int, int]] = {
    "rb4096":  (4096,  12288),
    "rb8192":  (8192,  16384),
    "rb12288": (12288, 16384),
    "rb16384": (16384, 24576),
    "rb20480": (20480, 28672),
}

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from phase0_common import ServerHandle, read_vram_used_mib, wait_idle_vram  # noqa: E402


def _load_qwen4_helpers():
    spec = importlib.util.spec_from_file_location("qwen4_bench_lcb_aime", str(QWEN4_BENCH_PY))
    assert spec and spec.loader, f"Failed to load {QWEN4_BENCH_PY}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def _post_json(port: int, path: str, body: Dict[str, Any], timeout: int = 900) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def count_tokens(port: int, text: str) -> int:
    if not text:
        return 0
    try:
        resp = _post_json(port, "/tokenize", {"content": text, "add_special": False}, timeout=60)
        toks = resp.get("tokens")
        if isinstance(toks, list):
            return len(toks)
    except Exception:
        pass
    return max(1, len(text) // 4)


def start_max_server(
    bin_dir: Path,
    port: int,
    reasoning_budget: int,
    log_path: Path,
) -> ServerHandle:
    wait_idle_vram(500.0, 60)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / "llama-server"
    assert exe.exists(), f"Missing llama-server at {exe}"

    args = [
        "--host", "127.0.0.1",
        "--port", str(port),
        "-m", MODEL_MAX,
        "--alias", "mistral5-nano-max",
        "--device", "Vulkan1",
        "--split-mode", "none",
        "-ngl", "999",
        "--fit", "off",
        "-c", "131072",
        "-np", "2",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--no-kv-unified",
        "--load-mode", "none",
        "--jinja",
        "-fa", "on",
        "-b", "1024",
        "-ub", "1024",
        "--no-context-shift",
        "--cache-reuse", "0",
        "--cache-ram", "0",
        "--slot-prompt-similarity", "0.50",
        "--prefill-itl-target-ms", "80",
        "--prefill-itl-min-chunk", "32",
        "--backend-sampling",
        "--reasoning-budget", str(reasoning_budget),
        "--reasoning-budget-message", "Thinking budget reached. Provide the final answer now.",
        "--no-webui",
        "--no-webui-mcp-proxy",
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(bin_dir)

    log_f = open(log_path, "w")
    proc = subprocess.Popen(
        [str(exe)] + args,
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        text=True,
    )
    handle = ServerHandle(proc, log_path, port)
    try:
        handle.wait_ready(timeout_s=300)
    except Exception:
        handle.stop()
        log_f.close()
        raise
    return handle


def build_tasks(aime: List[Dict[str, Any]], lcb: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    for idx, it in enumerate(aime):
        q = (
            f"{it['problem']}\n\n"
            "Solve this problem carefully and put your final integer answer inside \\boxed{}."
        )
        tasks.append({
            "suite": "aime2025",
            "id": f"aime2025_{it.get('problem_idx', idx + 1)}",
            "difficulty": "aime",
            "prompt": q,
            "expected": int(it["answer"]),
            "seed": 10000 + idx,
        })
    for idx, it in enumerate(lcb):
        starter = (it.get("starter_code") or "").strip()
        if starter:
            fmt = (
                "Write a complete Python 3 solution completing the following starter code. "
                "Output your final code inside a single ```python``` code block.\n\n"
                f"```python\n{starter}\n```"
            )
        else:
            fmt = (
                "Write a complete standalone Python 3 program that reads from standard input (stdin) "
                "and writes to standard output (stdout). Output your final code inside a single ```python``` code block."
            )
        q = f"Problem: {it['question_title']}\n\n{it['question_content']}\n\n{fmt}"
        tasks.append({
            "suite": "lcb_v6",
            "id": it["question_id"],
            "difficulty": it["difficulty"],
            "prompt": q,
            "lcb_item": it,
            "seed": 20000 + idx,
        })
    return tasks


def eval_one(
    q4m,
    port: int,
    task: Dict[str, Any],
    max_tokens: int,
    reasoning_budget: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "messages": [{"role": "user", "content": task["prompt"]}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": task["seed"],
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if temperature > 0.0:
        body["top_p"] = top_p
        body["top_k"] = top_k

    t0 = time.monotonic()
    resp = _post_json(port, "/v1/chat/completions", body, timeout=900)
    wall_s = time.monotonic() - t0
    choice = resp["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    finish_reason = choice.get("finish_reason")
    tim = resp.get("timings", {}) or {}
    pred_n = int(tim.get("predicted_n", 0) or 0)
    pred_ms = float(tim.get("predicted_ms", 0.0) or 0.0)
    tok_s = float(tim.get("predicted_per_second", 0.0) or 0.0)
    prompt_n = int(tim.get("prompt_n", 0) or 0)

    think_tokens = count_tokens(port, reasoning)
    budget_hit = think_tokens >= (reasoning_budget - 32)

    if task["suite"] == "aime2025":
        got = q4m.extract_aime_answer(content)
        if got is None and reasoning:
            got = q4m.extract_aime_answer(reasoning)
        passed = (got is not None and got == task["expected"])
        detail = f"got={got} exp={task['expected']}"
    else:
        code = q4m.extract_python_code(content)
        passed, detail = q4m.grade_lcb_problem(task["lcb_item"], code)

    return {
        "id": task["id"],
        "suite": task["suite"],
        "difficulty": task["difficulty"],
        "seed": task["seed"],
        "passed": bool(passed),
        "detail": detail,
        "finish_reason": finish_reason,
        "budget_hit": bool(budget_hit),
        "wall_s": round(wall_s, 3),
        "prompt_n": prompt_n,
        "predicted_n": pred_n,
        "predicted_ms": round(pred_ms, 2),
        "thinking_tokens": think_tokens,
        "answer_tokens": max(0, pred_n - think_tokens),
        "tok_s": round(tok_s, 2),
        "content_len": len(content),
        "reasoning_len": len(reasoning),
    }


def summarize_slice(arr: List[Dict[str, Any]], rb: int) -> Dict[str, Any]:
    n = len(arr)
    p_cnt = sum(1 for r in arr if r["passed"])
    thinks = [float(r["thinking_tokens"]) for r in arr]
    ans = [float(r["answer_tokens"]) for r in arr]
    preds = [int(r["predicted_n"]) for r in arr]
    walls = [float(r["wall_s"]) for r in arr]
    tot_pred = sum(preds)
    tot_ms = sum(float(r.get("predicted_ms", 0.0)) for r in arr)
    tot_wall = sum(walls)
    bh_cnt = sum(1 for r in arr if r.get("thinking_tokens", 0) >= (rb - 32))
    bh_fail = sum(1 for r in arr if (r.get("thinking_tokens", 0) >= (rb - 32)) and not r["passed"])
    return {
        "passed": p_cnt,
        "total": n,
        "pct": round(100.0 * p_cnt / max(n, 1), 2),
        "truncated": sum(1 for r in arr if r["finish_reason"] == "length"),
        "budget_hits": bh_cnt,
        "budget_hit_pct": round(100.0 * bh_cnt / max(n, 1), 2),
        "budget_hit_failures": bh_fail,
        "thinking_tokens": {
            "mean": round(sum(thinks) / max(n, 1), 1),
            "p50": round(percentile(thinks, 50), 1),
            "p90": round(percentile(thinks, 90), 1),
            "p99": round(percentile(thinks, 99), 1),
            "max": int(max(thinks)) if thinks else 0,
        },
        "answer_tokens": {
            "mean": round(sum(ans) / max(n, 1), 1),
            "p50": round(percentile(ans, 50), 1),
            "p90": round(percentile(ans, 90), 1),
            "p99": round(percentile(ans, 99), 1),
            "max": int(max(ans)) if ans else 0,
        },
        "wall_s": {
            "sum": round(tot_wall, 2),
            "mean": round(tot_wall / max(n, 1), 2),
            "p50": round(percentile(walls, 50), 2),
            "p95": round(percentile(walls, 95), 2),
            "p99": round(percentile(walls, 99), 2),
            "max": round(max(walls), 2) if walls else 0.0,
            "p99_lt_240s": (percentile(walls, 99) < 240.0) if walls else True,
            "max_lt_300s": (max(walls) < 300.0) if walls else True,
        },
        "mean_predicted_tokens": round(tot_pred / max(n, 1), 1),
        "mean_tok_s": round(sum(float(r["tok_s"]) for r in arr) / max(n, 1), 2),
        "agg_tok_s": round(1000.0 * tot_pred / tot_ms, 2) if tot_ms > 0 else 0.0,
    }


def paired_mcnemar(q4m, cand_recs: List[Dict[str, Any]], base_recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    slices: List[Tuple[str, Any]] = [
        ("overall", lambda r: True),
        ("aime2025", lambda r: r["suite"] == "aime2025"),
        ("lcb_total", lambda r: r["suite"] == "lcb_v6"),
        ("lcb_easy", lambda r: r["suite"] == "lcb_v6" and r["difficulty"] == "easy"),
        ("lcb_medium", lambda r: r["suite"] == "lcb_v6" and r["difficulty"] == "medium"),
        ("lcb_hard", lambda r: r["suite"] == "lcb_v6" and r["difficulty"] == "hard"),
    ]
    out: Dict[str, Any] = {}
    for sname, pred in slices:
        rc = [r for r in cand_recs if pred(r)]
        rb = [r for r in base_recs if pred(r)]
        assert [x["id"] for x in rc] == [y["id"] for y in rb], f"ID mismatch on {sname}"
        cand_only = sum(1 for x, y in zip(rc, rb) if x["passed"] and not y["passed"])
        base_only = sum(1 for x, y in zip(rc, rb) if not x["passed"] and y["passed"])
        both_pass = sum(1 for x, y in zip(rc, rb) if x["passed"] and y["passed"])
        both_fail = sum(1 for x, y in zip(rc, rb) if not x["passed"] and not y["passed"])
        n = len(rc)
        delta_probs = cand_only - base_only
        out[sname] = {
            "n": n,
            "cand_pass": both_pass + cand_only,
            "base_pass": both_pass + base_only,
            "delta_problems": delta_probs,
            "delta_pp": round(100.0 * delta_probs / max(n, 1), 2),
            "cand_only_pass": cand_only,
            "base_only_pass": base_only,
            "both_pass": both_pass,
            "both_fail": both_fail,
            "mcnemar_exact_p": round(q4m.mcnemar_exact_p(cand_only, base_only), 6),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", type=Path, required=True, help="Directory with llama-server and shared libs")
    ap.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/phase18/track18b")
    ap.add_argument("--arms", default="rb8192,rb12288,rb16384")
    ap.add_argument("--n-aime", type=int, default=30)
    ap.add_argument("--n-lcb", type=int, default=60)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--port", type=int, default=18080)
    args = ap.parse_args()

    q4m = _load_qwen4_helpers()
    aime, lcb = q4m.select_datasets(args.dataset_dir, args.n_aime, args.n_lcb)
    tasks = build_tasks(aime, lcb)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        assert a in ARM_SPECS, f"Unknown arm '{a}' (known: {sorted(ARM_SPECS)})"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "reasoning_budget_summary.json"
    records_path = args.out_dir / "reasoning_budget_records.json"

    print(
        f"=== Track 18B Production --reasoning-budget Sweep ===\n"
        f"  bin_dir={args.bin_dir}\n"
        f"  AIME2025={len(aime)} LCB_v6={len(lcb)} total={len(tasks)} | arms={arms}\n"
        f"  temp={args.temperature} top_p={args.top_p} top_k={args.top_k} conc={args.concurrency}",
        flush=True,
    )

    arm_records: Dict[str, List[Dict[str, Any]]] = {}
    arm_telemetry: Dict[str, Dict[str, Any]] = {}

    for arm in arms:
        rb, max_toks = ARM_SPECS[arm]
        arm_ckpt_path = ckpt_dir / f"{arm}_records.json"
        arm_telem_path = ckpt_dir / f"{arm}_telemetry.json"
        done_by_id: Dict[str, Dict[str, Any]] = {}
        if arm_ckpt_path.exists():
            for rec in json.loads(arm_ckpt_path.read_text()):
                done_by_id[rec["id"]] = rec
        prior_telem: Dict[str, Any] = json.loads(arm_telem_path.read_text()) if arm_telem_path.exists() else {}

        pending = [t for t in tasks if t["id"] not in done_by_id]
        print(
            f"\n--- Arm '{arm}' (rb={rb}, max_tokens={max_toks}): "
            f"{len(done_by_id)}/{len(tasks)} cached, {len(pending)} pending ---",
            flush=True,
        )

        if pending:
            log_p = Path(f"/tmp/p18_18b_{arm}.log")
            srv = start_max_server(args.bin_dir, args.port, rb, log_p)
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
            t_arm = time.monotonic()
            ckpt_lock = threading.Lock()
            had_error = False
            try:
                _post_json(args.port, "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "Say ready."}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "seed": 42,
                }, timeout=120)

                with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                    futs = {
                        ex.submit(
                            eval_one,
                            q4m,
                            args.port,
                            t,
                            max_toks,
                            rb,
                            args.temperature,
                            args.top_p,
                            args.top_k,
                        ): t
                        for t in pending
                    }
                    for fut in concurrent.futures.as_completed(futs):
                        rec = fut.result()
                        with ckpt_lock:
                            done_by_id[rec["id"]] = rec
                            ordered = [done_by_id[t["id"]] for t in tasks if t["id"] in done_by_id]
                            arm_ckpt_path.write_text(json.dumps(ordered, indent=2) + "\n")
                            n_done = len(ordered)
                            if n_done % 5 == 0 or n_done == len(tasks):
                                a_arr = [r for r in ordered if r["suite"] == "aime2025"]
                                l_arr = [r for r in ordered if r["suite"] == "lcb_v6"]
                                a_p = sum(1 for r in a_arr if r["passed"])
                                l_p = sum(1 for r in l_arr if r["passed"])
                                tr = sum(1 for r in ordered if r["finish_reason"] == "length")
                                bh = sum(1 for r in ordered if r["thinking_tokens"] >= rb - 32)
                                mtg = sum(r["tok_s"] for r in ordered) / max(n_done, 1)
                                max_w = max(r["wall_s"] for r in ordered)
                                print(
                                    f"  [{arm:7s}] {n_done:2d}/{len(tasks)} | "
                                    f"AIME={a_p}/{len(a_arr)} LCB={l_p}/{len(l_arr)} | "
                                    f"bh={bh} trunc={tr} max_w={max_w:.1f}s tg={mtg:.1f} | "
                                    f"vram={srv.peak_vram_mib:.1f} vmswap={max_vmswap[0]:.1f} | "
                                    f"elapsed={time.monotonic()-t_arm:.0f}s",
                                    flush=True,
                                )
            except Exception:
                had_error = True
                rc = srv.proc.poll()
                print(f"  [ERROR] arm={arm} srv.proc.poll()={rc} log={log_p}", flush=True)
                try:
                    tail = "\n".join(log_p.read_text(errors="replace").splitlines()[-60:])
                    print(f"=== SERVER LOG TAIL ({log_p}) ===\n{tail}\n=== END LOG TAIL ===", flush=True)
                except OSError:
                    pass
                raise
            finally:
                arm_wall_s = time.monotonic() - t_arm
                stop_sw.set()
                sw_th.join(timeout=2)
                srv.stop()
                if not had_error:
                    log_p.unlink(missing_ok=True)
            time.sleep(1.5)
            idle_after = round(read_vram_used_mib(), 1)
            telem = {
                "bin_dir": str(args.bin_dir),
                "model": MODEL_MAX,
                "reasoning_budget": rb,
                "max_tokens": max_toks,
                "peak_vram_mib": round(max(srv.peak_vram_mib, prior_telem.get("peak_vram_mib", 0.0)), 1),
                "peak_rss_gib": round(max(srv.peak_rss_gib, prior_telem.get("peak_rss_gib", 0.0)), 2),
                "proc_vmswap_mib": round(max(max_vmswap[0], prior_telem.get("proc_vmswap_mib", 0.0)), 1),
                "peak_swap_delta_mib": round(max(srv.peak_swap_delta_mib, prior_telem.get("peak_swap_delta_mib", 0.0)), 1),
                "idle_vram_after_mib": idle_after,
                "wall_clock_tts_s": round(prior_telem.get("wall_clock_tts_s", 0.0) + arm_wall_s, 1),
                "vram_under_32300": max(srv.peak_vram_mib, prior_telem.get("peak_vram_mib", 0.0)) < 32300.0,
                "zero_proc_vmswap": max(max_vmswap[0], prior_telem.get("proc_vmswap_mib", 0.0)) == 0.0,
            }
            arm_telem_path.write_text(json.dumps(telem, indent=2) + "\n")
            arm_telemetry[arm] = telem
        else:
            arm_telemetry[arm] = prior_telem

        arm_records[arm] = [done_by_id[t["id"]] for t in tasks]

    # Also include any previously completed arms in checkpoints/ so summary always reflects the full sweep
    for arm_name in ARM_SPECS:
        if arm_name not in arm_records:
            cp = ckpt_dir / f"{arm_name}_records.json"
            tp = ckpt_dir / f"{arm_name}_telemetry.json"
            if cp.exists() and tp.exists():
                recs = json.loads(cp.read_text())
                if len(recs) == len(tasks):
                    arm_records[arm_name] = recs
                    arm_telemetry[arm_name] = json.loads(tp.read_text())

    ordered_arms = [a for a in ["rb4096", "rb8192", "rb12288", "rb16384", "rb20480"] if a in arm_records]

    summary: Dict[str, Any] = {
        "bin_dir": str(args.bin_dir),
        "model": MODEL_MAX,
        "n_aime": len(aime),
        "n_lcb": len(lcb),
        "total_problems": len(tasks),
        "litellm_timeout_s": 300.0,
        "litellm_max_tokens": 24576,
        "config": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "concurrency": args.concurrency,
        },
        "arms": {},
        "paired_mcnemar_vs_rb8192": {},
        "paired_mcnemar_vs_rb12288": {},
    }

    for arm in ordered_arms:
        rb, max_toks = ARM_SPECS[arm]
        recs = arm_records[arm]
        summary["arms"][arm] = {
            "reasoning_budget": rb,
            "max_tokens": max_toks,
            "telemetry": arm_telemetry[arm],
            "overall": summarize_slice(recs, rb),
            "aime2025": summarize_slice([r for r in recs if r["suite"] == "aime2025"], rb),
            "lcb_total": summarize_slice([r for r in recs if r["suite"] == "lcb_v6"], rb),
            "lcb_easy": summarize_slice([r for r in recs if r["suite"] == "lcb_v6" and r["difficulty"] == "easy"], rb),
            "lcb_medium": summarize_slice([r for r in recs if r["suite"] == "lcb_v6" and r["difficulty"] == "medium"], rb),
            "lcb_hard": summarize_slice([r for r in recs if r["suite"] == "lcb_v6" and r["difficulty"] == "hard"], rb),
        }

    if "rb8192" in arm_records:
        for arm in ordered_arms:
            if arm != "rb8192":
                summary["paired_mcnemar_vs_rb8192"][arm] = paired_mcnemar(q4m, arm_records[arm], arm_records["rb8192"])
    if "rb12288" in arm_records:
        for arm in ordered_arms:
            if arm != "rb12288":
                summary["paired_mcnemar_vs_rb12288"][arm] = paired_mcnemar(q4m, arm_records[arm], arm_records["rb12288"])

    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    records_path.write_text(json.dumps({a: arm_records[a] for a in ordered_arms}, indent=2) + "\n")
    print("\n=== TRACK 18B REASONING BUDGET SUMMARY ===", flush=True)
    for arm in ordered_arms:
        a = summary["arms"][arm]
        ov = a["overall"]
        ai = a["aime2025"]
        lc = a["lcb_total"]
        tl = a["telemetry"]
        print(
            f"  {arm:7s} (max={a['max_tokens']}): "
            f"overall={ov['passed']}/{ov['total']} ({ov['pct']:.2f}%) "
            f"AIME={ai['passed']}/{ai['total']} LCB={lc['passed']}/{lc['total']} "
            f"bh={ov['budget_hits']}({ov['budget_hit_failures']} fail) trunc={ov['truncated']} "
            f"p50/p95/p99/max={ov['wall_s']['p50']}/{ov['wall_s']['p95']}/{ov['wall_s']['p99']}/{ov['wall_s']['max']}s "
            f"TTS={tl.get('wall_clock_tts_s')}s vram={tl.get('peak_vram_mib')}MiB",
            flush=True,
        )
    print(f"WROTE {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
