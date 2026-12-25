#!/usr/bin/env python3
"""Track 17B: Paired Non-Saturated Hard Coding & Reasoning Shootout (mistral5-nano-max vs mistral5-nano-coder).

Reuses Qwen4's read-only bench_lcb_aime_paired.py grading/dataset helpers (with
sys.dont_write_bytecode = True so nothing under Qwen4_35B_A3B Optimization/ is touched).

Evaluates both arms serially on :18080 with identical 2x64K production flags:
  - Arm A ('max'):   IQ2_S-TrimR1-WabQ8.gguf, 2x64K, d=0, -b 1024 -ub 1024
  - Arm B ('coder'): BF16NoIQ1S.gguf,         2x64K, d=2 MTP + DVM3, -b 1024 -ub 1024

Datasets (read-only):
  - aime_2025.json (n=30)
  - lcb_test6.jsonl (n=60 stratified: 20 easy / 20 medium / 20 hard)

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
import statistics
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
MODEL_CODER = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
MTP_MXFP4 = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")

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
    # Fallback rough estimate if /tokenize fails
    return max(1, len(text) // 4)


def start_arm_server(
    arm: str,
    bin_dir: Path,
    port: int,
    reasoning_budget: int,
    log_path: Path,
) -> ServerHandle:
    import os
    import subprocess

    wait_idle_vram(500.0, 60)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / "llama-server"
    assert exe.exists(), f"Missing llama-server at {exe}"

    model_path = MODEL_MAX if arm == "max" else MODEL_CODER
    args = [
        "--host", "127.0.0.1",
        "--port", str(port),
        "-m", model_path,
        "--alias", f"mistral5-nano-{arm}",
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
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
        "--no-webui",
        "--no-webui-mcp-proxy",
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(bin_dir)

    if arm == "coder":
        args += [
            "-md", MTP_MXFP4,
            "-ngld", "999",
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", "2",
            "--spec-draft-p-min", "0.0",
            "--spec-draft-longctx-pos", "24576",
            "--spec-draft-longctx-n", "2",
            "--spec-mtp-lookup-min", "12",
            "--spec-mtp-lookup-max", "28",
            "--spec-draft-batch-slots", "1",
            "--spec-draft-batch-n", "2",
        ]
        env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = DVM3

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
    draft_n = int(tim.get("draft_n", 0) or 0)
    draft_acc = int(tim.get("draft_n_accepted", 0) or 0)

    think_tokens = count_tokens(port, reasoning)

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
        "wall_s": round(wall_s, 3),
        "prompt_n": prompt_n,
        "predicted_n": pred_n,
        "predicted_ms": round(pred_ms, 2),
        "thinking_tokens": think_tokens,
        "answer_tokens": max(0, pred_n - think_tokens),
        "tok_s": round(tok_s, 2),
        "draft_n": draft_n,
        "draft_accepted": draft_acc,
        "content_len": len(content),
        "reasoning_len": len(reasoning),
    }


def summarize_slice(arr: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(arr)
    p_cnt = sum(1 for r in arr if r["passed"])
    thinks = [r["thinking_tokens"] for r in arr]
    preds = [r["predicted_n"] for r in arr]
    tot_pred = sum(preds)
    tot_ms = sum(r.get("predicted_ms", 0.0) for r in arr)
    tot_wall = sum(r["wall_s"] for r in arr)
    tot_dn = sum(r.get("draft_n", 0) for r in arr)
    tot_da = sum(r.get("draft_accepted", 0) for r in arr)
    return {
        "passed": p_cnt,
        "total": n,
        "pct": round(100.0 * p_cnt / max(n, 1), 2),
        "truncated": sum(1 for r in arr if r["finish_reason"] == "length"),
        "mean_thinking_tokens": round(sum(thinks) / max(n, 1), 1),
        "median_thinking_tokens": round(float(statistics.median(thinks)), 1) if thinks else 0.0,
        "mean_predicted_tokens": round(tot_pred / max(n, 1), 1),
        "mean_tok_s": round(sum(r["tok_s"] for r in arr) / max(n, 1), 2),
        "agg_tok_s": round(1000.0 * tot_pred / tot_ms, 2) if tot_ms > 0 else 0.0,
        "sum_wall_s": round(tot_wall, 2),
        "mean_wall_s": round(tot_wall / max(n, 1), 2),
        "mtp_acc_rate": round(tot_da / tot_dn, 4) if tot_dn > 0 else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", type=Path, required=True, help="Directory with llama-server and shared libs")
    ap.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/phase17/track17b")
    ap.add_argument("--arms", default="max,coder")
    ap.add_argument("--n-aime", type=int, default=30)
    ap.add_argument("--n-lcb", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--reasoning-budget", type=int, default=12288)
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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "hard_eval_summary.json"
    records_path = args.out_dir / "hard_eval_records.json"

    print(
        f"=== Track 17B Paired Hard Eval ===\n"
        f"  bin_dir={args.bin_dir}\n"
        f"  AIME2025={len(aime)} LCB_v6={len(lcb)} total={len(tasks)} | arms={arms}\n"
        f"  temp={args.temperature} top_p={args.top_p} top_k={args.top_k} "
        f"max_tokens={args.max_tokens} rb={args.reasoning_budget} conc={args.concurrency}",
        flush=True,
    )

    arm_records: Dict[str, List[Dict[str, Any]]] = {}
    arm_telemetry: Dict[str, Dict[str, Any]] = {}

    for arm in arms:
        arm_ckpt_path = ckpt_dir / f"{arm}_records.json"
        arm_telem_path = ckpt_dir / f"{arm}_telemetry.json"
        done_by_id: Dict[str, Dict[str, Any]] = {}
        if arm_ckpt_path.exists():
            for rec in json.loads(arm_ckpt_path.read_text()):
                done_by_id[rec["id"]] = rec
        prior_telem: Dict[str, Any] = json.loads(arm_telem_path.read_text()) if arm_telem_path.exists() else {}

        pending = [t for t in tasks if t["id"] not in done_by_id]
        print(f"\n--- Arm '{arm}': {len(done_by_id)}/{len(tasks)} cached, {len(pending)} pending ---", flush=True)

        if pending:
            log_p = Path(f"/tmp/p17_17b_{arm}.log")
            srv = start_arm_server(arm, args.bin_dir, args.port, args.reasoning_budget, log_p)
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
            try:
                # Warmup request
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
                            args.max_tokens,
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
                                mtg = sum(r["tok_s"] for r in ordered) / max(n_done, 1)
                                print(
                                    f"  [{arm:5s}] {n_done:2d}/{len(tasks)} | "
                                    f"AIME={a_p}/{len(a_arr)} LCB={l_p}/{len(l_arr)} | "
                                    f"trunc={tr} mean_tg={mtg:.1f} t/s | "
                                    f"vram={srv.peak_vram_mib:.1f} MiB vmswap={max_vmswap[0]:.1f} | "
                                    f"elapsed={time.monotonic()-t_arm:.0f}s",
                                    flush=True,
                                )
            finally:
                arm_wall_s = time.monotonic() - t_arm
                stop_sw.set()
                sw_th.join(timeout=2)
                srv.stop()
                log_p.unlink(missing_ok=True)
            time.sleep(1.5)
            idle_after = round(read_vram_used_mib(), 1)
            telem = {
                "bin_dir": str(args.bin_dir),
                "model": MODEL_MAX if arm == "max" else MODEL_CODER,
                "peak_vram_mib": round(max(srv.peak_vram_mib, prior_telem.get("peak_vram_mib", 0.0)), 1),
                "peak_rss_gib": round(max(srv.peak_rss_gib, prior_telem.get("peak_rss_gib", 0.0)), 2),
                "proc_vmswap_mib": round(max(max_vmswap[0], prior_telem.get("proc_vmswap_mib", 0.0)), 1),
                "peak_swap_delta_mib": round(max(srv.peak_swap_delta_mib, prior_telem.get("peak_swap_delta_mib", 0.0)), 1),
                "idle_vram_after_mib": idle_after,
                "wall_clock_tts_s": round(prior_telem.get("wall_clock_tts_s", 0.0) + arm_wall_s, 1),
                "vram_under_32300": srv.peak_vram_mib < 32300.0,
                "zero_proc_vmswap": max_vmswap[0] == 0.0,
            }
            arm_telem_path.write_text(json.dumps(telem, indent=2) + "\n")
            arm_telemetry[arm] = telem
        else:
            arm_telemetry[arm] = prior_telem

        arm_records[arm] = [done_by_id[t["id"]] for t in tasks]

    summary: Dict[str, Any] = {
        "bin_dir": str(args.bin_dir),
        "n_aime": len(aime),
        "n_lcb": len(lcb),
        "total_problems": len(tasks),
        "config": {
            "max_tokens": args.max_tokens,
            "reasoning_budget": args.reasoning_budget,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "concurrency": args.concurrency,
        },
        "arms": {},
        "paired_mcnemar_max_vs_coder": {},
    }

    for arm in arms:
        recs = arm_records[arm]
        summary["arms"][arm] = {
            "telemetry": arm_telemetry[arm],
            "overall": summarize_slice(recs),
            "aime2025": summarize_slice([r for r in recs if r["suite"] == "aime2025"]),
            "lcb_total": summarize_slice([r for r in recs if r["suite"] == "lcb_v6"]),
            "lcb_easy": summarize_slice([r for r in recs if r["suite"] == "lcb_v6" and r["difficulty"] == "easy"]),
            "lcb_medium": summarize_slice([r for r in recs if r["suite"] == "lcb_v6" and r["difficulty"] == "medium"]),
            "lcb_hard": summarize_slice([r for r in recs if r["suite"] == "lcb_v6" and r["difficulty"] == "hard"]),
        }

    if "max" in arm_records and "coder" in arm_records:
        slices: List[Tuple[str, Any]] = [
            ("overall", lambda r: True),
            ("aime2025", lambda r: r["suite"] == "aime2025"),
            ("lcb_total", lambda r: r["suite"] == "lcb_v6"),
            ("lcb_easy", lambda r: r["suite"] == "lcb_v6" and r["difficulty"] == "easy"),
            ("lcb_medium", lambda r: r["suite"] == "lcb_v6" and r["difficulty"] == "medium"),
            ("lcb_hard", lambda r: r["suite"] == "lcb_v6" and r["difficulty"] == "hard"),
        ]
        for sname, pred in slices:
            rm = [r for r in arm_records["max"] if pred(r)]
            rc = [r for r in arm_records["coder"] if pred(r)]
            assert [x["id"] for x in rm] == [y["id"] for y in rc], f"ID mismatch on {sname}"
            max_only = sum(1 for x, y in zip(rm, rc) if x["passed"] and not y["passed"])
            coder_only = sum(1 for x, y in zip(rm, rc) if not x["passed"] and y["passed"])
            both_pass = sum(1 for x, y in zip(rm, rc) if x["passed"] and y["passed"])
            both_fail = sum(1 for x, y in zip(rm, rc) if not x["passed"] and not y["passed"])
            n = len(rm)
            delta_probs = max_only - coder_only
            summary["paired_mcnemar_max_vs_coder"][sname] = {
                "n": n,
                "max_pass": both_pass + max_only,
                "coder_pass": both_pass + coder_only,
                "delta_problems": delta_probs,
                "delta_pp": round(100.0 * delta_probs / max(n, 1), 2),
                "max_only_pass": max_only,
                "coder_only_pass": coder_only,
                "both_pass": both_pass,
                "both_fail": both_fail,
                "mcnemar_exact_p": round(q4m.mcnemar_exact_p(max_only, coder_only), 6),
            }

    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    records_path.write_text(json.dumps(arm_records, indent=2) + "\n")
    print("\n=== TRACK 17B SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"WROTE {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
