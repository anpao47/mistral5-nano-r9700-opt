#!/usr/bin/env python3
"""Read-only wrappers running Qwen4 Track 4B suites against an already-running server on 127.0.0.1:PORT.

Does NOT modify any file in Qwen4_35B_A3B Optimization/ or harness/phase1_hard_quality_gate.py.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

QWEN4_ROOT = Path("/home/<user>/Projects/Qwen4_35B_A3B Optimization")
sys.path.insert(0, str(QWEN4_ROOT / "harness"))
sys.path.insert(0, str(QWEN4_ROOT / "scripts"))
sys.path.insert(0, "/home/<user>/Projects/DISIRI_MODEL_OPTIMIZATION/harness")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_planning_bugfix(port: int, label: str, reasoning_budget: int, max_tokens: int,
                        concurrency: int, out_json: Path) -> Dict[str, Any]:
    mod = load_module("bench_spb", QWEN4_ROOT / "scripts/bench_structured_planning_bugfix.py")
    hefix_path = QWEN4_ROOT / "runs/phase17_opt17/17b3/datasets/humanevalfix_20.json"
    tasks = mod.generate_agentic_planner_tasks(n=20, seed=20261207) + mod.load_humanevalfix_tasks(hefix_path)
    t0 = time.monotonic()

    def _one(task: Dict[str, Any]) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "messages": [{"role": "user", "content": task["prompt"]}],
            "max_tokens": max_tokens,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "seed": task["seed"],
            "chat_template_kwargs": {"enable_thinking": True},
            "reasoning_budget": reasoning_budget,
            "reasoning_budget_message": "\nI need to wrap up my reasoning now and output the final complete solution.\n",
        }
        ts = time.monotonic()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        wall_s = time.monotonic() - ts
        msg = d["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        tim = d.get("timings", {})
        prompt_n = int(tim.get("prompt_n", 0) or 0)
        pred_n = int(tim.get("predicted_n", 0) or 0)
        tot_chars = max(len(reasoning) + len(content), 1)
        think_est = int(round(pred_n * (len(reasoning) / tot_chars)))
        if task["suite"] == "agentic_planner":
            passed = mod.verify_agentic_reply(content, task["expected"])
        else:
            passed = mod.verify_humanevalfix_reply(content, task)
        return {
            "id": task["id"],
            "suite": task["suite"],
            "passed": passed,
            "finish_reason": d["choices"][0].get("finish_reason"),
            "wall_s": round(wall_s, 3),
            "prompt_n": prompt_n,
            "predicted_n": pred_n,
            "think_tokens_est": think_est,
            "tok_s": round(float(tim.get("predicted_per_second", 0.0) or 0.0), 2),
        }

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for r in ex.map(_one, tasks):
            results.append(r)
            print(f"  [spb:{label}] {r['id']:28s} pass={str(r['passed']):5s} n={r['predicted_n']:5d} tg={r['tok_s']:6.2f}", flush=True)
    wall = round(time.monotonic() - t0, 2)
    planner = [r for r in results if r["suite"] == "agentic_planner"]
    hefix = [r for r in results if r["suite"] != "agentic_planner"]
    passed_n = sum(1 for r in results if r["passed"])
    tgs = [r["tok_s"] for r in results if r["tok_s"] > 0]
    out = {
        "label": label,
        "suite": "structured_planning_bugfix_40",
        "reasoning_budget": reasoning_budget,
        "max_tokens": max_tokens,
        "concurrency": concurrency,
        "passed": passed_n,
        "total": len(results),
        "planner_passed": sum(1 for r in planner if r["passed"]),
        "planner_total": len(planner),
        "hefix_passed": sum(1 for r in hefix if r["passed"]),
        "hefix_total": len(hefix),
        "truncated": sum(1 for r in results if r["finish_reason"] == "length"),
        "mean_tok_s": round(sum(tgs) / len(tgs), 2) if tgs else 0.0,
        "mean_pred_n": round(sum(r["predicted_n"] for r in results) / len(results), 1),
        "total_wall_s": wall,
        "tasks": results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"SUMMARY spb {label}: {passed_n}/{len(results)} (planner {out['planner_passed']}/{out['planner_total']}, hefix {out['hefix_passed']}/{out['hefix_total']}) trunc={out['truncated']} mean_tg={out['mean_tok_s']} wall={wall}s", flush=True)
    return out


def run_qwen4_qualify10(port: int, label: str, out_json: Path) -> Dict[str, Any]:
    import qualify_disiri as qd
    results = []
    t0 = time.monotonic()
    for task in qd.TASKS:
        res = qd.run_chat_stream(port, "none", task["prompt"], max_tokens=1536)
        passed, reason, halluc = qd.grade_task(task["id"], res["content"])
        tim = res["timings"]
        entry = {
            "id": task["id"],
            "domain": task["domain"],
            "passed": passed,
            "reason": reason,
            "unsupported_or_hallucinated": halluc,
            "wall_s": res["wall_s"],
            "ttft_any_s": res["ttft_any_s"],
            "prompt_n": tim.get("prompt_n"),
            "prompt_per_sec": tim.get("prompt_per_second"),
            "predicted_n": tim.get("predicted_n"),
            "predicted_per_sec": tim.get("predicted_per_second"),
            "draft_n": tim.get("draft_n"),
            "draft_n_accepted": tim.get("draft_n_accepted"),
        }
        results.append(entry)
        print(f"  [q10:{label}] {task['id']:22s} pass={str(passed):5s} wall={res['wall_s']:6.2f}s tg={entry['predicted_per_sec']}", flush=True)
    passed_n = sum(1 for r in results if r["passed"])
    tgs = [r["predicted_per_sec"] for r in results if r.get("predicted_per_sec")]
    tot_pred = sum(r["predicted_n"] or 0 for r in results)
    tot_pred_s = sum((r["predicted_n"] / r["predicted_per_sec"]) for r in results if r.get("predicted_n") and r.get("predicted_per_sec"))
    out = {
        "label": label,
        "suite": "qwen4_qualify10",
        "passed": passed_n,
        "total": len(results),
        "unsupported_count": sum(1 for r in results if r["unsupported_or_hallucinated"]),
        "total_task_wall_s": round(sum(r["wall_s"] for r in results), 3),
        "suite_wall_s": round(time.monotonic() - t0, 3),
        "agg_decode_tok_s": round(tot_pred / tot_pred_s, 2) if tot_pred_s > 0 else None,
        "mean_decode_tok_s": round(sum(tgs) / len(tgs), 2) if tgs else None,
        "tasks": results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"SUMMARY q10 {label}: {passed_n}/{len(results)} mean_tg={out['mean_decode_tok_s']} agg_tg={out['agg_decode_tok_s']} wall={out['total_task_wall_s']}s", flush=True)
    return out


def run_code_edit_spec(port: int, label: str, out_json: Path, multiturn: bool = True) -> Dict[str, Any]:
    mod = load_module("bench_ces", QWEN4_ROOT / "scripts/bench_code_edit_spec.py")
    _ = mod.query_once(port, "Reply with OK.", 8)
    cases_out = {}
    edit_tgs = []
    for c in mod.CASES:
        res = mod.query_once(port, c["prompt"], c["max_tokens"])
        cases_out[c["id"]] = {
            "kind": c["kind"],
            "sha256": res["sha256"],
            "predicted_n": res["predicted_n"],
            "tok_s": res["tok_s"],
            "prompt_n": res["prompt_n"],
            "wall_s": res["wall_s"],
        }
        if c["kind"] == "edit":
            edit_tgs.append(res["tok_s"])
        print(f"  [ces:{label}] {c['id']:20s} n={res['predicted_n']:4d} tg={res['tok_s']:6.2f} sha={res['sha256'][:12]}", flush=True)
    if multiturn:
        mt = mod.run_multiturn_case(port)
        cases_out["multiturn_refactor"] = {
            "kind": "multiturn_edit",
            "sha256": mt["sha256"],
            "predicted_n": mt["predicted_n"],
            "tok_s": mt["tok_s"],
            "prompt_n": mt["prompt_n"],
            "wall_s": mt["wall_s"],
            "turn1_tok_s": mt["turn1_tok_s"],
            "turn1_sha256": mt["turn1_sha256"],
        }
        print(f"  [ces:{label}] multiturn_refactor   n={mt['predicted_n']:4d} tg={mt['tok_s']:6.2f} sha={mt['sha256'][:12]}", flush=True)
    out = {
        "label": label,
        "suite": "code_edit_spec",
        "edit_mean_tok_s": round(sum(edit_tgs) / len(edit_tgs), 2) if edit_tgs else None,
        "cases": cases_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"SUMMARY ces {label}: edit_mean={out['edit_mean_tok_s']} t/s", flush=True)
    return out


def run_hermes_cache(port: int, label: str, out_json: Path) -> Dict[str, Any]:
    mod = load_module("bench_hc", QWEN4_ROOT / "scripts/bench_hermes_cache.py")
    make_sys = mod.make_system_prompt
    post = mod.post_chat
    api_key = "none"
    post(port, api_key, [{"role": "user", "content": "Reply OK."}], max_tokens=4, enable_thinking=False)

    results: Dict[str, Any] = {"label": label, "suite": "hermes_cache"}

    # Scenario A: 5.6K non-thinking multi-turn
    sys_a = make_sys(5600, "Session A static tail: rev-1.")
    msgs_a = [{"role": "system", "content": sys_a}, {"role": "user", "content": "Acknowledge workspace ready in five words."}]
    a_turns = []
    r1 = post(port, api_key, msgs_a, max_tokens=16, enable_thinking=False)
    a_turns.append({"turn": 1, "kind": "cold_5.6k", **{k: v for k, v in r1.items() if k not in ("content", "reasoning")}})
    msgs_a.append({"role": "assistant", "content": r1["content"] or "Workspace ready."})
    msgs_a.append({"role": "user", "content": "Step 2: check thermal telemetry status in one short sentence."})
    r2 = post(port, api_key, msgs_a, max_tokens=16, enable_thinking=False)
    a_turns.append({"turn": 2, "kind": "warm_user_append", **{k: v for k, v in r2.items() if k not in ("content", "reasoning")}})
    msgs_a.append({"role": "assistant", "content": r2["content"] or "Thermal status nominal."})
    msgs_a.append({"role": "user", "content": "Tool output: {'hotspot_c': 64.0, 'vram_free_mib': 5400}. Confirm OK briefly."})
    r3 = post(port, api_key, msgs_a, max_tokens=16, enable_thinking=False)
    a_turns.append({"turn": 3, "kind": "warm_tool_append", **{k: v for k, v in r3.items() if k not in ("content", "reasoning")}})
    a_warm_ms = [t["prompt_ms"] for t in a_turns[1:]]
    results["scenario_a_nonthinking"] = {
        "turns": a_turns,
        "warm_prompt_ms_mean": round(sum(a_warm_ms) / len(a_warm_ms), 2),
        "warm_cache_hit_pct_min": min(t["cache_hit_pct"] for t in a_turns[1:]),
    }

    # Scenario B: 5.6K thinking multi-turn (reasoning stripped)
    sys_b = make_sys(5600, "Session B thinking mode: rev-2.")
    msgs_b = [{"role": "system", "content": sys_b}, {"role": "user", "content": "Compute 17 * 23 and answer with just the number."}]
    b_turns = []
    rb1 = post(port, api_key, msgs_b, max_tokens=48, enable_thinking=True)
    b_turns.append({"turn": 1, "kind": "cold_5.6k_thinking", "has_reasoning": bool(rb1["reasoning"]), **{k: v for k, v in rb1.items() if k not in ("content", "reasoning")}})
    msgs_b.append({"role": "assistant", "content": rb1["content"].strip() or "391"})
    msgs_b.append({"role": "user", "content": "Now add 9 to that number and reply with just the number."})
    rb2 = post(port, api_key, msgs_b, max_tokens=48, enable_thinking=True)
    b_turns.append({"turn": 2, "kind": "warm_thinking_t2", "has_reasoning": bool(rb2["reasoning"]), **{k: v for k, v in rb2.items() if k not in ("content", "reasoning")}})
    msgs_b.append({"role": "assistant", "content": rb2["content"].strip() or "400"})
    msgs_b.append({"role": "user", "content": "Divide that result by 8 and reply with just the number."})
    rb3 = post(port, api_key, msgs_b, max_tokens=48, enable_thinking=True)
    b_turns.append({"turn": 3, "kind": "warm_thinking_t3", "has_reasoning": bool(rb3["reasoning"]), **{k: v for k, v in rb3.items() if k not in ("content", "reasoning")}})
    b_warm_ms = [t["prompt_ms"] for t in b_turns[1:]]
    results["scenario_b_thinking"] = {
        "turns": b_turns,
        "warm_prompt_ms_mean": round(sum(b_warm_ms) / len(b_warm_ms), 2),
        "warm_cache_hit_pct_min": min(t["cache_hit_pct"] for t in b_turns[1:]),
    }

    # Scenario C: Late system-prompt mutation (5.6K)
    sys_c1 = make_sys(5600, "Ephemeral timestamp: 2026-12-05T12:00:00Z, build=opt10.")
    sys_c2 = make_sys(5600, "Ephemeral timestamp: 2026-12-05T12:05:30Z, build=opt10.")
    rc1 = post(port, api_key, [{"role": "system", "content": sys_c1}, {"role": "user", "content": "Say ready."}], max_tokens=8, enable_thinking=False)
    rc2 = post(port, api_key, [{"role": "system", "content": sys_c2}, {"role": "user", "content": "Say ready."}], max_tokens=8, enable_thinking=False)
    results["scenario_c_sys_mutation"] = {
        "turn1_cold": {k: v for k, v in rc1.items() if k not in ("content", "reasoning")},
        "turn2_mutated_tail": {k: v for k, v in rc2.items() if k not in ("content", "reasoning")},
    }

    # Scenario D: Aux-request slot isolation (11.3K main + 41-tok aux)
    sys_d = make_sys(11300, "Main Hermes 11K workspace session.")
    msgs_d = [{"role": "system", "content": sys_d}, {"role": "user", "content": "Confirm main 11K session loaded."}]
    rd1 = post(port, api_key, msgs_d, max_tokens=16, enable_thinking=False)
    msgs_d.append({"role": "assistant", "content": rd1["content"] or "Main session loaded."})
    rd_aux = post(port, api_key, [
        {"role": "system", "content": "Generate a 3-word title for this chat."},
        {"role": "user", "content": "User asked to confirm workspace session."},
    ], max_tokens=8, enable_thinking=False)
    msgs_d.append({"role": "user", "content": "Continue main 11K session: confirm telemetry intact in four words."})
    rd2 = post(port, api_key, msgs_d, max_tokens=16, enable_thinking=False)
    results["scenario_d_aux_isolation"] = {
        "main_turn1_cold": {k: v for k, v in rd1.items() if k not in ("content", "reasoning")},
        "aux_41tok": {k: v for k, v in rd_aux.items() if k not in ("content", "reasoning")},
        "main_turn2_after_aux": {k: v for k, v in rd2.items() if k not in ("content", "reasoning")},
        "retained_11k_slot": rd2["cache_n"] >= 11000,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"SUMMARY hermes {label}: cold_5.6k={r1['prompt_ms']}ms  a_warm={results['scenario_a_nonthinking']['warm_prompt_ms_mean']}ms  "
          f"sys_mut={rc2['cache_n']}/{rc2['total_prompt_n']} ({rc2['prompt_ms']}ms)  aux_retained={rd2['cache_n']>=11000} ({rd2['cache_n']})", flush=True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["spb", "q10", "ces", "hermes"], required=True)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--label", required=True)
    ap.add_argument("--reasoning-budget", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--no-multiturn", action="store_true")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    out = Path(args.out_json)
    if args.suite == "spb":
        run_planning_bugfix(args.port, args.label, args.reasoning_budget, args.max_tokens, args.concurrency, out)
    elif args.suite == "q10":
        run_qwen4_qualify10(args.port, args.label, out)
    elif args.suite == "ces":
        run_code_edit_spec(args.port, args.label, out, multiturn=not args.no_multiturn)
    elif args.suite == "hermes":
        run_hermes_cache(args.port, args.label, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
