#!/usr/bin/env python3
"""Phase 1 Step 1B: Hard Quality Gate (MXFP4 HIP vs UD-IQ2_XXS Vulkan1).

Runs 20 hard deterministic problems at temperature=0, seed=42, max_tokens=8192:
  - 6 LiveCodeBench v6 Medium
  - 6 LiveCodeBench v6 Hard
  - 8 HumanEvalFix Python bug-fix tasks
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import pickle
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from phase0_common import REPO_ROOT, start_server

LCB_PATH = Path("/home/<user>/Projects/Qwen4_35B_A3B Optimization/runs/phase13_opt13/13c2/datasets/lcb_test6.jsonl")
HEFIX_PATH = Path("/home/<user>/Projects/Qwen4_35B_A3B Optimization/runs/phase17_opt17/17b3/datasets/humanevalfix_20.json")
MODEL_MXFP4 = "/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
MTP_MXFP4 = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
MODEL_IQ2 = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"


def extract_python_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python3?|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def load_lcb_tests(item: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
    pub = json.loads(item["public_test_cases"])
    raw_priv = item["private_test_cases"]
    try:
        priv = json.loads(raw_priv)
    except Exception:
        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw_priv))))
    tests = pub + priv
    ttype = tests[0].get("testtype", "stdin") if tests else "stdin"
    return ttype, tests


def _norm_stdout(s: str) -> List[str]:
    return [ln.strip() for ln in s.strip().splitlines() if ln.strip() != ""]


def grade_lcb_problem(item: Dict[str, Any], code: str, per_test_timeout: float = 2.5, max_tests: int = 25) -> Tuple[bool, str]:
    if not code.strip():
        return False, "empty_code"
    ttype, tests = load_lcb_tests(item)
    if not tests:
        return False, "no_tests"
    if len(tests) > max_tests:
        tests = tests[:max_tests]

    with tempfile.TemporaryDirectory(prefix="lcb_eval_") as td:
        if ttype == "stdin":
            sol_path = Path(td) / "sol.py"
            sol_path.write_text(code, encoding="utf-8")
            for idx, tc in enumerate(tests):
                inp = tc.get("input", "")
                exp = tc.get("output", "")
                try:
                    proc = subprocess.run(
                        [sys.executable, str(sol_path)],
                        input=inp, text=True, capture_output=True, timeout=per_test_timeout,
                    )
                except subprocess.TimeoutExpired:
                    return False, "tle_test_" + str(idx)
                except Exception as e:
                    return False, "err_test_" + str(idx) + ":" + str(e)
                if proc.returncode != 0:
                    return False, "re_test_" + str(idx) + ":" + proc.stderr[-100:].strip()
                got_lines = _norm_stdout(proc.stdout)
                exp_lines = _norm_stdout(exp)
                if got_lines != exp_lines:
                    ok_float = False
                    if len(got_lines) == len(exp_lines):
                        ok_float = True
                        for gl, el in zip(got_lines, exp_lines):
                            if gl == el:
                                continue
                            try:
                                if not math.isclose(float(gl), float(el), rel_tol=1e-5, abs_tol=1e-5):
                                    ok_float = False
                                    break
                            except ValueError:
                                ok_float = False
                                break
                    if not ok_float:
                        return False, "wa_test_" + str(idx)
            return True, "passed_" + str(len(tests))
        else:
            meta = json.loads(item["metadata"]) if isinstance(item.get("metadata"), str) else (item.get("metadata") or {})
            func_name = meta.get("func_name", "")
            if not func_name:
                return False, "missing_func_name"
            runner_path = Path(td) / "run_func.py"
            tests_path = Path(td) / "tests.json"
            tests_path.write_text(json.dumps(tests), encoding="utf-8")
            prefix = (
                "from typing import *\n"
                "import collections, math, heapq, bisect, itertools, functools, operator, re, string, sys\n"
                "from collections import Counter, defaultdict, deque\n"
                "from functools import lru_cache, cache\n"
                "sys.setrecursionlimit(100000)\n\n"
            )
            harness_code = (
                prefix
                + code
                + "\n\nimport json as _json, math as _math\n"
                + "_tests = _json.loads(open(" + repr(str(tests_path)) + ").read())\n"
                + "_sol = Solution() if \"Solution\" in globals() else None\n"
                + "_fn = getattr(_sol, " + repr(func_name) + ") if _sol is not None and hasattr(_sol, " + repr(func_name) + ") else globals().get(" + repr(func_name) + ")\n"
                + "if _fn is None:\n"
                + "    print(\"FAIL:missing_fn\"); raise SystemExit(2)\n"
                + "for _i, _tc in enumerate(_tests):\n"
                + "    _args = [_json.loads(x) for x in _tc[\"input\"].strip().splitlines() if x.strip() != \"\"]\n"
                + "    _exp = _json.loads(_tc[\"output\"].strip())\n"
                + "    _got = _fn(*_args)\n"
                + "    if _got != _exp:\n"
                + "        if isinstance(_got, float) and isinstance(_exp, (int, float)) and _math.isclose(_got, _exp, rel_tol=1e-5, abs_tol=1e-5):\n"
                + "            continue\n"
                + "        if isinstance(_got, tuple) and list(_got) == _exp:\n"
                + "            continue\n"
                + "        print(f\"FAIL:wa_test_{_i}\"); raise SystemExit(1)\n"
                + "print(f\"OK:{len(_tests)}\")\n"
            )
            runner_path.write_text(harness_code, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(runner_path)],
                    text=True, capture_output=True,
                    timeout=min(25.0, per_test_timeout * len(tests) + 2.0),
                )
            except subprocess.TimeoutExpired:
                return False, "tle_functional"
            if proc.returncode == 0 and proc.stdout.strip().startswith("OK:"):
                return True, proc.stdout.strip()
            msg = (proc.stdout.strip() or proc.stderr.strip())[-120:]
            return False, msg or ("rc_" + str(proc.returncode))


def grade_hefix_problem(item: Dict[str, Any], code: str) -> Tuple[bool, str]:
    if not code.strip():
        return False, "empty_code"
    with tempfile.TemporaryDirectory(prefix="hefix_eval_") as td:
        runner_path = Path(td) / "test_fix.py"
        # Include helper imports/setup if the generated block omitted declaration headers
        prefix = "from typing import *\nimport math, collections, heapq, bisect, itertools, functools, re\n"
        if item.get("import"):
            prefix += item["import"] + "\n"
        if item.get("test_setup"):
            prefix += item["test_setup"] + "\n"
        full_src = prefix + "\n" + code + "\n\n" + item["test"] + "\n\ncheck(" + item["entry_point"] + ")\nprint(\"OK\")\n"
        runner_path.write_text(full_src, encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, str(runner_path)], text=True, capture_output=True, timeout=10.0)
        except subprocess.TimeoutExpired:
            return False, "tle_hefix"
        if proc.returncode == 0 and "OK" in proc.stdout:
            return True, "passed"
        msg = (proc.stderr.strip() or proc.stdout.strip())[-140:]
        return False, msg or ("rc_" + str(proc.returncode))


def build_lcb_prompt(item: Dict[str, Any]) -> str:
    starter = (item.get("starter_code") or "").strip()
    q = item["question_content"].strip()
    if starter:
        return (
            "Solve the following competitive programming problem in Python 3.\n"
            "Use the provided starter code signature. Return your final solution inside a single ```python code block.\n\n"
            + q
            + "\n\nStarter code:\n```python\n" + starter + "\n```"
        )
    return (
        "Solve the following competitive programming problem in Python 3.\n"
        "Read from standard input and write to standard output. Return your final solution inside a single ```python code block.\n\n"
        + q
    )


def build_hefix_prompt(item: Dict[str, Any]) -> str:
    return (
        "Fix the bug in the following Python function. Return ONLY the complete fixed function (including its signature and any required imports) inside a single ```python code block.\n\n"
        "Buggy code:\n```python\n"
        + item["declaration"] + item["buggy_solution"]
        + "\n```\n\nExpected behavior:\n" + item.get("docstring", "")
    )


def select_problems() -> List[Dict[str, Any]]:
    by_diff = {"medium": [], "hard": []}
    with open(LCB_PATH, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            df = d.get("difficulty", "")
            if df in by_diff:
                by_diff[df].append(d)
    probs = []
    for df, take in [("medium", 6), ("hard", 6)]:
        arr = sorted(by_diff[df], key=lambda x: x["question_id"])[:take]
        for item in arr:
            probs.append({
                "suite": "lcb_" + df,
                "id": "lcb_" + df + "_" + str(item["question_id"]),
                "prompt": build_lcb_prompt(item),
                "raw": item,
            })
    hefix_all = json.loads(HEFIX_PATH.read_text(encoding="utf-8"))[:8]
    for item in hefix_all:
        probs.append({
            "suite": "hefix",
            "id": "hefix_" + item["task_id"].replace("/", "_"),
            "prompt": build_hefix_prompt(item),
            "raw": item,
        })
    return probs


def run_arm(name: str, backend: str, srv_args: List[str], probs: List[Dict[str, Any]], max_tokens: int) -> Dict[str, Any]:
    print("\n=== Step 1B Arm:", name, "(", backend, ") n=", len(probs), "max_tokens=", max_tokens, "===", flush=True)
    log_path = REPO_ROOT / "runs/phase1/logs_step1b" / (name + ".log")
    srv = start_server(backend, srv_args, log_path, port=18080, wait_timeout=360)
    results = []
    counts = {"lcb_medium": [0, 0], "lcb_hard": [0, 0], "hefix": [0, 0]}
    tgs = []
    truncs = 0
    try:
        for p in probs:
            res = srv.chat(
                [{"role": "user", "content": p["prompt"]}],
                max_tokens=max_tokens,
                temperature=0.0,
                seed=42,
                timeout_s=600,
            )
            msg = res["choices"][0]["message"]
            txt = msg.get("content") or ""
            fr = res["choices"][0].get("finish_reason")
            tim = res.get("timings", {})
            pred_n = tim.get("predicted_n", 0) or 0
            tg = tim.get("predicted_per_second", 0.0) or 0.0
            dn = tim.get("draft_n", 0) or 0
            da = tim.get("draft_n_accepted", 0) or 0
            if fr == "length" or pred_n >= max_tokens:
                truncs += 1
            code = extract_python_code(txt)
            if p["suite"].startswith("lcb_"):
                ok, detail = grade_lcb_problem(p["raw"], code)
            else:
                ok, detail = grade_hefix_problem(p["raw"], code)
            counts[p["suite"]][1] += 1
            if ok:
                counts[p["suite"]][0] += 1
            tgs.append(tg)
            results.append({
                "id": p["id"],
                "suite": p["suite"],
                "passed": ok,
                "detail": detail,
                "finish_reason": fr,
                "pred_n": pred_n,
                "tg_tps": round(tg, 2),
                "draft_n": dn,
                "draft_accepted": da,
                "wall_s": res.get("_wall_s"),
            })
            st = "PASS" if ok else ("FAIL(" + detail[:40] + ")")
            print("  ", p["id"].ljust(26), st.ljust(48), "tok=", str(pred_n).rjust(4), "tg=", str(round(tg, 1)).rjust(5), flush=True)
    finally:
        srv.stop()

    tot_pass = sum(v[0] for v in counts.values())
    tot_n = sum(v[1] for v in counts.values())
    summary = {
        "name": name,
        "backend": backend,
        "args": srv_args,
        "total_passed": tot_pass,
        "total_n": tot_n,
        "by_suite": {k: {"passed": v[0], "total": v[1]} for k, v in counts.items()},
        "truncated_count": truncs,
        "mean_tg_tps": round(sum(tgs) / max(len(tgs), 1), 2),
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_rss_gib": round(srv.peak_rss_gib, 2),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
        "problems": results,
    }
    print("  TOTAL:", tot_pass, "/", tot_n,
          "med=", counts["lcb_medium"][0], "/", counts["lcb_medium"][1],
          "hard=", counts["lcb_hard"][0], "/", counts["lcb_hard"][1],
          "hefix=", counts["hefix"][0], "/", counts["hefix"][1],
          "trunc=", truncs, "mean_tg=", summary["mean_tg_tps"],
          "vram=", summary["peak_vram_mib"], "swap_d=", summary["peak_swap_delta_mib"], flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vk-mtp-dmax", type=int, default=0)
    ap.add_argument("--vk-mtp-ctx", type=int, default=16384)
    ap.add_argument("--vk-mtp-extra", nargs="*", default=[])
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "runs/phase1/step1b_hard_quality_gate.json")
    args = ap.parse_args()

    probs = select_problems()
    hip_args = [
        "-m", MODEL_MXFP4, "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-t", "16",
        "-ngl", "999", "-ncmoe", "999", "--moe-cache-mib", "16384", "--moe-cache-cpu-share", "0.95",
        "-fa", "on", "-b", "512", "-ub", "512",
    ]
    vk_args = [
        "-m", MODEL_IQ2, "--device", "Vulkan1", "-ngl", "999",
        "-c", str(args.vk_mtp_ctx), "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja",
        "-fa", "on", "-b", "512", "-ub", "512",
    ]
    vk_label = "iq2xxs_vk_nomtp"
    if args.vk_mtp_dmax > 0:
        vk_args += ["-md", MTP_MXFP4, "-ngld", "999"] + args.vk_mtp_extra + [
            "--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.vk_mtp_dmax), "--spec-draft-p-min", "0.0"
        ]
        vk_label = "iq2xxs_vk_mtp_d" + str(args.vk_mtp_dmax)

    out = {
        "mxfp4_hip_d2": run_arm("mxfp4_hip_d2", "hip", hip_args, probs, args.max_tokens),
        vk_label: run_arm(vk_label, "vk", vk_args, probs, args.max_tokens),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2))
    print("\nWrote", args.out_json, flush=True)


if __name__ == "__main__":
    main()
