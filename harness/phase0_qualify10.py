#!/usr/bin/env python3
"""Phase 0 Gate 4: Automated 10-task coding/math/JSON quality & speed gate.

Compares Regime A (MXFP4 on ROCm HIP) vs Regime B (UD-IQ2_XXS 100% VRAM on Vulkan1)
using strictly automated Python/regex/JSON/unit-test verification at temperature=0.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from phase0_common import REPO_ROOT, start_server


def extract_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    return m[-1] if m else text


def extract_json(text: str):
    text = text.strip()
    m = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.S | re.I)
    cand = m[-1].strip() if m else text
    try:
        return json.loads(cand)
    except Exception:
        s = cand.find("{")
        e = cand.rfind("}")
        if s != -1 and e > s:
            return json.loads(cand[s : e + 1])
        raise


def exec_and_test(text: str, test_code: str) -> bool:
    code = extract_code(text)
    ns = {}
    exec(code, ns, ns)
    exec(test_code, ns, ns)
    return True


def check_int_answer(text: str, expected: int) -> bool:
    nums = [int(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*", text)]
    return bool(nums) and nums[-1] == expected


TASKS = [
    {
        "id": "t01_merge_intervals",
        "prompt": "Write a Python function `merge_intervals(intervals)` that merges overlapping closed `[start, end]` intervals and returns them sorted. Return only a ```python code block.",
        "check": lambda txt: exec_and_test(txt, """
assert merge_intervals([]) == []
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([[5,7],[1,2],[2,4]]) == [[1,4],[5,7]]
assert merge_intervals([[1,10],[2,3],[4,5]]) == [[1,10]]
"""),
    },
    {
        "id": "t02_lru_cache",
        "prompt": "Write a Python class `LRUCache(capacity: int)` with `get(key) -> int` (returning -1 if absent) and `put(key, value)` using O(1) operations. Return only a ```python code block.",
        "check": lambda txt: exec_and_test(txt, """
c = LRUCache(2)
c.put(1, 1); c.put(2, 2)
assert c.get(1) == 1
c.put(3, 3)
assert c.get(2) == -1
c.put(4, 4)
assert c.get(1) == -1
assert c.get(3) == 3
assert c.get(4) == 4
"""),
    },
    {
        "id": "t03_toposort",
        "prompt": "Write a Python function `topo_sort(n, edges)` where nodes are `0..n-1` and each `(u, v)` means `u` before `v`. Return a valid topological order list, or raise `ValueError` if a cycle exists. Return only a ```python code block.",
        "check": lambda txt: exec_and_test(txt, """
ord1 = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)])
assert set(ord1) == {0,1,2,3} and len(ord1) == 4
pos = {v:i for i,v in enumerate(ord1)}
for u, v in [(0,1),(0,2),(1,3),(2,3)]:
    assert pos[u] < pos[v]
try:
    topo_sort(3, [(0,1),(1,2),(2,0)])
    raise AssertionError("expected ValueError")
except ValueError:
    pass
"""),
    },
    {
        "id": "t04_binary_search_left",
        "prompt": "Write a Python function `first_ge(nums, target)` that returns the smallest index `i` in sorted list `nums` where `nums[i] >= target`, or `len(nums)` if none, in O(log n) without importing bisect. Return only a ```python code block.",
        "check": lambda txt: exec_and_test(txt, """
assert first_ge([], 5) == 0
assert first_ge([1,2,2,2,5,9], 2) == 1
assert first_ge([1,2,2,2,5,9], 3) == 4
assert first_ge([1,2,2,2,5,9], 10) == 6
assert first_ge([1,2,2,2,5,9], 0) == 0
"""),
    },
    {
        "id": "t05_bugfix_rate_limiter",
        "prompt": "Fix the bug in this sliding-window rate limiter so it allows at most `limit` calls in any window of length `window` seconds (calls strictly older than `now - window` expire): ```python\nclass RateLimiter:\n    def __init__(self, limit, window):\n        self.limit = limit; self.window = window; self.ts = []\n    def allow(self, now):\n        if len(self.ts) >= self.limit: return False\n        self.ts.append(now)\n        return True\n``` Return only the fixed ```python code block.",
        "check": lambda txt: exec_and_test(txt, """
rl = RateLimiter(2, 10)
assert rl.allow(0) is True
assert rl.allow(5) is True
assert rl.allow(6) is False
assert rl.allow(10) is False
assert rl.allow(11) is True
assert rl.allow(12) is False
assert rl.allow(16) is True
"""),
    },
    {
        "id": "t06_dijkstra",
        "prompt": "Write a Python function `shortest_distances(n, edges, src)` using Dijkstra where `edges` is a list of directed `(u, v, w)` with `w >= 0`. Return a dict `{node: dist}` for all reachable nodes. Return only a ```python code block.",
        "check": lambda txt: exec_and_test(txt, """
d = shortest_distances(5, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0)
assert d[0] == 0 and d[1] == 3 and d[2] == 1 and d[3] == 4 and 4 not in d
"""),
    },
    {
        "id": "t07_expr_eval",
        "prompt": "Write a Python function `eval_expr(s)` that evaluates arithmetic expressions containing non-negative integers, `+`, `-`, `*`, parentheses `()`, and spaces (do NOT use `eval` or `exec`). Return only a ```python code block.",
        "check": lambda txt: exec_and_test(txt, """
assert eval_expr("2 + 3 * 4") == 14
assert eval_expr("(2 + 3) * (4 - 1)") == 15
assert eval_expr("10 - 2 - 3") == 5
assert eval_expr("((1 + 2) * 3) + 4 * (5 - 2)") == 21
"""),
    },
    {
        "id": "t08_math_zeros",
        "prompt": "How many trailing zeros are in 2026! (factorial of 2026)? End your response with ONLY the integer on the last line.",
        "check": lambda txt: check_int_answer(txt, 505),
    },
    {
        "id": "t09_math_modexp",
        "prompt": "Compute (7^123) mod 1000. End your response with ONLY the integer on the last line.",
        "check": lambda txt: check_int_answer(txt, pow(7, 123, 1000)),
    },
    {
        "id": "t10_strict_json",
        "prompt": "Return ONLY a valid JSON object (no prose) with keys: \"name\" (string \"mistral5-nano\"), \"layers\" (int 72), \"moe_experts\" (int 512), \"active_experts\" (int 10), \"context_tokens\" (int 1048576), \"features\" (array of exactly 3 strings: [\"gdp\", \"dsa\", \"mxfp4\"]).",
        "check": lambda txt: (
            (lambda obj: (
                obj == {
                    "name": "mistral5-nano",
                    "layers": 72,
                    "moe_experts": 512,
                    "active_experts": 10,
                    "context_tokens": 1048576,
                    "features": ["gdp", "dsa", "mxfp4"],
                }
            ))(extract_json(txt))
        ),
    },
]


def run_suite(label: str, backend: str, srv_args: list[str], log_path: Path):
    print(f"\n=== Qualify10: {label} ({backend}) ===", flush=True)
    srv = start_server(backend, srv_args, log_path, port=18080, wait_timeout=360)
    task_results = []
    passed = 0
    tgs = []
    pps = []
    try:
        for task in TASKS:
            res = srv.chat(
                [{"role": "user", "content": task["prompt"]}],
                max_tokens=1024,
                temperature=0.0,
                seed=42,
                timeout_s=360,
            )
            txt = res["choices"][0]["message"].get("content", "") or ""
            tim = res.get("timings", {})
            ok = False
            err = None
            try:
                ok = bool(task["check"](txt))
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
            if ok:
                passed += 1
            tg = tim.get("predicted_per_second", 0.0) or 0.0
            pp = tim.get("prompt_per_second", 0.0) or 0.0
            tgs.append(tg)
            pps.append(pp)
            task_results.append({
                "id": task["id"],
                "passed": ok,
                "error": err,
                "pp_tps": round(pp, 2),
                "tg_tps": round(tg, 2),
                "pred_n": tim.get("predicted_n"),
                "draft_n": tim.get("draft_n"),
                "draft_accepted": tim.get("draft_n_accepted"),
                "wall_s": res.get("_wall_s"),
            })
            status = "PASS" if ok else f"FAIL ({err})"
            print(f"  {task["id"]:24s} {status:35s} tg={tg:6.2f} t/s", flush=True)
    finally:
        srv.stop()
    summary = {
        "label": label,
        "backend": backend,
        "args": srv_args,
        "passed": passed,
        "total": len(TASKS),
        "mean_pp_tps": round(sum(pps) / max(len(pps), 1), 2),
        "mean_tg_tps": round(sum(tgs) / max(len(tgs), 1), 2),
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_rss_gib": round(srv.peak_rss_gib, 2),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
        "tasks": task_results,
    }
    print(f"  TOTAL: {passed}/{len(TASKS)}  mean_tg={summary["mean_tg_tps"]:.2f} t/s  vram={summary["peak_vram_mib"]} MiB  rss={summary["peak_rss_gib"]} GiB  swap_d={summary["peak_swap_delta_mib"]}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fa", default="off")
    ap.add_argument("--ub", default="512")
    ap.add_argument("--vk-device", default="Vulkan1")
    ap.add_argument("--mtp-dmax", type=int, default=0)
    ap.add_argument("--mtp-pmin", type=float, default=0.0)
    ap.add_argument("--external-mtp", action="store_true")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "runs/phase0/gate4_mxfp4_vs_iq2xxs.json")
    args = ap.parse_args()

    model_mxfp4 = "/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
    mtp_mxfp4 = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
    model_iq2 = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
    log_dir = REPO_ROOT / "runs/phase0/logs_gate4"

    runs = {}
    # 1. MXFP4 HIP (no MTP)
    runs["mxfp4_hip_nomtp"] = run_suite(
        "mxfp4_hip_nomtp",
        "hip",
        [
            "-m", model_mxfp4, "-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0",
            "--load-mode", "none", "--jinja", "-t", "16",
            "-ngl", "999", "-ncmoe", "999", "--moe-cache-mib", "20480", "--moe-cache-cpu-share", "0.95",
            "-fa", args.fa, "-b", "512", "-ub", str(args.ub),
        ],
        log_dir / "mxfp4_hip_nomtp.log",
    )

    # 2. Optional MXFP4 HIP (with best MTP)
    if args.mtp_dmax > 0:
        m_args = [
            "-m", model_mxfp4, "-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0",
            "--load-mode", "none", "--jinja", "-t", "16",
            "-ngl", "999", "-ncmoe", "999", "--moe-cache-mib", "16384", "--moe-cache-cpu-share", "0.95",
            "-fa", args.fa, "-b", "512", "-ub", str(args.ub),
            "--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.mtp_dmax),
            "--spec-draft-p-min", str(args.mtp_pmin),
        ]
        if args.external_mtp:
            m_args += ["-md", mtp_mxfp4, "-ngld", "999"]
        runs[f"mxfp4_hip_mtp_d{args.mtp_dmax}"] = run_suite(
            f"mxfp4_hip_mtp_d{args.mtp_dmax}", "hip", m_args, log_dir / f"mxfp4_hip_mtp_d{args.mtp_dmax}.log"
        )

    # 3. UD-IQ2_XXS 100% VRAM on Vulkan1
    runs["iq2xxs_vk_allvram"] = run_suite(
        "iq2xxs_vk_allvram",
        "vk",
        [
            "-m", model_iq2, "--device", args.vk_device,
            "-c", "32768", "-ctk", "q8_0", "-ctv", "q8_0",
            "--load-mode", "none", "--jinja",
            "-ngl", "999", "-fa", "on", "-b", "512", "-ub", "512",
        ],
        log_dir / "iq2xxs_vk_allvram.log",
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(runs, indent=2))
    print(f"\nWrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
