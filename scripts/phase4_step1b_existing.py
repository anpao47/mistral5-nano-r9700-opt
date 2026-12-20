#!/usr/bin/env python3
"""Read-only wrapper running Phase 1 Step 1B 16K against an already-running server on 127.0.0.1:PORT.

Imports exact tasks and graders from harness/phase1_hard_quality_gate.py without modifying it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
sys.path.insert(0, str(REPO_ROOT / "harness"))
import phase1_hard_quality_gate as s1b


def chat(port: int, prompt: str, max_tokens: int, extra: dict | None = None, timeout_s: int = 600) -> dict:
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": False,
    }
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        res = json.loads(r.read().decode("utf-8"))
    res["_wall_s"] = round(time.monotonic() - t0, 3)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--label", required=True)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--extra-json", default="{}")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    extra = json.loads(args.extra_json)
    probs = s1b.select_problems()
    counts = {"lcb_medium": [0, 0], "lcb_hard": [0, 0], "hefix": [0, 0]}
    tgs = []
    truncs = 0
    results = []
    t0 = time.monotonic()
    for p in probs:
        res = chat(args.port, p["prompt"], args.max_tokens, extra=extra)
        msg = res["choices"][0]["message"]
        txt = msg.get("content") or ""
        fr = res["choices"][0].get("finish_reason")
        tim = res.get("timings", {})
        pred_n = int(tim.get("predicted_n", 0) or 0)
        tg = float(tim.get("predicted_per_second", 0.0) or 0.0)
        dn = int(tim.get("draft_n", 0) or 0)
        da = int(tim.get("draft_n_accepted", 0) or 0)
        if fr == "length" or pred_n >= args.max_tokens:
            truncs += 1
        code = s1b.extract_python_code(txt)
        if p["suite"].startswith("lcb_"):
            ok, detail = s1b.grade_lcb_problem(p["raw"], code)
        else:
            ok, detail = s1b.grade_hefix_problem(p["raw"], code)
        counts[p["suite"]][1] += 1
        if ok:
            counts[p["suite"]][0] += 1
        tgs.append(tg)
        results.append({
            "id": p["id"], "suite": p["suite"], "passed": ok, "detail": detail,
            "finish_reason": fr, "pred_n": pred_n, "tg_tps": round(tg, 2),
            "draft_n": dn, "draft_accepted": da, "wall_s": res["_wall_s"],
        })
        st = "PASS" if ok else f"FAIL({detail[:40]})"
        print(f"  [s1b:{args.label}] {p['id']:26s} {st:48s} tok={pred_n:4d} tg={tg:5.1f}", flush=True)

    tot_pass = sum(v[0] for v in counts.values())
    tot_n = sum(v[1] for v in counts.values())
    out = {
        "label": args.label,
        "suite": "step1b_16k",
        "max_tokens": args.max_tokens,
        "extra_body": extra,
        "total_passed": tot_pass,
        "total_n": tot_n,
        "by_suite": {k: {"passed": v[0], "total": v[1]} for k, v in counts.items()},
        "truncated_count": truncs,
        "mean_tg_tps": round(sum(tgs) / max(len(tgs), 1), 2),
        "total_wall_s": round(time.monotonic() - t0, 2),
        "problems": results,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"SUMMARY s1b {args.label}: {tot_pass}/{tot_n} med={counts['lcb_medium'][0]}/{counts['lcb_medium'][1]} "
          f"hard={counts['lcb_hard'][0]}/{counts['lcb_hard'][1]} hefix={counts['hefix'][0]}/{counts['hefix'][1]} "
          f"trunc={truncs} mean_tg={out['mean_tg_tps']} wall={out['total_wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
