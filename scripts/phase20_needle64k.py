#!/usr/bin/env python3
"""Phase 20 Track 20B: 64K Needle-in-a-Haystack retrieval test (5 depths: 8K, 24K, 40K, 56K, 62K)."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

sys.dont_write_bytecode = True

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
import phase20_step0_diag as d0  # noqa: E402


def tokenize_str(base_url: str, s: str) -> int:
    req = urllib.request.Request(
        f"{base_url}/tokenize",
        data=json.dumps({"content": s}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return len(json.loads(r.read().decode("utf-8"))["tokens"])


def build_needle_prompt(base_url: str, target_total: int, needle_pos: int, key: str) -> Tuple[List[Dict], int, int]:
    unit = (
        "Archival record [#{i:04d}]: Telemetry nodes verify burst DRAM timing, queue depth, "
        "and bank-group refresh intervals across eight memory channels during steady-state scanning.\n"
    )
    needle = f"\nIMPORTANT ARCHIVAL FACT: The secret verification passkey for Vault Alpha is {key}. Remember this exact 6-digit passkey.\n\n"
    header = "Read the archival log below carefully and answer the final question using ONLY the exact passkey found in the log.\n\n"
    footer = "\nQuestion: What is the exact 6-digit secret verification passkey for Vault Alpha? Reply with only the 6 digits."

    # Calibrate tokens per unit
    t_probe = tokenize_str(base_url, "".join(unit.format(i=i) for i in range(10)))
    t_unit = max(1.0, t_probe / 10.0)
    t_overhead = tokenize_str(base_url, header + needle + footer) + 20  # +20 chat template margin
    n_total_units = max(10, int(round((target_total - t_overhead) / t_unit)))
    n_before = max(0, min(n_total_units, int(round(needle_pos / t_unit))))
    n_after = max(0, n_total_units - n_before)

    before = "".join(unit.format(i=i) for i in range(n_before))
    after = "".join(unit.format(i=n_before + i) for i in range(n_after))
    content = header + before + needle + after + footer
    total_tok = tokenize_str(base_url, content)
    actual_needle_tok = tokenize_str(base_url, header + before)
    return [{"role": "user", "content": content}], total_tok, actual_needle_tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--total-tokens", type=int, default=62500)
    args = ap.parse_args()

    d0.BIN_DIR = Path(args.bin_dir)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".server.log")

    cases = [
        (8192,  "482913"),
        (24576, "739204"),
        (40960, "195847"),
        (56320, "624189"),
        (61952, "907352"),
    ]
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    results: Dict = {"bin_dir": args.bin_dir, "total_target_tokens": args.total_tokens, "cases": []}
    srv = d0.TrackedServer([], log_path, abort_vram_mib=32300.0)
    try:
        srv.chat([{"role": "user", "content": "Say OK."}], 4, 0.0, 42, extra, 120)
        for depth, key in cases:
            msgs, tot_tok, n_pos = build_needle_prompt(srv.base_url, args.total_tokens, depth, key)
            t0 = time.monotonic()
            r = srv.chat(msgs, 64, 0.0, 42, {**extra, "id_slot": 0, "cache_prompt": False}, 360)
            wall_s = time.monotonic() - t0
            ans = (r["choices"][0]["message"].get("content") or "").strip()
            ok = key in ans
            tim = r.get("timings", {}) or {}
            rec = {
                "target_depth": depth,
                "actual_needle_pos": n_pos,
                "total_tokens": tot_tok,
                "prompt_n": tim.get("prompt_n"),
                "key": key,
                "answer": ans[:120],
                "passed": ok,
                "pp_tps": round(float(tim.get("prompt_per_second", 0.0) or 0.0), 2),
                "tg_tps": round(float(tim.get("predicted_per_second", 0.0) or 0.0), 2),
                "wall_s": round(wall_s, 2),
            }
            results["cases"].append(rec)
            print(f"  [needle depth={depth} actual={n_pos}/{tot_tok}] pass={ok} key={key} ans={ans!r} pp={rec['pp_tps']}t/s wall={rec['wall_s']}s", flush=True)
    finally:
        srv.stop()
    results["telemetry"] = srv.telemetry()
    results["passed_count"] = sum(1 for c in results["cases"] if c["passed"])
    results["total_count"] = len(results["cases"])
    results["all_passed"] = results["passed_count"] == results["total_count"]
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"NEEDLE RESULT: {results['passed_count']}/{results['total_count']} | tel={results['telemetry']}", flush=True)
    if not results["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
