#!/usr/bin/env python3
"""Phase 21 Track 21D & 21E verification script.

Track 21D (3-turn canonical assistant tool-call replay cache):
  - Turn 1: ~6.7K system+tools prompt + user request -> assistant emits read_file tool_calls
  - Turn 2: exact Turn 1 tool_calls + ~1.5K-token read_file result -> server builds post-Turn-2 checkpoint
  - Turn 3: replay history with Turn 1 tool_calls.arguments perturbed:
      * exact           (control: retains Turn 2)
      * reverse_pretty  (must retain Turn 2 with 21D ON, bust with 21D OFF)
      * reverse_spaced  (must retain Turn 2 with 21D ON, bust with 21D OFF)
      * compact         (must retain Turn 2 with 21D ON, bust with 21D OFF)
      * semantic_change (NEGATIVE TEST: limit+1 MUST bust even with 21D ON!)
  - Also tests stream=True Turn 1 -> Turn 3 canonical hit.

Track 21E (post-load system-prompt pre-warming):
  - Cold start -> unwarmed Turn-1 TTFT & cache_n
  - Cold start -> scripts/phase21_prewarm_hermes.py -> pre-warmed Turn-1 TTFT & cache_n

Public-safe: zero hardcoded IPs, personal paths, private repo names, or secrets.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import phase21_spec_hermes_bench as b21  # noqa: E402


def parse_sse_chat(port: int, payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
    """Send streaming /v1/chat/completions and reassemble assistant message + tool_calls."""
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_map: dict[int, dict[str, Any]] = {}
    timings: dict[str, Any] = {}
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("timings"):
                timings = obj["timings"]
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    content_parts.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    slot = tc_map.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
    wall_s = time.monotonic() - t0
    return {
        "wall_s": round(wall_s, 3),
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": [tc_map[k] for k in sorted(tc_map)],
        "timings": timings,
    }


def run_3turn_canonical(port: int, stream_t1: bool = False) -> dict[str, Any]:
    t1_msgs = [
        {"role": "system", "content": b21.HERMES_SYS_LONG},
        {
            "role": "user",
            "content": (
                "Inspect `/workspace/sample-project/src/fleet_router.py` starting at offset 1 with limit 200 "
                "using the `read_file` tool. Do not answer yet."
            ),
        },
    ]
    t1_payload = {
        "model": "mistral5-nano-max",
        "messages": t1_msgs,
        "tools": b21.HERMES_TOOLS,
        "tool_choice": "auto",
        "max_tokens": 256,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if stream_t1:
        s1 = parse_sse_chat(port, t1_payload)
        t1_tcs = s1["tool_calls"]
        t1_content = s1["content"]
        t1_tim = s1["timings"]
    else:
        r1, dt1 = b21.post_chat(port, t1_payload)
        m1 = r1["choices"][0]["message"]
        t1_tcs = m1.get("tool_calls") or []
        t1_content = m1.get("content") or ""
        t1_tim = r1.get("timings") or {}

    if not t1_tcs:
        return {"skipped": True, "reason": "no tool_calls on Turn 1"}

    tc0 = t1_tcs[0]
    raw_args = tc0["function"]["arguments"]
    json.loads(raw_args)  # assert JSON

    # Turn 2: exact Turn 1 tool_call + large ~1.5K-token numbered read_file result
    big_tool_resp = json.dumps({
        "content": b21.format_hermes_numbered(b21.HERMES_PY_FILE + "\n" + b21.HERMES_GD_FILE, 1),
        "total_lines": len((b21.HERMES_PY_FILE + "\n" + b21.HERMES_GD_FILE).splitlines()),
        "truncated": False,
        "error": None,
    })
    t2_tc_exact = {
        "id": tc0.get("id", "call_t1"),
        "type": "function",
        "function": {"name": tc0["function"]["name"], "arguments": raw_args},
    }
    t2_msgs = [
        *t1_msgs,
        {"role": "assistant", "content": t1_content, "tool_calls": [t2_tc_exact]},
        {"role": "tool", "tool_call_id": t2_tc_exact["id"], "content": big_tool_resp},
    ]
    r2, dt2 = b21.post_chat(port, {
        "model": "mistral5-nano-max",
        "messages": t2_msgs,
        "tools": b21.HERMES_TOOLS,
        "max_tokens": 128,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    m2 = r2["choices"][0]["message"]
    t2_tim = r2.get("timings") or {}
    t2_total_ctx = int(t2_tim.get("prompt_n", 0)) + int(t2_tim.get("cache_n", 0)) + int(t2_tim.get("predicted_n", 0))
    t2_assistant_msg = {"role": "assistant", "content": m2.get("content") or ""}

    res: dict[str, Any] = {
        "stream_t1": stream_t1,
        "turn1_raw_args": raw_args,
        "turn1_prompt_n": int(t1_tim.get("prompt_n", 0)),
        "turn1_cache_n": int(t1_tim.get("cache_n", 0)),
        "turn2_prompt_n": int(t2_tim.get("prompt_n", 0)),
        "turn2_cache_n": int(t2_tim.get("cache_n", 0)),
        "turn2_pred_n": int(t2_tim.get("predicted_n", 0)),
        "turn2_total_ctx": t2_total_ctx,
        "turn2_prompt_ms": round(float(t2_tim.get("prompt_ms", 0.0)), 2),
        "perturbations": {},
    }

    for mode in ("exact", "reverse_pretty", "reverse_spaced", "compact", "semantic_change"):
        p_args = b21.perturb_json_args(raw_args, mode)
        t3_tc = {
            "id": t2_tc_exact["id"],
            "type": "function",
            "function": {"name": tc0["function"]["name"], "arguments": p_args},
        }
        t3_msgs = [
            *t1_msgs,
            {"role": "assistant", "content": t1_content, "tool_calls": [t3_tc]},
            {"role": "tool", "tool_call_id": t3_tc["id"], "content": big_tool_resp},
            t2_assistant_msg,
            {"role": "user", "content": "In one sentence, what is the main class in fleet_router.py?"},
        ]
        r3, dt3 = b21.post_chat(port, {
            "model": "mistral5-nano-max",
            "messages": t3_msgs,
            "tools": b21.HERMES_TOOLS,
            "max_tokens": 32,
            "temperature": 0.0,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        t3_tim = r3.get("timings") or {}
        cache_n = int(t3_tim.get("cache_n", 0))
        prompt_n = int(t3_tim.get("prompt_n", 0))
        prompt_ms = round(float(t3_tim.get("prompt_ms", 0.0)), 2)
        ret_pct = round(100.0 * cache_n / t2_total_ctx, 2) if t2_total_ctx > 0 else 0.0
        res["perturbations"][mode] = {
            "args_differ": p_args != raw_args,
            "cache_n": cache_n,
            "prompt_n": prompt_n,
            "prompt_ms": prompt_ms,
            "wall_s": round(dt3, 3),
            "turn2_retention_pct": ret_pct,
        }
    return res


def run_track21d(bin_dir: Path, model: str, port: int, out_path: Path) -> None:
    out_data: dict[str, Any] = {}
    for label, env_extra in [
        ("21d_on", {}),
        ("21d_off", {"LLAMA_SERVER_DISABLE_CANONICAL_MSG_CACHE": "1"}),
    ]:
        b21.wait_gpu_idle()
        proc = b21.start_llama_server(
            bin_dir=bin_dir,
            model_path=model,
            port=port,
            ctx=98304,
            np_slots=1,
            spec_args=b21.SPEC_PRESETS["mod_nm12_m3"],
            reasoning_budget=4096,
            env_extra=env_extra,
            log_path=out_path.parent / f"server_{label}.log",
        )
        mon = b21.VramMonitor(proc.pid)
        mon.start()
        try:
            nonstream = run_3turn_canonical(port, stream_t1=False)
            stream = run_3turn_canonical(port, stream_t1=True)
        finally:
            b21.stop_llama_server(proc)
            tel = mon.stop()
            b21.wait_gpu_idle()
        out_data[label] = {"nonstream": nonstream, "stream": stream, "telemetry": tel}
        print(f"[21D {label}] nonstream t2_ctx={nonstream.get('turn2_total_ctx')}:", flush=True)
        for m, v in nonstream.get("perturbations", {}).items():
            print(f"  {m:16s} cache_n={v['cache_n']:5d} prompt_n={v['prompt_n']:4d} ret={v['turn2_retention_pct']:6.2f}% ms={v['prompt_ms']:7.2f}", flush=True)
        print(f"[21D {label}] stream t2_ctx={stream.get('turn2_total_ctx')}:", flush=True)
        for m, v in stream.get("perturbations", {}).items():
            print(f"  {m:16s} cache_n={v['cache_n']:5d} prompt_n={v['prompt_n']:4d} ret={v['turn2_retention_pct']:6.2f}% ms={v['prompt_ms']:7.2f}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_data, indent=2) + "\n", encoding="utf-8")
    print(f"[21D] Saved {out_path}", flush=True)


def run_track21e(bin_dir: Path, model: str, port: int, out_path: Path) -> None:
    turn1_payload = {
        "model": "mistral5-nano-max",
        "messages": [
            {"role": "system", "content": b21.HERMES_SYS_LONG},
            {"role": "user", "content": "Inspect `/workspace/sample-project/src/fleet_router.py` with read_file."},
        ],
        "tools": b21.HERMES_TOOLS,
        "max_tokens": 64,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    # Leg 1: cold start, unwarmed
    b21.wait_gpu_idle()
    proc = b21.start_llama_server(
        bin_dir=bin_dir, model_path=model, port=port, ctx=98304, np_slots=1,
        spec_args=b21.SPEC_PRESETS["mod_nm12_m3"], reasoning_budget=4096,
        env_extra={}, log_path=out_path.parent / "server_21e_unwarmed.log",
    )
    try:
        r_un, dt_un = b21.post_chat(port, turn1_payload)
        t_un = r_un.get("timings") or {}
    finally:
        b21.stop_llama_server(proc)
        b21.wait_gpu_idle()

    # Leg 2: cold start, pre-warmed via phase21_prewarm_hermes.py
    proc = b21.start_llama_server(
        bin_dir=bin_dir, model_path=model, port=port, ctx=98304, np_slots=1,
        spec_args=b21.SPEC_PRESETS["mod_nm12_m3"], reasoning_budget=4096,
        env_extra={}, log_path=out_path.parent / "server_21e_warmed.log",
    )
    try:
        pw_out = subprocess.check_output(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/phase21_prewarm_hermes.py"),
                "--base-url", f"http://127.0.0.1:{port}/v1",
                "--model", "mistral5-nano-max",
            ],
            text=True,
        ).strip()
        pw = json.loads(pw_out)
        r_w, dt_w = b21.post_chat(port, turn1_payload)
        t_w = r_w.get("timings") or {}
    finally:
        b21.stop_llama_server(proc)
        b21.wait_gpu_idle()

    total_p = int(t_un.get("prompt_n", 0))
    res = {
        "unwarmed": {
            "prompt_n": total_p,
            "cache_n": int(t_un.get("cache_n", 0)),
            "prompt_ms": round(float(t_un.get("prompt_ms", 0.0)), 2),
            "wall_s": round(dt_un, 3),
        },
        "prewarm_call": pw,
        "prewarmed": {
            "prompt_n": int(t_w.get("prompt_n", 0)),
            "cache_n": int(t_w.get("cache_n", 0)),
            "cache_hit_pct": round(100.0 * int(t_w.get("cache_n", 0)) / total_p, 2) if total_p > 0 else 0.0,
            "prompt_ms": round(float(t_w.get("prompt_ms", 0.0)), 2),
            "wall_s": round(dt_w, 3),
        },
        "ttft_speedup_x": round(float(t_un.get("prompt_ms", 0.0)) / max(1.0, float(t_w.get("prompt_ms", 1.0))), 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("[21E]", json.dumps(res, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["21d", "21e"])
    ap.add_argument("--bin-dir", required=True, type=Path)
    ap.add_argument("--model", default=b21.DEFAULT_MODEL)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.mode == "21d":
        run_track21d(args.bin_dir, args.model, args.port, args.out)
    else:
        run_track21e(args.bin_dir, args.model, args.port, args.out)


if __name__ == "__main__":
    main()
