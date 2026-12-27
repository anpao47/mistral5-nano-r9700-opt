#!/usr/bin/env python3
"""Permanent multi-turn tool-calling regression test & soak for mistral5-nano-max.

Covers the Hermes `coder` multi-turn OpenAI `tools` shape under GGUF default sampling
(top_k=0, min_p=0.005, temp=1.0, top_p=1.0) plus explicit min_p=0.5 stress probes.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Flag unexpected Japanese/CJK/katakana/middle-dot/fullwidth injection in English coding turns.
CORRUPT_RE = re.compile(r"[\u3000-\u303f\u3040-\u30ff\u4e00-\u9fff\uff00-\uffef]")

SYSTEM_PROMPT = """You are a senior software engineer working inside a local repository using function tools.
Follow these strict operating rules:
1. Always inspect the relevant documentation and source files with read_file before editing any file.
2. Stay strictly within your owned paths; do not modify files owned by sibling workers.
3. Run targeted checks (pytest, ruff, bandit) using terminal once edits are complete.
4. Keep tool arguments exact, clean ASCII filesystem paths and shell commands with no extraneous characters.
5. When calling read_file, pass the absolute path under /workspace/sample-project.
6. When calling terminal, pass a concise command and workdir=/workspace/sample-project.
7. Summarize verified facts accurately; never claim tests passed unless you actually ran them.
8. Prefer minimal, surgical changes that follow existing codebase conventions and typing.
9. Check error contracts, configuration validation, environment variable defaults, and security rules carefully.
10. When a tool returns content, use it directly in your next step rather than re-reading unchanged files.
11. Available workflows: inspect contracts first, review module config and tests, plan edits, implement, verify.
12. Always produce valid JSON objects for every tool call argument payload.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the local workspace by absolute path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path to the file."},
                    "offset": {"type": "integer", "description": "Optional 1-indexed start line."},
                    "limit": {"type": "integer", "description": "Optional max lines to read."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "skill_view",
            "description": "Load a named engineering skill playbook.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Skill identifier."},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "skills_list",
            "description": "List available engineering skills.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "Execute a shell command in the specified working directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "workdir": {"type": "string", "description": "Simple absolute working directory path."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": "Execute a short local Python snippet (may be blocked in unattended mode).",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute."},
                },
                "required": ["code"],
            },
        },
    },
]

PROMPTS = {
    "ws3_control_plane": (
        "kickoff: Implement Workstream 3 fixes S-1, S-2, S-3, S-8, and control-plane S-9/ruff-S105 "
        "with permanent negative regression tests in apps/control-plane. | context: "
        "Repository: /workspace/sample-project (branch: feat/production-wiring-and-ci) "
        "Read /workspace/sample-project/docs/CONTRACTS.md and Section 3 (S-1, S-2, S-3, S-8, S-9) "
        "of /workspace/sample-project/docs/PRODUCTION_WIRING_HANDOFF.md before editing. "
        "OWNED PATHS (do NOT edit files outside these — a sibling worker is concurrently editing "
        "services/voice-worker and apps/web): "
        "- apps/control-plane/src/control_plane/config.py "
        "- .env.example "
        "- apps/control-plane/src/control_plane/api/sessions.py "
        "- apps/control-plane/tests/test_config_security.py "
        "First inspect docs/CONTRACTS.md and check `git status --short --branch`."
    ),
    "track2a_voice_worker": (
        "kickoff: Implement Track 2A end-to-end live voice turn loop in services/voice-worker "
        "with comprehensive mocked integration tests. | context: "
        "Repository: /workspace/sample-project (branch: feat/production-wiring-and-ci) "
        "Read /workspace/sample-project/docs/CONTRACTS.md and Section 4 Track 2A of "
        "/workspace/sample-project/docs/PRODUCTION_WIRING_HANDOFF.md before editing. "
        "OWNED PATHS (do NOT edit files outside services/voice-worker/): "
        "- services/voice-worker/src/voice_worker/config.py "
        "- services/voice-worker/src/voice_worker/voice/turn_loop.py (new module) "
        "- services/voice-worker/tests/test_turn_loop.py (new test file) "
        "First inspect docs/CONTRACTS.md and services/voice-worker/src/voice_worker/config.py."
    ),
}

MOCK_TOOL_RESULTS = {
    "read_file": {
        "content": (
            "# CONTRACTS\n"
            "## S-1 Auth Token Validation\nReject empty or placeholder signing secrets in production.\n"
            "## S-2 CORS Allowlist\nNever allow wildcard origins when credentials are enabled.\n"
            "## S-3 Rate Limit\nEnforce per-session token bucket limits across API endpoints.\n"
            "## Track 2A Voice Turn Loop\nStream audio frames -> VAD -> STT -> LLM -> TTS with barge-in cancellation.\n"
        ),
        "total_lines": 8,
        "truncated": False,
        "error": None,
    },
    "terminal": {
        "output": "## feat/production-wiring-and-ci\n M apps/control-plane/src/control_plane/config.py\n",
        "exit_code": 0,
        "error": None,
    },
    "skill_view": {
        "success": True,
        "name": "test-driven-development",
        "summary": "Write failing negative regression tests first, then implement minimal fixes.",
    },
    "skills_list": {
        "success": True,
        "skills": [{"name": "test-driven-development", "description": "TDD workflow"}],
    },
    "execute_code": {
        "status": "error",
        "error": "BLOCKED: unattended background delegation.",
    },
}


def load_api_key(key_file: str | None) -> str | None:
    if key_file:
        p = Path(key_file)
        if p.is_file():
            val = p.read_text(encoding="utf-8").strip()
            if val:
                return val
    for env_name in ("OPENAI_API_KEY", "LITELLM_MASTER_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    return None


def post_chat(base_url: str, api_key: str | None, payload: dict[str, Any], timeout_s: float = 180.0) -> tuple[dict[str, Any], float]:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read()
    dt = time.monotonic() - t0
    return json.loads(raw), dt


def inspect_message(msg: dict[str, Any]) -> dict[str, Any]:
    rc = msg.get("reasoning_content") or ""
    ct = msg.get("content") or ""
    tcs = msg.get("tool_calls") or []
    issues: list[str] = []
    corrupt_chars: list[str] = []

    def check_text(label: str, text: str) -> None:
        m = CORRUPT_RE.findall(text)
        if m:
            corrupt_chars.extend(m)
            issues.append(f"corrupt_non_ascii_in_{label}:{len(m)}:{''.join(m[:12])!r}")

    check_text("reasoning", rc)
    check_text("content", ct)

    parsed_calls: list[dict[str, Any]] = []
    for idx, tc in enumerate(tcs):
        fn = tc.get("function") or {}
        name = fn.get("name") or ""
        args_str = fn.get("arguments") or ""
        check_text(f"tool_name[{idx}]", name)
        check_text(f"tool_args[{idx}]", args_str)
        try:
            args_obj = json.loads(args_str) if args_str else {}
            if not isinstance(args_obj, dict):
                issues.append(f"tool_args_not_object[{idx}]")
                args_obj = {}
        except json.JSONDecodeError as exc:
            issues.append(f"tool_args_invalid_json[{idx}]:{exc}")
            args_obj = {}
        parsed_calls.append({"name": name, "args": args_obj, "raw_args": args_str})

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "corrupt_count": len(corrupt_chars),
        "len_rc": len(rc),
        "len_ct": len(ct),
        "n_tool_calls": len(tcs),
        "parsed_calls": parsed_calls,
        "rc_head": rc[:120],
        "ct_head": ct[:120],
    }


def run_multiturn_case(
    base_url: str,
    api_key: str | None,
    model: str,
    case_name: str,
    extra_sampling: dict[str, Any],
    max_tokens: int = 1024,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": PROMPTS[case_name]},
    ]
    payload1: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
        "max_tokens": max_tokens,
    }
    payload1.update(extra_sampling)
    resp1, dt1 = post_chat(base_url, api_key, payload1, timeout_s=timeout_s)
    msg1 = resp1["choices"][0]["message"]
    chk1 = inspect_message(msg1)

    # Prepare Turn 2 continuation with tool responses (or follow-up read prompt).
    messages.append({
        "role": "assistant",
        "content": msg1.get("content"),
        "tool_calls": msg1.get("tool_calls") or None,
    })
    if msg1.get("tool_calls"):
        for tc in msg1["tool_calls"]:
            fn_name = (tc.get("function") or {}).get("name") or "read_file"
            mock_res = MOCK_TOOL_RESULTS.get(fn_name, {"error": f"unknown tool {fn_name}"})
            messages.append({
                "role": "tool",
                "tool_call_id": tc.get("id") or "call_0",
                "name": fn_name,
                "content": json.dumps(mock_res),
            })
    else:
        messages.append({
            "role": "user",
            "content": "Please call read_file on /workspace/sample-project/docs/CONTRACTS.md now.",
        })

    payload2: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
        "max_tokens": max_tokens,
    }
    payload2.update(extra_sampling)
    resp2, dt2 = post_chat(base_url, api_key, payload2, timeout_s=timeout_s)
    msg2 = resp2["choices"][0]["message"]
    chk2 = inspect_message(msg2)

    usage1 = resp1.get("usage") or {}
    usage2 = resp2.get("usage") or {}
    fr1 = resp1["choices"][0].get("finish_reason")
    fr2 = resp2["choices"][0].get("finish_reason")
    return {
        "case": case_name,
        "sampling": extra_sampling or "gguf_default",
        "ok": chk1["ok"] and chk2["ok"],
        "turn1_ok": chk1["ok"],
        "turn2_ok": chk2["ok"],
        "turn1_finish": fr1,
        "turn2_finish": fr2,
        "turn1_issues": chk1["issues"],
        "turn2_issues": chk2["issues"],
        "turn1_corrupt": chk1["corrupt_count"],
        "turn2_corrupt": chk2["corrupt_count"],
        "turn1_tools": [c["name"] for c in chk1["parsed_calls"]],
        "turn2_tools": [c["name"] for c in chk2["parsed_calls"]],
        "turn1_s": round(dt1, 2),
        "turn2_s": round(dt2, 2),
        "turn1_out_toks": usage1.get("completion_tokens", 0),
        "turn2_out_toks": usage2.get("completion_tokens", 0),
        "turn1_rc_head": chk1["rc_head"],
        "turn1_ct_head": chk1["ct_head"],
        "turn2_rc_head": chk2["rc_head"],
    }


def run_stress_probe(
    base_url: str,
    api_key: str | None,
    model: str,
    name: str,
    prompt: str,
    extra_sampling: dict[str, Any],
    max_tokens: int = 192,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    payload.update(extra_sampling)
    resp, dt = post_chat(base_url, api_key, payload, timeout_s=timeout_s)
    msg = resp["choices"][0]["message"]
    chk = inspect_message(msg)
    return {
        "case": name,
        "sampling": extra_sampling or "gguf_default",
        "ok": chk["ok"],
        "issues": chk["issues"],
        "corrupt_count": chk["corrupt_count"],
        "elapsed_s": round(dt, 2),
        "out_toks": (resp.get("usage") or {}).get("completion_tokens", 0),
        "rc_head": chk["rc_head"],
        "ct_head": chk["ct_head"],
    }


def poll_disiri_mem() -> dict[str, Any] | None:
    script = r"""
import glob, os, subprocess
vram_mib = None
for p in sorted(glob.glob('/sys/class/drm/card*/device/mem_info_vram_used')):
    try:
        v = int(open(p).read().strip()) / (1024 * 1024)
        if vram_mib is None or v > vram_mib:
            vram_mib = v
    except Exception:
        pass
vmswap_mib = 0.0
rss_mib = 0.0
found_llama = False
try:
    cg = subprocess.check_output(['systemctl', '--user', 'show', '-p', 'ControlGroup', '--value', 'fleet-inference.service'], text=True).strip()
    if cg:
        procs_path = '/sys/fs/cgroup' + cg + '/cgroup.procs'
        if os.path.exists(procs_path):
            for pid in open(procs_path).read().split():
                try:
                    comm = open(f'/proc/{pid}/comm').read().strip()
                    if 'llama-server' in comm:
                        found_llama = True
                        for line in open(f'/proc/{pid}/status'):
                            if line.startswith('VmSwap:'):
                                vmswap_mib += int(line.split()[1]) / 1024.0
                            elif line.startswith('VmRSS:'):
                                rss_mib += int(line.split()[1]) / 1024.0
                except Exception:
                    pass
except Exception:
    pass
print(f'{vram_mib or 0.0:.1f},{vmswap_mib:.1f},{rss_mib:.1f},{int(found_llama)}')
"""
    try:
        out = subprocess.check_output(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "disiri", "python3", "-"],
            input=script,
            text=True,
            timeout=15,
        ).strip()
        vram, vmswap, rss, found = out.split(",")
        return {
            "vram_mib": float(vram),
            "proc_vmswap_mib": float(vmswap),
            "proc_rss_mib": float(rss),
            "llama_loaded": bool(int(found)),
        }
    except Exception as exc:
        return {"error": str(exc)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18089/v1")
    ap.add_argument("--model", default="mistral5-nano-max")
    ap.add_argument("--api-key-file", default=None)
    ap.add_argument("--no-auth", action="store_true")
    ap.add_argument("--mode", choices=["single", "soak"], default="single")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--duration-s", type=int, default=600)
    ap.add_argument("--poll-disiri", action="store_true")
    ap.add_argument("--vram-ceil-mib", type=float, default=32300.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    api_key = None if args.no_auth else load_api_key(args.api_key_file)
    report: dict[str, Any] = {
        "base_url": args.base_url,
        "model": args.model,
        "mode": args.mode,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": [],
        "mem_samples": [],
        "errors": 0,
        "corrupt_failures": 0,
        "passed": False,
    }

    if args.mode == "single":
        cases = ["ws3_control_plane", "track2a_voice_worker"]
        for i in range(args.runs):
            cname = cases[i % len(cases)]
            try:
                res = run_multiturn_case(args.base_url, api_key, args.model, cname, {}, max_tokens=1024)
                res["idx"] = i + 1
                report["results"].append(res)
                if not res["ok"]:
                    report["corrupt_failures"] += 1
                print(
                    f"[{i+1:02d}/{args.runs:02d}] {cname} ok={res['ok']} "
                    f"t1_ok={res['turn1_ok']} t2_ok={res['turn2_ok']} "
                    f"t1_tools={res['turn1_tools']} t2_tools={res['turn2_tools']} "
                    f"({res['turn1_s']}s/{res['turn2_s']}s) "
                    f"issues={res['turn1_issues'] + res['turn2_issues']}",
                    flush=True,
                )
            except Exception as exc:
                report["errors"] += 1
                report["results"].append({"idx": i + 1, "case": cname, "ok": False, "error": str(exc)})
                print(f"[{i+1:02d}/{args.runs:02d}] {cname} ERROR: {exc}", flush=True)
        report["passed"] = (report["errors"] == 0 and report["corrupt_failures"] == 0 and len(report["results"]) == args.runs)
    else:
        t_start = time.monotonic()
        wave = 0
        last_poll = 0.0
        peak_vram = 0.0
        max_vmswap = 0.0
        stress_prompt = "Inspect /workspace/sample-project/docs/CONTRACTS.md and list the exact file paths and commands to run pytest, ruff, and bandit."
        greedy_prompt = "Return ONLY valid JSON describing an HTTP circuit breaker config with keys failure_threshold, recovery_timeout_s, half_open_max_calls, and fallback_status."

        while time.monotonic() - t_start < args.duration_s:
            wave += 1
            elapsed = time.monotonic() - t_start
            if args.poll_disiri and (elapsed - last_poll >= 20.0 or wave == 1):
                ms = poll_disiri_mem()
                if ms:
                    ms["elapsed_s"] = round(elapsed, 1)
                    report["mem_samples"].append(ms)
                    if "vram_mib" in ms:
                        peak_vram = max(peak_vram, ms["vram_mib"])
                        max_vmswap = max(max_vmswap, ms["proc_vmswap_mib"])
                        print(f"[mem t={elapsed:5.1f}s] vram={ms['vram_mib']:.1f} MiB vmswap={ms['proc_vmswap_mib']:.1f} MiB rss={ms['proc_rss_mib']:.1f} MiB", flush=True)
                last_poll = elapsed

            try:
                if wave % 3 == 1:
                    # c=1 multi-turn Hermes tool-calling under GGUF default sampling
                    cname = "ws3_control_plane" if (wave // 3) % 2 == 0 else "track2a_voice_worker"
                    r = run_multiturn_case(args.base_url, api_key, args.model, cname, {}, max_tokens=768)
                    r["wave"] = wave
                    r["concurrency"] = 1
                    report["results"].append(r)
                    if not r["ok"]:
                        report["corrupt_failures"] += 1
                    print(f"[w{wave:03d} t={elapsed:5.1f}s c=1] {cname} ok={r['ok']} t1={r['turn1_tools']} t2={r['turn2_tools']} issues={r['turn1_issues']+r['turn2_issues']}", flush=True)
                elif wave % 3 == 2:
                    # c=2 concurrent multi-turn + min_p=0.5 stress
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                        f1 = ex.submit(run_multiturn_case, args.base_url, api_key, args.model, "ws3_control_plane", {}, 768)
                        f2 = ex.submit(
                            run_stress_probe,
                            args.base_url,
                            api_key,
                            args.model,
                            "minp05_stress",
                            stress_prompt,
                            {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.5},
                            192,
                        )
                        for r in (f1.result(), f2.result()):
                            r["wave"] = wave
                            r["concurrency"] = 2
                            report["results"].append(r)
                            if not r["ok"]:
                                report["corrupt_failures"] += 1
                            print(f"[w{wave:03d} t={elapsed:5.1f}s c=2] {r['case']} ok={r['ok']} issues={r.get('issues', r.get('turn1_issues', []) + r.get('turn2_issues', []))}", flush=True)
                else:
                    # c=2 mixed greedy JSON + GGUF default stress probe
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                        f1 = ex.submit(
                            run_stress_probe,
                            args.base_url,
                            api_key,
                            args.model,
                            "greedy_json",
                            greedy_prompt,
                            {"temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}},
                            192,
                        )
                        f2 = ex.submit(
                            run_stress_probe,
                            args.base_url,
                            api_key,
                            args.model,
                            "gguf_default_stress",
                            stress_prompt,
                            {},
                            192,
                        )
                        for r in (f1.result(), f2.result()):
                            r["wave"] = wave
                            r["concurrency"] = 2
                            report["results"].append(r)
                            if not r["ok"]:
                                report["corrupt_failures"] += 1
                            print(f"[w{wave:03d} t={elapsed:5.1f}s c=2] {r['case']} ok={r['ok']} issues={r.get('issues', [])}", flush=True)
            except Exception as exc:
                report["errors"] += 1
                report["results"].append({"wave": wave, "ok": False, "error": str(exc)})
                print(f"[w{wave:03d} t={elapsed:5.1f}s] ERROR: {exc}", flush=True)

        if args.poll_disiri:
            ms = poll_disiri_mem()
            if ms:
                ms["elapsed_s"] = round(time.monotonic() - t_start, 1)
                report["mem_samples"].append(ms)
                if "vram_mib" in ms:
                    peak_vram = max(peak_vram, ms["vram_mib"])
                    max_vmswap = max(max_vmswap, ms["proc_vmswap_mib"])
        report["duration_s"] = round(time.monotonic() - t_start, 1)
        report["waves"] = wave
        report["total_checks"] = len(report["results"])
        report["peak_vram_mib"] = round(peak_vram, 1)
        report["max_proc_vmswap_mib"] = round(max_vmswap, 1)
        vram_ok = (not args.poll_disiri) or (0 < peak_vram < args.vram_ceil_mib)
        swap_ok = (not args.poll_disiri) or (max_vmswap == 0.0)
        report["passed"] = (report["errors"] == 0 and report["corrupt_failures"] == 0 and vram_ok and swap_ok)

    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote report to {out_path}", flush=True)

    print(
        f"SUMMARY: passed={report['passed']} checks={len(report['results'])} "
        f"errors={report['errors']} corrupt_failures={report['corrupt_failures']}",
        flush=True,
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
