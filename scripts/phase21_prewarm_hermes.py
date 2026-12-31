#!/usr/bin/env python3
"""Phase 21 Track 21E: Post-load Hermes static system-prompt pre-warming helper.

Waits for /health == 200 on the target llama-server / llama-swap endpoint and sends a
1-token temperature-0 warmup request carrying a realistic Hermes system+tools prefix
so the 4K static system prefix anchor checkpoint is warm before Turn 1 arrives.

Public-safe: zero hardcoded IPs, personal paths, private repo names, or secrets.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the workspace with line numbers formatted as 'N|content'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path to file."},
                    "offset": {"type": "integer", "description": "1-indexed start line."},
                    "limit": {"type": "integer", "description": "Max lines to read."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write full unnumbered content to a file, overwriting existing contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path to file."},
                    "content": {"type": "string", "description": "Complete raw file contents (NO line numbers)."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "patch",
            "description": "Apply a targeted replacement inside an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path to file."},
                    "old_string": {"type": "string", "description": "Exact existing unnumbered block to replace."},
                    "new_string": {"type": "string", "description": "Replacement unnumbered block."},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "Run a shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "workdir": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
]

DEFAULT_SYSTEM_PROMPT = (
    "You are a senior software engineer working inside /workspace/sample-project using function tools.\n"
    "Rules:\n"
    "1. Always inspect files with read_file before editing.\n"
    "2. Never include line-number prefixes (like '12|') when calling write_file or patch or outputting code blocks.\n"
    "3. Keep changes minimal and strictly limited to requested edits.\n"
    "4. Always produce valid JSON tool call arguments.\n"
    + "\n".join(
        f"Guideline {i}: Follow module contracts, keep typed interfaces explicit, validate boundary inputs, "
        f"avoid silent exception swallowing, prefer deterministic serialization, document invariants cleanly, "
        f"and run targeted unit tests before summarizing results."
        for i in range(1, 145)
    )
)


def health_url_from_base(base_url: str) -> str:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root.rstrip("/") + "/health"


def wait_health(url: str, timeout_s: float, api_key: str) -> float:
    t0 = time.monotonic()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    while time.monotonic() - t0 < timeout_s:
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                if resp.status == 200:
                    return (time.monotonic() - t0) * 1000.0
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Endpoint {url} did not become healthy within {timeout_s}s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-warm Hermes static system+tools prefix anchor after llama-server load.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="mistral5-nano-max")
    ap.add_argument("--api-key-env", default="LLAMA_SWAP_API_KEY")
    ap.add_argument("--prompt-file", type=Path, default=None, help="Optional JSON file containing {'messages': [...], 'tools': [...]}")
    ap.add_argument("--wait-health-s", type=float, default=120.0)
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if args.prompt_file is not None:
        cfg = json.loads(args.prompt_file.read_text(encoding="utf-8"))
        messages = cfg["messages"]
        tools = cfg.get("tools", [])
    else:
        messages = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": "Warmup."},
        ]
        tools = DEFAULT_TOOLS

    h_url = health_url_from_base(args.base_url)
    health_wait_ms = wait_health(h_url, args.wait_health_s, api_key)

    payload: dict[str, Any] = {
        "model": args.model,
        "messages": messages,
        "max_tokens": 1,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools:
        payload["tools"] = tools

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    chat_url = args.base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(chat_url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=args.timeout_s) as resp:
        data = json.loads(resp.read())
    warmup_ms = (time.monotonic() - t0) * 1000.0

    tim = data.get("timings") or {}
    result = {
        "base_url": args.base_url,
        "model": args.model,
        "health_wait_ms": round(health_wait_ms, 2),
        "warmup_ms": round(warmup_ms, 2),
        "warmup_prompt_n": int(tim.get("prompt_n", 0) or 0),
        "warmup_cache_n": int(tim.get("cache_n", 0) or 0),
        "warmup_prompt_ms": round(float(tim.get("prompt_ms", 0.0) or 0.0), 2),
        "warmup_pred_n": int(tim.get("predicted_n", 0) or 0),
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
