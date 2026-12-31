#!/usr/bin/env python3
"""Phase 21: Multi-workload Hermes & speculation benchmark for mistral5-nano-max (1x96K).

Covers:
  1. canon5_d0           -- 5 non-repetitive prompts (greedy + sampled), SHA-256 parity
  2. code_edit_clean     -- 3 clean unnumbered code/JSON edits, greedy SHA-256 parity
  3. hermes_numbered_edit-- 3 realistic Hermes read_file ("1|...\n2|...") -> write_file/patch/markdown tasks
  4. hermes_canonical_cache -- Multi-turn OpenAI tools session with reordered/reformatted tool_calls args

Public-safe: zero hardcoded IPs, personal paths, private repo names, or secrets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

CORRUPT_RE = re.compile(r"[\u3000-\u303f\u3040-\u30ff\u4e00-\u9fff\uff00-\uffef]")

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = str(
    Path(
        os.environ.get(
            "MISTRAL5_MODEL_PATH",
            str(
                Path.home()
                / "Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"
            ),
        )
    )
)
def detect_gpu_vram_sysfs() -> Path:
    override = os.environ.get("GPU_VRAM_SYSFS", "").strip()
    if override:
        return Path(override)
    best_path = Path("/sys/class/drm/card0/device/mem_info_vram_used")
    best_total = -1
    for card_dev in sorted(Path("/sys/class/drm").glob("card*/device")):
        used_p = card_dev / "mem_info_vram_used"
        total_p = card_dev / "mem_info_vram_total"
        dev_p = card_dev / "device"
        if not used_p.exists() or not total_p.exists():
            continue
        try:
            if dev_p.exists() and dev_p.read_text().strip().lower() == "0x7551":
                return used_p
            total = int(total_p.read_text().strip())
            if total > best_total:
                best_total = total
                best_path = used_p
        except OSError:
            continue
    return best_path


VRAM_SYSFS = detect_gpu_vram_sysfs()

SPEC_PRESETS: dict[str, list[str]] = {
    "none": ["--spec-type", "none"],
    "mod_nm12_m3": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-min", "2",
        "--spec-ngram-mod-n-max", "3",
        "--spec-ngram-mod-n-match", "12",
    ],
    "mod_nm12_m6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-min", "2",
        "--spec-ngram-mod-n-max", "6",
        "--spec-ngram-mod-n-match", "12",
    ],
    "mod_nm12_m8": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-min", "2",
        "--spec-ngram-mod-n-max", "8",
        "--spec-ngram-mod-n-match", "12",
    ],
    "mod_nm12_m12": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-min", "2",
        "--spec-ngram-mod-n-max", "12",
        "--spec-ngram-mod-n-match", "12",
    ],
    "mod_nm16_m8": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-min", "4",
        "--spec-ngram-mod-n-max", "8",
        "--spec-ngram-mod-n-match", "16",
    ],
    "mod_nm16_m12": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-min", "4",
        "--spec-ngram-mod-n-max", "12",
        "--spec-ngram-mod-n-match", "16",
    ],
}

# --- Canon5 prompts (matching Phase 20 non-repetitive baseline) ---
CANON5_PROMPTS: list[tuple[str, str]] = [
    ("p1_mergesort", "Write a concise Python merge_sort(arr) implementation with docstring and O(n log n) comment."),
    ("p2_ringbuf", "Explain in 4 concise bullet points how a lock-free SPSC ring buffer uses acquire/release memory ordering."),
    ("p3_sql", "Write a PostgreSQL query that returns the top 3 customers by 90-day spend per region using a window function."),
    ("p4_math", "A train leaves A at 60 mph and another leaves B (240 miles away) at 60 mph heading toward each other. When do they meet? Show steps briefly."),
    ("p5_http", "List 5 key differences between HTTP/2 and HTTP/3 in one sentence each."),
]

# --- Clean unnumbered code/JSON edit prompts (matching Phase 20) ---
JSON_CFG = """{
  "service": "fleet-inference-gateway",
  "version": "2.4.1",
  "listen": { "host": "10.10.0.12", "port": 8080, "tls_enabled": true, "keepalive_s": 60 },
  "timeouts": { "connect_ms": 2500, "read_ms": 120000, "write_ms": 30000, "idle_s": 300 },
  "limits": { "max_concurrent_requests": 16, "max_body_mb": 32, "queue_depth": 64, "rate_limit_rps": 40 },
  "models": [
    {
      "id": "coder-primary",
      "upstream": "http://127.0.0.1:8000",
      "context_window": 131072,
      "max_parallel": 2,
      "cache_type_k": "q8_0",
      "cache_type_v": "q8_0",
      "reasoning_budget": 16384,
      "ttl_seconds": 600,
      "retry": { "attempts": 3, "backoff_ms": 500, "cap_ms": 5000 }
    },
    {
      "id": "vision-reserve",
      "upstream": "http://127.0.0.1:8001",
      "context_window": 65536,
      "max_parallel": 1,
      "cache_type_k": "q8_0",
      "cache_type_v": "q8_0",
      "reasoning_budget": 0,
      "ttl_seconds": 300,
      "retry": { "attempts": 2, "backoff_ms": 750, "cap_ms": 4000 }
    }
  ],
  "telemetry": {
    "metrics_path": "/metrics",
    "prometheus_enabled": true,
    "log_level": "info",
    "redact_headers": ["authorization", "x-api-key"],
    "export_interval_ms": 10000
  },
  "healthcheck": { "path": "/health", "interval_s": 15, "timeout_s": 3, "unhealthy_threshold": 3 }
}"""

PY_MOD_CLEAN = """from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class RetryPolicy:
    max_attempts: int = 3
    base_delay_ms: int = 100
    max_delay_ms: int = 5000
    jitter_ratio: float = 0.1

    def compute_delay_ms(self, attempt: int) -> int:
        if attempt <= 0:
            return 0
        raw = self.base_delay_ms * (2 ** (attempt - 1))
        return min(raw, self.max_delay_ms)


class TokenBucket:
    def __init__(self, capacity: float, refill_per_sec: float) -> None:
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self.tokens = float(capacity)
        self.last_ts = 0.0

    def allow(self, now: float, cost: float = 1.0) -> bool:
        if now > self.last_ts:
            elapsed = now - self.last_ts
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)
            self.last_ts = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False


def merge_ranges(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not ranges:
        return []
    ordered = sorted(ranges, key=lambda item: (item[0], item[1]))
    merged: List[Tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def normalize_headers(raw: Dict[str, str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, v in raw.items():
        key = k.strip().lower()
        if key:
            out[key] = v.strip()
    return out


def find_header(headers: Dict[str, str], name: str, default: Optional[str] = None) -> Optional[str]:
    return normalize_headers(headers).get(name.strip().lower(), default)
"""

TS_SVC_CLEAN = """export interface CacheConfig {
  maxEntries: number;
  defaultTtlMs: number;
  cleanupIntervalMs: number;
}

export interface CacheEntry<T> {
  value: T;
  expiresAt: number;
  hits: number;
}

export class BoundedTtlCache<T> {
  private readonly store = new Map<string, CacheEntry<T>>();
  private readonly config: CacheConfig;

  constructor(config: CacheConfig) {
    this.config = { ...config };
  }

  get(key: string, now = Date.now()): T | undefined {
    const entry = this.store.get(key);
    if (!entry) return undefined;
    if (entry.expiresAt <= now) {
      this.store.delete(key);
      return undefined;
    }
    entry.hits += 1;
    this.store.delete(key);
    this.store.set(key, entry);
    return entry.value;
  }

  set(key: string, value: T, ttlMs = this.config.defaultTtlMs, now = Date.now()): void {
    if (this.store.has(key)) {
      this.store.delete(key);
    } else if (this.store.size >= this.config.maxEntries) {
      const oldest = this.store.keys().next().value;
      if (oldest !== undefined) this.store.delete(oldest);
    }
    this.store.set(key, { value, expiresAt: now + ttlMs, hits: 0 });
  }

  prune(now = Date.now()): number {
    let removed = 0;
    for (const [k, entry] of this.store.entries()) {
      if (entry.expiresAt <= now) {
        this.store.delete(k);
        removed += 1;
      }
    }
    return removed;
  }
}
"""

CODE_EDIT_CLEAN: list[tuple[str, list[dict[str, Any]], int]] = [
    (
        "json_edit",
        [{
            "role": "user",
            "content": (
                "Update the JSON config below with these 3 changes ONLY: "
                "(1) change `version` to `\"2.5.0\"`, "
                "(2) change `coder-primary` `ttl_seconds` to `900`, "
                "(3) change `telemetry.log_level` to `\"debug\"`. "
                "Output ONLY the complete updated JSON in a single ```json code block.\n\n```json\n"
                + JSON_CFG
                + "\n```"
            ),
        }],
        512,
    ),
    (
        "py_edit",
        [{
            "role": "user",
            "content": (
                "Make these 2 minimal edits to the Python module below and output ONLY the full updated "
                "file in a single ```python code block: "
                "(1) add a `backoff_cap_hit(self, attempt: int) -> bool` method on `RetryPolicy`, "
                "(2) raise `ValueError` in `TokenBucket.__init__` if `capacity <= 0` or `refill_per_sec <= 0`.\n\n"
                "```python\n" + PY_MOD_CLEAN + "\n```"
            ),
        }],
        768,
    ),
    (
        "ts_edit",
        [{
            "role": "user",
            "content": (
                "Make these 2 minimal edits to the TypeScript class below and output ONLY the full updated "
                "file in a single ```ts code block: "
                "(1) add a `size()` getter returning `this.store.size`, "
                "(2) add a `clear()` method calling `this.store.clear()`.\n\n"
                "```ts\n" + TS_SVC_CLEAN + "\n```"
            ),
        }],
        640,
    ),
]


def format_hermes_numbered(text: str, start: int = 1) -> str:
    """Format file content exactly like Hermes read_file: '1|line\\n2|line\\n...'."""
    lines = text.splitlines()
    return "\n".join(f"{start + i}|{line}" for i, line in enumerate(lines))


# Longer realistic Python module for Hermes read_file numbered editing (~130 lines)
HERMES_PY_FILE = """from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class EndpointHealth:
    name: str
    url: str
    healthy: bool = True
    consecutive_failures: int = 0
    last_check_ts: float = 0.0
    last_latency_ms: float = 0.0
    last_error: Optional[str] = None

    def mark_success(self, latency_ms: float, now: Optional[float] = None) -> None:
        self.healthy = True
        self.consecutive_failures = 0
        self.last_check_ts = time.monotonic() if now is None else now
        self.last_latency_ms = latency_ms
        self.last_error = None

    def mark_failure(self, error: str, threshold: int = 3, now: Optional[float] = None) -> None:
        self.consecutive_failures += 1
        self.last_check_ts = time.monotonic() if now is None else now
        self.last_error = error
        if self.consecutive_failures >= threshold:
            self.healthy = False


@dataclass
class RouteRule:
    model_alias: str
    target_pool: str
    max_tokens: int = 16384
    timeout_s: float = 300.0
    drop_params: List[str] = field(default_factory=list)
    tags: Dict[str, str] = field(default_factory=dict)

    def cache_key(self) -> str:
        payload = {
            "model_alias": self.model_alias,
            "target_pool": self.target_pool,
            "max_tokens": self.max_tokens,
            "timeout_s": self.timeout_s,
            "drop_params": sorted(self.drop_params),
            "tags": dict(sorted(self.tags.items())),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


class FleetRouter:
    def __init__(self, failure_threshold: int = 3, cooldown_s: float = 10.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._endpoints: Dict[str, EndpointHealth] = {}
        self._rules: Dict[str, RouteRule] = {}

    def register_endpoint(self, name: str, url: str) -> EndpointHealth:
        clean_url = url.rstrip("/")
        health = EndpointHealth(name=name, url=clean_url)
        self._endpoints[name] = health
        logger.info("Registered endpoint %s -> %s", name, clean_url)
        return health

    def register_rule(self, rule: RouteRule) -> None:
        if not rule.model_alias:
            raise ValueError("model_alias must be non-empty")
        if rule.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self._rules[rule.model_alias] = rule

    def resolve_rule(self, model_alias: str) -> Optional[RouteRule]:
        return self._rules.get(model_alias)

    def available_endpoints(self, now: Optional[float] = None) -> List[EndpointHealth]:
        ts = time.monotonic() if now is None else now
        out: List[EndpointHealth] = []
        for ep in self._endpoints.values():
            if ep.healthy:
                out.append(ep)
            elif ep.last_check_ts > 0.0 and (ts - ep.last_check_ts) >= self.cooldown_s:
                out.append(ep)
        return out

    def record_result(self, name: str, ok: bool, latency_ms: float = 0.0, error: str = "") -> None:
        ep = self._endpoints.get(name)
        if ep is None:
            raise KeyError(f"Unknown endpoint: {name}")
        if ok:
            ep.mark_success(latency_ms)
        else:
            ep.mark_failure(error or "request failed", threshold=self.failure_threshold)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "failure_threshold": self.failure_threshold,
            "cooldown_s": self.cooldown_s,
            "endpoints": {
                name: {
                    "url": ep.url,
                    "healthy": ep.healthy,
                    "consecutive_failures": ep.consecutive_failures,
                    "last_latency_ms": round(ep.last_latency_ms, 2),
                    "last_error": ep.last_error,
                }
                for name, ep in sorted(self._endpoints.items())
            },
            "rules": {
                alias: {
                    "target_pool": rule.target_pool,
                    "max_tokens": rule.max_tokens,
                    "timeout_s": rule.timeout_s,
                    "key": rule.cache_key(),
                }
                for alias, rule in sorted(self._rules.items())
            },
        }


def load_rules_from_json(path: Path) -> List[RouteRule]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rules: List[RouteRule] = []
    for item in data.get("rules", []):
        rules.append(
            RouteRule(
                model_alias=str(item["model_alias"]),
                target_pool=str(item["target_pool"]),
                max_tokens=int(item.get("max_tokens", 16384)),
                timeout_s=float(item.get("timeout_s", 300.0)),
                drop_params=list(item.get("drop_params", [])),
                tags=dict(item.get("tags", {})),
            )
        )
    return rules
"""

HERMES_GD_FILE = """class_name BattleHUD
extends Control

signal action_selected(action_id: StringName)
signal turn_skipped()

const COLOR_CYAN := Color(0.302, 0.902, 1.0, 1.0)
const COLOR_AMBER := Color(1.0, 0.722, 0.216, 1.0)
const COLOR_ALERT := Color(0.945, 0.286, 0.286, 1.0)
const MAX_LOG_LINES := 12

@onready var hp_bar: ProgressBar = $TopBar/HPBar
@onready var heat_bar: ProgressBar = $TopBar/HeatBar
@onready var turn_label: Label = $TopBar/TurnLabel
@onready var action_box: HBoxContainer = $BottomBar/ActionBox
@onready var log_box: RichTextLabel = $SidePanel/LogBox

var current_turn: int = 0
var current_unit_name: String = ""
var is_busy: bool = false
var _log_lines: PackedStringArray = []


func _ready() -> void:
	hp_bar.min_value = 0.0
	hp_bar.max_value = 100.0
	heat_bar.min_value = 0.0
	heat_bar.max_value = 100.0
	update_turn_label(1, "VANGUARD")


func update_turn_label(turn_num: int, unit_name: String) -> void:
	current_turn = turn_num
	current_unit_name = unit_name
	turn_label.text = "TURN %02d  //  %s" % [turn_num, unit_name.to_upper()]


func update_vitals(hp_ratio: float, heat_ratio: float) -> void:
	hp_bar.value = clampf(hp_ratio * 100.0, 0.0, 100.0)
	heat_bar.value = clampf(heat_ratio * 100.0, 0.0, 100.0)
	if heat_ratio >= 0.85:
		heat_bar.modulate = COLOR_ALERT
	elif heat_ratio >= 0.60:
		heat_bar.modulate = COLOR_AMBER
	else:
		heat_bar.modulate = COLOR_CYAN


func set_actions_enabled(enabled: bool) -> void:
	is_busy = not enabled
	for child in action_box.get_children():
		if child is Button:
			(child as Button).disabled = not enabled


func append_log(message: String) -> void:
	_log_lines.append(message)
	while _log_lines.size() > MAX_LOG_LINES:
		_log_lines.remove_at(0)
	log_box.text = "\\n".join(_log_lines)


func clear_log() -> void:
	_log_lines.clear()
	log_box.text = ""


func _on_skip_pressed() -> void:
	if is_busy:
		return
	turn_skipped.emit()


func _on_action_button_pressed(action_id: StringName) -> void:
	if is_busy:
		return
	action_selected.emit(action_id)
"""

HERMES_TOOLS = [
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

HERMES_SYS_LONG = (
    "You are a senior software engineer working inside /workspace/sample-project using function tools.\n"
    "Rules:\n"
    "1. Always inspect files with read_file before editing.\n"
    "2. Never include line-number prefixes (like '12|') when calling write_file or patch or outputting code blocks.\n"
    "3. Keep changes minimal and strictly limited to requested edits.\n"
    "4. Always produce valid JSON tool call arguments.\n"
    + ("\n".join(
        f"Guideline {i}: Follow module contracts, keep typed interfaces explicit, validate boundary inputs, "
        f"avoid silent exception swallowing, prefer deterministic serialization, document invariants cleanly, "
        f"and run targeted unit tests before summarizing results."
        for i in range(1, 145)
    ))
)

HERMES_NUMBERED_EDITS: list[dict[str, Any]] = [
    {
        "name": "write_file_py_numbered",
        "max_tokens": 1600,
        "tools": HERMES_TOOLS,
        "messages": [
            {"role": "system", "content": HERMES_SYS_LONG},
            {"role": "user", "content": "Read /workspace/sample-project/src/fleet_router.py and update it with 3 minimal changes: (1) add `clear()` method on `FleetRouter`, (2) validate `cooldown_s >= 0` in `FleetRouter.__init__`, (3) add `\"rule_count\": len(self._rules)` to `snapshot()`. Write the full updated file with write_file."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "/workspace/sample-project/src/fleet_router.py", "offset": 1, "limit": 200})},
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": json.dumps({
                    "content": format_hermes_numbered(HERMES_PY_FILE, 1),
                    "total_lines": len(HERMES_PY_FILE.splitlines()),
                    "truncated": False,
                    "error": None,
                }),
            },
        ],
    },
    {
        "name": "patch_gd_numbered",
        "max_tokens": 900,
        "tools": HERMES_TOOLS,
        "messages": [
            {"role": "system", "content": HERMES_SYS_LONG},
            {"role": "user", "content": "Inspect /workspace/sample-project/ui/battle_hud.gd and use the `patch` tool to update `update_vitals` (add a `low_hp_alert` warning when `hp_ratio < 0.25`) and `append_log` (ignore empty strings). Keep every other line of both functions identical."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "/workspace/sample-project/ui/battle_hud.gd", "offset": 1, "limit": 200})},
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call_2",
                "content": json.dumps({
                    "content": format_hermes_numbered(HERMES_GD_FILE, 1),
                    "total_lines": len(HERMES_GD_FILE.splitlines()),
                    "truncated": False,
                    "error": None,
                }),
            },
        ],
    },
    {
        "name": "markdown_py_numbered",
        "max_tokens": 1600,
        "tools": HERMES_TOOLS,
        "messages": [
            {"role": "system", "content": HERMES_SYS_LONG},
            {"role": "user", "content": "First read /workspace/sample-project/src/fleet_router.py, then output the entire updated file directly in a single ```python code block (NO line numbers) with one change: change default `failure_threshold` from `3` to `5` in `EndpointHealth.mark_failure` and `FleetRouter.__init__`."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_3",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "/workspace/sample-project/src/fleet_router.py", "offset": 1, "limit": 200})},
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call_3",
                "content": json.dumps({
                    "content": format_hermes_numbered(HERMES_PY_FILE, 1),
                    "total_lines": len(HERMES_PY_FILE.splitlines()),
                    "truncated": False,
                    "error": None,
                }),
            },
        ],
    },
]


def wait_gpu_idle(max_bytes: int = 524288000, timeout_s: float = 60.0) -> None:
    if not VRAM_SYSFS.exists():
        return
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        val = int(VRAM_SYSFS.read_text().strip())
        if val < max_bytes:
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU busy (> {max_bytes} bytes) after {timeout_s}s")


def read_vram_mib() -> float:
    if not VRAM_SYSFS.exists():
        return 0.0
    return int(VRAM_SYSFS.read_text().strip()) / 1048576.0


def read_proc_vmswap_mib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def read_proc_rss_gib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    return 0.0


class VramMonitor:
    def __init__(self, pid: int, interval_s: float = 0.25) -> None:
        self.pid = pid
        self.interval_s = interval_s
        self.peak_vram_mib = 0.0
        self.peak_rss_gib = 0.0
        self.max_vmswap_mib = 0.0
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            v = read_vram_mib()
            if v > self.peak_vram_mib:
                self.peak_vram_mib = v
            r = read_proc_rss_gib(self.pid)
            if r > self.peak_rss_gib:
                self.peak_rss_gib = r
            s = read_proc_vmswap_mib(self.pid)
            if s > self.max_vmswap_mib:
                self.max_vmswap_mib = s
            time.sleep(self.interval_s)

    def start(self) -> None:
        self._thr.start()

    def stop(self) -> dict[str, float]:
        self._stop.set()
        self._thr.join(timeout=2.0)
        return {
            "peak_vram_mib": round(self.peak_vram_mib, 1),
            "peak_rss_gib": round(self.peak_rss_gib, 3),
            "max_proc_vmswap_mib": round(self.max_vmswap_mib, 2),
        }


def start_llama_server(
    bin_dir: Path,
    model_path: str,
    port: int,
    ctx: int,
    np_slots: int,
    spec_args: list[str],
    reasoning_budget: int,
    env_extra: dict[str, str],
    log_path: Path,
) -> subprocess.Popen[str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{bin_dir}" + (f":{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else "")
    env.setdefault("GGML_VK_MAX_CACHED_GRAPHS", "16")
    env.update(env_extra)

    cmd = [
        str(bin_dir / "llama-server"),
        "-m", model_path,
        "--alias", "mistral5-nano-max",
        "--device", "Vulkan1",
        "--split-mode", "none",
        "-ngl", "999",
        "--fit", "off",
        "-c", str(ctx),
        "-np", str(np_slots),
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
        *spec_args,
        "--reasoning-budget", str(reasoning_budget),
        "--reasoning-budget-message", "Thinking budget reached. Provide the final answer now.",
        "--metrics",
        "--no-webui",
        "--no-webui-mcp-proxy",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    proc._log_f = log_f  # type: ignore[attr-defined]
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() - t0 < 180.0:
        if proc.poll() is not None:
            log_f.flush()
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}; see {log_path}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return proc
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"llama-server failed health check after 180s; see {log_path}")


def stop_llama_server(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    log_f = getattr(proc, "_log_f", None)
    if log_f is not None:
        log_f.close()


def post_chat(port: int, payload: dict[str, Any], timeout_s: float = 240.0) -> tuple[dict[str, Any], float]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read()
    dt = time.monotonic() - t0
    return json.loads(raw), dt


def extract_stats(resp: dict[str, Any], wall_s: float) -> dict[str, Any]:
    msg = resp["choices"][0]["message"]
    tim = resp.get("timings") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    tcs = msg.get("tool_calls") or []
    tc_dump = json.dumps(tcs, sort_keys=True) if tcs else ""
    combined_for_sha = json.dumps(
        {"content": content, "reasoning_content": reasoning, "tool_calls": tcs},
        sort_keys=True,
    )
    corrupt_hits = len(CORRUPT_RE.findall(content + reasoning + tc_dump))
    draft_n = int(tim.get("draft_n", 0) or 0)
    acc_n = int(tim.get("draft_n_accepted", 0) or 0)
    pred_n = int(tim.get("predicted_n", 0) or 0)
    pred_ms = float(tim.get("predicted_ms", 0.0) or 0.0)
    prompt_n = int(tim.get("prompt_n", 0) or 0)
    cache_n = int(tim.get("cache_n", 0) or 0)
    prompt_ms = float(tim.get("prompt_ms", 0.0) or 0.0)
    tg_tps = float(tim.get("predicted_per_second", 0.0) or 0.0)
    if tg_tps == 0.0 and pred_ms > 0.0:
        tg_tps = pred_n / (pred_ms / 1000.0)
    return {
        "wall_s": round(wall_s, 3),
        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "prompt_ms": round(prompt_ms, 2),
        "predicted_n": pred_n,
        "predicted_ms": round(pred_ms, 2),
        "tg_tps": round(tg_tps, 2),
        "draft_n": draft_n,
        "draft_n_accepted": acc_n,
        "acc_pct": round(100.0 * acc_n / draft_n, 2) if draft_n > 0 else 0.0,
        "finish_reason": resp["choices"][0].get("finish_reason"),
        "sha256": hashlib.sha256(combined_for_sha.encode("utf-8")).hexdigest()[:16],
        "corrupt_hits": corrupt_hits,
        "tool_calls_count": len(tcs),
        "tool_calls": tcs,
        "content_head": content[:120],
    }


def run_canon5(port: int) -> dict[str, Any]:
    greedy_rows = []
    sampled_rows = []
    for name, prompt in CANON5_PROMPTS:
        rg, dtg = post_chat(port, {
            "model": "mistral5-nano-max",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 256,
            "temperature": 0.0,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        sg = extract_stats(rg, dtg)
        sg["name"] = name
        greedy_rows.append(sg)

        rs, dts = post_chat(port, {
            "model": "mistral5-nano-max",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 256,
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 40,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        ss = extract_stats(rs, dts)
        ss["name"] = name
        sampled_rows.append(ss)

    def agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        tot_tok = sum(r["predicted_n"] for r in rows)
        tot_ms = sum(r["predicted_ms"] for r in rows)
        tot_d = sum(r["draft_n"] for r in rows)
        tot_a = sum(r["draft_n_accepted"] for r in rows)
        return {
            "mean_tg_tps": round(sum(r["tg_tps"] for r in rows) / len(rows), 2),
            "agg_tg_tps": round(tot_tok / (tot_ms / 1000.0), 2) if tot_ms > 0 else 0.0,
            "draft_n": tot_d,
            "draft_n_accepted": tot_a,
            "acc_pct": round(100.0 * tot_a / tot_d, 2) if tot_d > 0 else 0.0,
            "corrupt_hits": sum(r["corrupt_hits"] for r in rows),
            "shas": {r["name"]: r["sha256"] for r in rows},
            "rows": [{k: v for k, v in r.items() if k != "tool_calls"} for r in rows],
        }

    return {"greedy": agg(greedy_rows), "sampled": agg(sampled_rows)}


def run_code_edit_clean(port: int) -> dict[str, Any]:
    rows = []
    for name, msgs, max_tok in CODE_EDIT_CLEAN:
        r, dt = post_chat(port, {
            "model": "mistral5-nano-max",
            "messages": msgs,
            "max_tokens": max_tok,
            "temperature": 0.0,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        st = extract_stats(r, dt)
        st["name"] = name
        rows.append(st)
    tot_tok = sum(r["predicted_n"] for r in rows)
    tot_ms = sum(r["predicted_ms"] for r in rows)
    tot_d = sum(r["draft_n"] for r in rows)
    tot_a = sum(r["draft_n_accepted"] for r in rows)
    return {
        "mean_tg_tps": round(sum(r["tg_tps"] for r in rows) / len(rows), 2),
        "agg_tg_tps": round(tot_tok / (tot_ms / 1000.0), 2) if tot_ms > 0 else 0.0,
        "draft_n": tot_d,
        "draft_n_accepted": tot_a,
        "acc_pct": round(100.0 * tot_a / tot_d, 2) if tot_d > 0 else 0.0,
        "corrupt_hits": sum(r["corrupt_hits"] for r in rows),
        "shas": {r["name"]: r["sha256"] for r in rows},
        "rows": [{k: v for k, v in r.items() if k != "tool_calls"} for r in rows],
    }


def run_hermes_numbered_edit(port: int) -> dict[str, Any]:
    rows = []
    for item in HERMES_NUMBERED_EDITS:
        r, dt = post_chat(port, {
            "model": "mistral5-nano-max",
            "messages": item["messages"],
            "tools": item["tools"],
            "max_tokens": item["max_tokens"],
            "temperature": 0.0,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        st = extract_stats(r, dt)
        st["name"] = item["name"]
        rows.append(st)
    tot_tok = sum(r["predicted_n"] for r in rows)
    tot_ms = sum(r["predicted_ms"] for r in rows)
    tot_d = sum(r["draft_n"] for r in rows)
    tot_a = sum(r["draft_n_accepted"] for r in rows)
    return {
        "mean_tg_tps": round(sum(r["tg_tps"] for r in rows) / len(rows), 2),
        "agg_tg_tps": round(tot_tok / (tot_ms / 1000.0), 2) if tot_ms > 0 else 0.0,
        "draft_n": tot_d,
        "draft_n_accepted": tot_a,
        "acc_pct": round(100.0 * tot_a / tot_d, 2) if tot_d > 0 else 0.0,
        "corrupt_hits": sum(r["corrupt_hits"] for r in rows),
        "shas": {r["name"]: r["sha256"] for r in rows},
        "rows": [{k: v for k, v in r.items() if k != "tool_calls"} for r in rows],
    }


def perturb_json_args(raw_args: str, mode: str) -> str:
    obj = json.loads(raw_args)
    if mode == "reverse_pretty":
        rev = {k: obj[k] for k in reversed(list(obj.keys()))}
        return json.dumps(rev, indent=2)
    if mode == "reverse_spaced":
        rev = {k: obj[k] for k in reversed(list(obj.keys()))}
        return json.dumps(rev, separators=(", ", " : "))
    if mode == "compact":
        return json.dumps(obj, separators=(",", ":"))
    if mode == "semantic_change":
        if "limit" in obj and isinstance(obj["limit"], int):
            obj["limit"] = obj["limit"] + 1
        elif "offset" in obj and isinstance(obj["offset"], int):
            obj["offset"] = obj["offset"] + 1
        else:
            obj["__changed__"] = True
        return json.dumps(obj)
    return raw_args


def run_hermes_canonical_cache(port: int) -> dict[str, Any]:
    """Turn 1 emits a read_file tool call; Turn 2 replays it with perturbed JSON args."""
    t1_msgs = [
        {"role": "system", "content": HERMES_SYS_LONG},
        {
            "role": "user",
            "content": (
                "Inspect `/workspace/sample-project/src/fleet_router.py` starting at offset 1 with limit 200 "
                "using the `read_file` tool. Do not answer yet."
            ),
        },
    ]
    r1, dt1 = post_chat(port, {
        "model": "mistral5-nano-max",
        "messages": t1_msgs,
        "tools": HERMES_TOOLS,
        "tool_choice": "auto",
        "max_tokens": 256,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    s1 = extract_stats(r1, dt1)
    if not s1["tool_calls"]:
        return {"skipped": True, "reason": "turn1 emitted no tool_calls", "turn1": s1}

    tc0 = s1["tool_calls"][0]
    raw_args = tc0["function"]["arguments"]
    turn1_total_ctx = s1["prompt_n"] + s1["cache_n"] + s1["predicted_n"]
    # Try JSON parse; if unparseable, fall back to simple whitespace check
    try:
        json.loads(raw_args)
    except Exception:
        return {"skipped": True, "reason": f"turn1 args not JSON: {raw_args!r}", "turn1": s1}

    results: dict[str, Any] = {
        "skipped": False,
        "turn1_prompt_n": s1["prompt_n"],
        "turn1_cache_n": s1["cache_n"],
        "turn1_pred_n": s1["predicted_n"],
        "turn1_total_ctx": turn1_total_ctx,
        "turn1_raw_args": raw_args,
        "turn1_tool_name": tc0["function"]["name"],
        "turn1_prompt_ms": s1["prompt_ms"],
        "perturbations": {},
    }

    tool_resp_content = json.dumps({"content": "1|from __future__ import annotations\n2|print('ok')", "total_lines": 2, "truncated": False, "error": None})

    for mode in ("exact", "reverse_pretty", "reverse_spaced", "compact", "semantic_change"):
        p_args = perturb_json_args(raw_args, mode)
        t2_tc = {
            "id": tc0.get("id", "call_tc0"),
            "type": "function",
            "function": {"name": tc0["function"]["name"], "arguments": p_args},
        }
        t2_msgs = [
            *t1_msgs,
            {"role": "assistant", "content": r1["choices"][0]["message"].get("content") or "", "tool_calls": [t2_tc]},
            {"role": "tool", "tool_call_id": t2_tc["id"], "content": tool_resp_content},
        ]
        r2, dt2 = post_chat(port, {
            "model": "mistral5-nano-max",
            "messages": t2_msgs,
            "tools": HERMES_TOOLS,
            "max_tokens": 32,
            "temperature": 0.0,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        s2 = extract_stats(r2, dt2)
        retention_pct = round(100.0 * s2["cache_n"] / turn1_total_ctx, 2) if turn1_total_ctx > 0 else 0.0
        results["perturbations"][mode] = {
            "args_sent": p_args,
            "args_differ_from_t1": p_args != raw_args,
            "prompt_n": s2["prompt_n"],
            "cache_n": s2["cache_n"],
            "prompt_ms": s2["prompt_ms"],
            "wall_s": s2["wall_s"],
            "turn1_retention_pct": retention_pct,
            "corrupt_hits": s2["corrupt_hits"],
        }
    return results


def parse_env_list(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --env entry (expected K=V): {item}")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", required=True, type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--ctx", type=int, default=98304)
    ap.add_argument("--np", type=int, default=1, dest="np_slots")
    ap.add_argument("--reasoning-budget", type=int, default=4096)
    ap.add_argument("--presets", nargs="+", default=["none", "mod_nm12_m3"])
    ap.add_argument("--suites", nargs="+", default=["canon5", "code_edit_clean", "hermes_numbered_edit", "hermes_canonical_cache"])
    ap.add_argument("--env", action="append", default=[], help="Extra KEY=VAL env vars for llama-server")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    env_extra = parse_env_list(args.env)
    out_data: dict[str, Any] = {
        "label": args.label,
        "bin_dir": str(args.bin_dir),
        "ctx": args.ctx,
        "np": args.np_slots,
        "reasoning_budget": args.reasoning_budget,
        "env_extra": env_extra,
        "presets": {},
    }

    baseline_shas: dict[str, dict[str, str]] = {}

    for preset in args.presets:
        if preset not in SPEC_PRESETS:
            raise ValueError(f"Unknown preset: {preset}")
        wait_gpu_idle()
        log_path = args.out.parent / f"server_{args.label or 'run'}_{preset}.log"
        print(f"[phase21] Starting {args.label} preset={preset} ctx={args.ctx} np={args.np_slots} env={env_extra} ...", flush=True)
        proc = start_llama_server(
            bin_dir=args.bin_dir,
            model_path=args.model,
            port=args.port,
            ctx=args.ctx,
            np_slots=args.np_slots,
            spec_args=SPEC_PRESETS[preset],
            reasoning_budget=args.reasoning_budget,
            env_extra=env_extra,
            log_path=log_path,
        )
        mon = VramMonitor(proc.pid)
        mon.start()
        entry: dict[str, Any] = {"spec_args": SPEC_PRESETS[preset]}
        try:
            # Tiny warmup so Vulkan pipelines / allocator settle
            post_chat(args.port, {
                "model": "mistral5-nano-max",
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 4,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            if "canon5" in args.suites:
                entry["canon5"] = run_canon5(args.port)
                if preset == "none" or "canon5" not in baseline_shas:
                    baseline_shas["canon5"] = entry["canon5"]["greedy"]["shas"]
                c5_match = sum(
                    1 for k, v in entry["canon5"]["greedy"]["shas"].items()
                    if baseline_shas["canon5"].get(k) == v
                )
                entry["canon5"]["greedy_sha_match_vs_base"] = f"{c5_match}/{len(CANON5_PROMPTS)}"
                print(
                    f"  canon5 g={entry['canon5']['greedy']['mean_tg_tps']} t/s (sha {c5_match}/5, corr={entry['canon5']['greedy']['corrupt_hits']}) "
                    f"s={entry['canon5']['sampled']['mean_tg_tps']} t/s (corr={entry['canon5']['sampled']['corrupt_hits']})",
                    flush=True,
                )
            if "code_edit_clean" in args.suites:
                entry["code_edit_clean"] = run_code_edit_clean(args.port)
                if preset == "none" or "code_edit_clean" not in baseline_shas:
                    baseline_shas["code_edit_clean"] = entry["code_edit_clean"]["shas"]
                ce_match = sum(
                    1 for k, v in entry["code_edit_clean"]["shas"].items()
                    if baseline_shas["code_edit_clean"].get(k) == v
                )
                entry["code_edit_clean"]["sha_match_vs_base"] = f"{ce_match}/{len(CODE_EDIT_CLEAN)}"
                print(
                    f"  code_edit_clean={entry['code_edit_clean']['mean_tg_tps']} t/s agg={entry['code_edit_clean']['agg_tg_tps']} "
                    f"acc={entry['code_edit_clean']['acc_pct']}% sha={ce_match}/3 corr={entry['code_edit_clean']['corrupt_hits']}",
                    flush=True,
                )
            if "hermes_numbered_edit" in args.suites:
                entry["hermes_numbered_edit"] = run_hermes_numbered_edit(args.port)
                if preset == "none" or "hermes_numbered_edit" not in baseline_shas:
                    baseline_shas["hermes_numbered_edit"] = entry["hermes_numbered_edit"]["shas"]
                hn_match = sum(
                    1 for k, v in entry["hermes_numbered_edit"]["shas"].items()
                    if baseline_shas["hermes_numbered_edit"].get(k) == v
                )
                entry["hermes_numbered_edit"]["sha_match_vs_base"] = f"{hn_match}/{len(HERMES_NUMBERED_EDITS)}"
                print(
                    f"  hermes_numbered_edit={entry['hermes_numbered_edit']['mean_tg_tps']} t/s agg={entry['hermes_numbered_edit']['agg_tg_tps']} "
                    f"acc={entry['hermes_numbered_edit']['acc_pct']}% sha={hn_match}/3 corr={entry['hermes_numbered_edit']['corrupt_hits']}",
                    flush=True,
                )
            if "hermes_canonical_cache" in args.suites:
                entry["hermes_canonical_cache"] = run_hermes_canonical_cache(args.port)
                hc = entry["hermes_canonical_cache"]
                if not hc.get("skipped"):
                    summary = ", ".join(
                        f"{m}:ret={v['turn1_retention_pct']}%/pn={v['prompt_n']}/ms={v['prompt_ms']}"
                        for m, v in hc["perturbations"].items()
                    )
                    print(f"  hermes_canonical_cache t1_ctx={hc['turn1_total_ctx']} args={hc['turn1_raw_args']} -> {summary}", flush=True)
                else:
                    print(f"  hermes_canonical_cache SKIPPED: {hc.get('reason')}", flush=True)
        finally:
            stop_llama_server(proc)
            entry["telemetry"] = mon.stop()
            wait_gpu_idle()
            entry["telemetry"]["idle_vram_after_mib"] = round(read_vram_mib(), 1)

        out_data["presets"][preset] = entry
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_data, indent=2) + "\n", encoding="utf-8")
        print(f"  telemetry={entry['telemetry']}", flush=True)

    print(f"[phase21] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
