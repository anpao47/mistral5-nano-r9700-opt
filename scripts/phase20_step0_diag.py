#!/usr/bin/env python3
"""Phase 20 Step 0 & Track 20A zero-build diagnostics on frozen opt17-rc1.

Subcommands:
  startup   - Capture full startup tensor/KV/RS allocation log at 2x64K
  c2-long   - Uninstrumented c=2 throughput at d=16384, d=32768 (+ asym d=49152+0)
  c2-perf   - GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_CONCURRENT=1 at c=2 d=16384/32768
  ngram     - Screen built-in ngram-simple, ngram-mod, ngram-cache vs baseline at 2x64K
  all       - Run startup, c2-long, c2-perf, ngram in order
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.dont_write_bytecode = True

REPO_ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
BIN_DIR = REPO_ROOT / "builds/mistral5-nano-opt17-rc1/bin"
MODEL = "/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"
OUT_DIR = REPO_ROOT / "runs/phase20/diag_opt17"
PORT = 18080
CARD1_VRAM_USED = Path("/sys/class/drm/card1/device/mem_info_vram_used")

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from phase0_gate3_mtp import PROMPTS  # noqa: E402

BASE_ARGS = [
    "-m", MODEL,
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
    "--reasoning-budget", "16384",
    "--reasoning-budget-message", "Thinking budget reached. Provide the final answer now.",
    "--metrics",
]

CODE_EDIT_MODULE = '''"""Task scheduling and retry policy module for distributed worker queues."""

from __future__ import annotations

import dataclasses
import heapq
import logging
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclasses.dataclass(order=True)
class ScheduledTask:
    run_at: float
    priority: int
    task_id: str = dataclasses.field(compare=False)
    payload: Dict[str, object] = dataclasses.field(compare=False, default_factory=dict)
    attempts: int = dataclasses.field(compare=False, default=0)
    max_attempts: int = dataclasses.field(compare=False, default=5)
    backoff_base: float = dataclasses.field(compare=False, default=0.5)
    backoff_cap: float = dataclasses.field(compare=False, default=30.0)


@dataclasses.dataclass
class ExecutionResult:
    task_id: str
    ok: bool
    attempts: int
    duration_ms: float
    error: Optional[str] = None
    output: Optional[object] = None


class RetryPolicy:
    """Computes bounded exponential backoff delays for transient failures."""

    def __init__(self, base: float = 0.5, factor: float = 2.0, cap: float = 30.0) -> None:
        if base <= 0.0:
            raise ValueError("base must be positive")
        if factor < 1.0:
            raise ValueError("factor must be >= 1.0")
        if cap < base:
            raise ValueError("cap must be >= base")
        self.base = base
        self.factor = factor
        self.cap = cap

    def next_delay(self, attempt: int) -> float:
        if attempt < 0:
            raise ValueError("attempt must be non-negative")
        delay = self.base * (self.factor ** attempt)
        return min(delay, self.cap)

    def should_retry(self, attempt: int, max_attempts: int) -> bool:
        return attempt < max_attempts


class TaskScheduler:
    """Thread-safe priority scheduler with bounded retry and dead-letter tracking."""

    def __init__(self, default_policy: Optional[RetryPolicy] = None) -> None:
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._heap: List[ScheduledTask] = []
        self._index: Dict[str, ScheduledTask] = {}
        self._cancelled: set[str] = set()
        self._dead_letter: List[ExecutionResult] = []
        self._completed: Dict[str, ExecutionResult] = {}
        self._default_policy = default_policy or RetryPolicy()
        self._stopped = False

    def submit(
        self,
        task_id: str,
        payload: Dict[str, object],
        delay_s: float = 0.0,
        priority: int = 10,
        max_attempts: int = 5,
    ) -> ScheduledTask:
        if not task_id:
            raise ValueError("task_id must not be empty")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        run_at = time.monotonic() + max(0.0, delay_s)
        task = ScheduledTask(
            run_at=run_at,
            priority=priority,
            task_id=task_id,
            payload=dict(payload),
            attempts=0,
            max_attempts=max_attempts,
            backoff_base=self._default_policy.base,
            backoff_cap=self._default_policy.cap,
        )
        with self._cv:
            if task_id in self._index:
                raise KeyError(f"task already scheduled: {task_id}")
            self._cancelled.discard(task_id)
            self._index[task_id] = task
            heapq.heappush(self._heap, task)
            self._cv.notify()
        return task

    def cancel(self, task_id: str) -> bool:
        with self._cv:
            if task_id not in self._index:
                return False
            self._cancelled.add(task_id)
            self._index.pop(task_id, None)
            self._cv.notify()
            return True

    def pending_count(self) -> int:
        with self._lock:
            return len(self._index)

    def dead_letters(self) -> List[ExecutionResult]:
        with self._lock:
            return list(self._dead_letter)

    def get_result(self, task_id: str) -> Optional[ExecutionResult]:
        with self._lock:
            return self._completed.get(task_id)

    def stop(self) -> None:
        with self._cv:
            self._stopped = True
            self._cv.notify_all()

    def pop_ready(self, timeout_s: float = 1.0) -> Optional[ScheduledTask]:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._cv:
            while not self._stopped:
                while self._heap and self._heap[0].task_id in self._cancelled:
                    dropped = heapq.heappop(self._heap)
                    self._cancelled.discard(dropped.task_id)
                if not self._heap:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        return None
                    self._cv.wait(timeout=rem)
                    continue
                head = self._heap[0]
                wait_s = head.run_at - time.monotonic()
                if wait_s <= 0.0:
                    heapq.heappop(self._heap)
                    self._index.pop(head.task_id, None)
                    return head
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return None
                self._cv.wait(timeout=min(wait_s, rem))
            return None

    def execute_next(
        self,
        handler: Callable[[Dict[str, object]], object],
        timeout_s: float = 1.0,
    ) -> Optional[ExecutionResult]:
        task = self.pop_ready(timeout_s=timeout_s)
        if task is None:
            return None
        task.attempts += 1
        t0 = time.monotonic()
        try:
            output = handler(task.payload)
        except Exception as exc:
            duration_ms = (time.monotonic() - t0) * 1000.0
            err_msg = f"{type(exc).__name__}: {exc}"
            if self._default_policy.should_retry(task.attempts, task.max_attempts):
                delay = self._default_policy.next_delay(task.attempts - 1)
                task.run_at = time.monotonic() + delay
                with self._cv:
                    self._index[task.task_id] = task
                    heapq.heappush(self._heap, task)
                    self._cv.notify()
                logger.warning("Retrying task %s in %.2fs (%s)", task.task_id, delay, err_msg)
                return ExecutionResult(
                    task_id=task.task_id,
                    ok=False,
                    attempts=task.attempts,
                    duration_ms=duration_ms,
                    error=err_msg,
                )
            res = ExecutionResult(
                task_id=task.task_id,
                ok=False,
                attempts=task.attempts,
                duration_ms=duration_ms,
                error=err_msg,
            )
            with self._lock:
                self._dead_letter.append(res)
                self._completed[task.task_id] = res
            logger.error("Dead-lettered task %s after %d attempts", task.task_id, task.attempts)
            return res

        duration_ms = (time.monotonic() - t0) * 1000.0
        res = ExecutionResult(
            task_id=task.task_id,
            ok=True,
            attempts=task.attempts,
            duration_ms=duration_ms,
            output=output,
        )
        with self._lock:
            self._completed[task.task_id] = res
        return res

    def drain(
        self,
        handler: Callable[[Dict[str, object]], object],
        limit: Optional[int] = None,
    ) -> Tuple[int, int]:
        succeeded = 0
        failed = 0
        processed = 0
        while limit is None or processed < limit:
            res = self.execute_next(handler, timeout_s=0.05)
            if res is None:
                break
            processed += 1
            if res.ok:
                succeeded += 1
            elif not self._default_policy.should_retry(res.attempts, 5):
                failed += 1
        return succeeded, failed
'''

CODE_EDIT_PROMPT = [
    {
        "role": "user",
        "content": (
            "Refactor the Python module below: rename class `TaskScheduler` to `JobScheduler`, "
            "rename method `pop_ready` to `next_due_job`, and add a method `requeue_dead_letters(self) -> int` "
            "that resubmits all dead-lettered tasks and returns the count. Output ONLY the complete updated Python module "
            "in a single ```python code block with no commentary.\n\n```python\n"
            + CODE_EDIT_MODULE
            + "\n```"
        ),
    }
]


def read_vram_mib() -> float:
    return int(CARD1_VRAM_USED.read_text().strip()) / (1024.0 * 1024.0)


def read_swap_used_mib() -> float:
    info: Dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("SwapTotal:", "SwapFree:")):
            k, v = line.split(":")
            info[k] = int(v.strip().split()[0])
    return (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / 1024.0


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
                return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0


def wait_idle_vram(max_mib: float = 500.0, timeout_s: int = 900) -> float:
    t0 = time.time()
    last_print = 0.0
    while time.time() - t0 < timeout_s:
        u = read_vram_mib()
        if u <= max_mib:
            return u
        now = time.time()
        if now - last_print >= 30.0:
            print(f"  [wait_idle] card1 VRAM={u:.1f} MiB (waiting <= {max_mib:.0f} MiB, elapsed={now - t0:.0f}s)", flush=True)
            last_print = now
        time.sleep(5.0)
    raise RuntimeError(f"card1 VRAM not idle after {timeout_s}s: {read_vram_mib():.1f} MiB used")


class TrackedServer:
    def __init__(
        self,
        extra_args: List[str],
        log_path: Path,
        extra_env: Optional[Dict[str, str]] = None,
        wait_timeout: int = 300,
        abort_vram_mib: float = 32300.0,
    ) -> None:
        wait_idle_vram(500.0, 900)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path
        self.base_url = f"http://127.0.0.1:{PORT}"
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = str(BIN_DIR)
        if extra_env:
            env.update(extra_env)
        cmd = [str(BIN_DIR / "llama-server"), "--host", "127.0.0.1", "--port", str(PORT)] + BASE_ARGS + extra_args
        self._log_f = open(log_path, "w")
        self.proc = subprocess.Popen(cmd, env=env, stdout=self._log_f, stderr=subprocess.STDOUT, text=True)
        self.swap_start_mib = read_swap_used_mib()
        self.peak_vram_mib = read_vram_mib()
        self.peak_rss_gib = 0.0
        self.max_proc_vmswap_mib = 0.0
        self.peak_swap_delta_mib = 0.0
        self.aborted_reason: Optional[str] = None
        self.abort_vram_mib = abort_vram_mib
        self._stop = threading.Event()
        self._mon = threading.Thread(target=self._monitor, daemon=True)
        self._mon.start()
        try:
            self._wait_ready(wait_timeout)
        except Exception:
            self.stop()
            raise

    def _monitor(self) -> None:
        while not self._stop.is_set():
            v = read_vram_mib()
            if v > self.peak_vram_mib:
                self.peak_vram_mib = v
            r = read_proc_rss_gib(self.proc.pid)
            if r > self.peak_rss_gib:
                self.peak_rss_gib = r
            ps = read_proc_vmswap_mib(self.proc.pid)
            if ps > self.max_proc_vmswap_mib:
                self.max_proc_vmswap_mib = ps
            sd = read_swap_used_mib() - self.swap_start_mib
            if sd > self.peak_swap_delta_mib:
                self.peak_swap_delta_mib = sd
            if self.abort_vram_mib > 0 and (v > self.abort_vram_mib or ps > 16.0):
                self.aborted_reason = f"guard_tripped: vram={v:.1f} MiB proc_vmswap={ps:.1f} MiB"
                try:
                    self.proc.send_signal(signal.SIGTERM)
                except OSError:
                    pass
                break
            time.sleep(0.25)

    def _wait_ready(self, timeout_s: int) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.aborted_reason:
                raise RuntimeError(self.aborted_reason)
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-3000:]
                raise RuntimeError(f"llama-server exited early rc={self.proc.returncode}:\n{tail}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=3) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"llama-server not healthy after {timeout_s}s")

    def chat(
        self,
        messages: List[Dict],
        max_tokens: int,
        temperature: float = 0.0,
        seed: int = 42,
        extra: Optional[Dict] = None,
        timeout_s: int = 300,
    ) -> Dict:
        payload: Dict = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "stream": False,
        }
        if extra:
            payload.update(extra)
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            res = json.loads(r.read().decode("utf-8"))
        res["_wall_s"] = round(time.monotonic() - t0, 4)
        return res

    def metrics(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        try:
            with urllib.request.urlopen(f"{self.base_url}/metrics", timeout=10) as r:
                txt = r.read().decode("utf-8", errors="replace")
            for line in txt.splitlines():
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        out[parts[0]] = float(parts[1])
                    except ValueError:
                        pass
        except Exception:
            pass
        return out

    def stop(self) -> None:
        self._stop.set()
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self._mon.join(timeout=3)
        try:
            self._log_f.close()
        except Exception:
            pass
        time.sleep(1.5)

    def telemetry(self) -> Dict:
        return {
            "peak_vram_mib": round(self.peak_vram_mib, 1),
            "peak_rss_gib": round(self.peak_rss_gib, 2),
            "proc_vmswap_mib": round(self.max_proc_vmswap_mib, 1),
            "peak_swap_delta_mib": round(self.peak_swap_delta_mib, 1),
            "idle_after_mib": round(read_vram_mib(), 1),
            "aborted_reason": self.aborted_reason,
        }


def make_filler_prompt(target_tokens: int, slot_tag: str) -> List[Dict]:
    # ~100 tokens per paragraph of distinct technical prose so prompt length lands close to target_tokens.
    unit = (
        "Subsystem note [{tag} #{i:04d}]: The memory controller schedules burst reads across eight channels "
        "with bank-group interleaving to amortize row-activation latency during streaming scans. "
        "Telemetry counters record cache-line eviction rate, queue occupancy, and command latency quantiles.\n"
    )
    # Approximate ~47 tokens per unit -> calibrate dynamically if needed using /tokenize later.
    n_units = max(1, int(target_tokens / 48))
    body = "".join(unit.format(tag=slot_tag, i=i) for i in range(n_units))
    msg = (
        f"You are reviewing an archival hardware log ({slot_tag}).\n"
        f"{body}\n"
        "Now write a detailed Python module implementing a bounded LRU cache with TTL expiration, "
        "thread safety, type hints, docstrings, and unit tests. Output code directly."
    )
    return [{"role": "user", "content": msg}]


def tokenize_len(srv: TrackedServer, messages: List[Dict]) -> int:
    # Apply chat template via /apply-template if available, else approximate.
    req = urllib.request.Request(
        f"{srv.base_url}/apply-template",
        data=json.dumps({"messages": messages, "chat_template_kwargs": {"enable_thinking": False}}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            prompt_str = json.loads(r.read().decode("utf-8"))["prompt"]
    except Exception:
        prompt_str = messages[0]["content"]
    treq = urllib.request.Request(
        f"{srv.base_url}/tokenize",
        data=json.dumps({"content": prompt_str}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(treq, timeout=30) as r:
        toks = json.loads(r.read().decode("utf-8"))["tokens"]
    return len(toks)


def make_exact_prompt(srv: TrackedServer, target_tokens: int, slot_tag: str) -> Tuple[List[Dict], int]:
    # Build filler calibrated to hit within ~1% of target_tokens.
    unit = (
        "Subsystem note [{tag} #{i:04d}]: The memory controller schedules burst reads across eight channels "
        "with bank-group interleaving to amortize row-activation latency during streaming scans. "
        "Telemetry counters record cache-line eviction rate, queue occupancy, and command latency quantiles.\n"
    )
    header = f"You are reviewing an archival hardware log ({slot_tag}).\n"
    footer = (
        "\nNow write a detailed Python module implementing a bounded LRU cache with TTL expiration, "
        "thread safety, type hints, docstrings, and unit tests. Output code directly."
    )
    probe_n = 10
    probe_msgs = [{"role": "user", "content": header + "".join(unit.format(tag=slot_tag, i=i) for i in range(probe_n)) + footer}]
    base_msgs = [{"role": "user", "content": header + footer}]
    n_probe = tokenize_len(srv, probe_msgs)
    n_base = tokenize_len(srv, base_msgs)
    tok_per_unit = max(1.0, (n_probe - n_base) / probe_n)
    n_units = max(1, int(round((target_tokens - n_base) / tok_per_unit)))
    msgs = [{"role": "user", "content": header + "".join(unit.format(tag=slot_tag, i=i) for i in range(n_units)) + footer}]
    actual = tokenize_len(srv, msgs)
    return msgs, actual


def step_startup() -> None:
    print("=== Step 2: startup tensor/KV/RS allocation audit ===", flush=True)
    log_path = OUT_DIR / "server_startup_opt17.log"
    srv = TrackedServer([], log_path)
    try:
        r = srv.chat([{"role": "user", "content": "Say OK."}], max_tokens=16, extra={"chat_template_kwargs": {"enable_thinking": False}})
        pred_n = r.get("timings", {}).get("predicted_n")
        print(f"  smoke pred_n={pred_n}", flush=True)
    finally:
        srv.stop()
    tel = srv.telemetry()
    pat = re.compile(r"indexer|kv_size|VRAM|buffer size|compute buffer|recurrent|\bRS\b|type_k|type_v|llama_kv_cache|llama_memory|n_rs|n_seq|KV self", re.IGNORECASE)
    extracted = [line for line in log_path.read_text(errors="replace").splitlines() if pat.search(line)]
    (OUT_DIR / "server_startup_extract.txt").write_text("\n".join(extracted) + "\n")
    (OUT_DIR / "server_startup_telemetry.json").write_text(json.dumps(tel, indent=2) + "\n")
    print(f"  extracted {len(extracted)} lines | telemetry={tel}", flush=True)
    for line in extracted[:60]:
        print("   ", line, flush=True)


def step_c2_long() -> None:
    print("=== Step 3a: Track 20A uninstrumented c=2 long-context baseline ===", flush=True)
    log_path = OUT_DIR / "c2_longctx_server.log"
    srv = TrackedServer([], log_path)
    results: Dict = {"depths": {}, "asymmetric": {}}
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    try:
        # Warmup
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(srv.chat, [{"role": "user", "content": "Say ready."}], 16, 0.0, 42, extra, 120)
            f1 = ex.submit(srv.chat, [{"role": "user", "content": "Say ready."}], 16, 0.0, 43, extra, 120)
            f0.result()
            f1.result()

        for d in (16384, 32768):
            m0, t0_n = make_exact_prompt(srv, d, f"S0_D{d}")
            m1, t1_n = make_exact_prompt(srv, d, f"S1_D{d}")
            # Note: different tags ensure distinct KV prefixes (no shared prefix shortcut).
            # Make runs with cache_prompt=False so every iteration actually exercises full prefill/decode? No:
            # First run prefills both; second warm run uses fresh unique tag for prefill OR reuses prompt for pure decode.
            # We want BOTH slots locked in decode simultaneously: run 2 warm iterations with identical lengths & fresh decode seeds.
            iters = []
            for it in range(2):
                m0_it, n0 = make_exact_prompt(srv, d, f"S0_D{d}_R{it}")
                m1_it, n1 = make_exact_prompt(srv, d, f"S1_D{d}_R{it}")
                with ThreadPoolExecutor(max_workers=2) as ex:
                    tw0 = time.monotonic()
                    f0 = ex.submit(srv.chat, m0_it, 128, 0.0, 42 + it, extra, 360)
                    f1 = ex.submit(srv.chat, m1_it, 128, 0.0, 142 + it, extra, 360)
                    r0, r1 = f0.result(), f1.result()
                    wall_s = time.monotonic() - tw0
                tim0, tim1 = r0.get("timings", {}), r1.get("timings", {})
                pn0, pn1 = int(tim0.get("predicted_n", 0) or 0), int(tim1.get("predicted_n", 0) or 0)
                pm0, pm1 = float(tim0.get("predicted_ms", 0.0) or 0.0), float(tim1.get("predicted_ms", 0.0) or 0.0)
                agg_tg = 1000.0 * (pn0 + pn1) / max(pm0, pm1) if max(pm0, pm1) > 0 else 0.0
                rec = {
                    "iter": it,
                    "wall_s": round(wall_s, 3),
                    "s0_prompt_n": tim0.get("prompt_n"),
                    "s1_prompt_n": tim1.get("prompt_n"),
                    "s0_pp_tps": round(float(tim0.get("prompt_per_second", 0.0) or 0.0), 2),
                    "s1_pp_tps": round(float(tim1.get("prompt_per_second", 0.0) or 0.0), 2),
                    "s0_pred_n": pn0,
                    "s1_pred_n": pn1,
                    "s0_tg_tps": round(float(tim0.get("predicted_per_second", 0.0) or 0.0), 2),
                    "s1_tg_tps": round(float(tim1.get("predicted_per_second", 0.0) or 0.0), 2),
                    "mean_stream_tg": round((float(tim0.get("predicted_per_second", 0.0) or 0.0) + float(tim1.get("predicted_per_second", 0.0) or 0.0)) / 2.0, 2),
                    "agg_tg_tps": round(agg_tg, 2),
                }
                iters.append(rec)
                print(f"  [c2 d={d} r={it}] s0=({rec['s0_prompt_n']}p/{rec['s0_tg_tps']}t/s) s1=({rec['s1_prompt_n']}p/{rec['s1_tg_tps']}t/s) agg={rec['agg_tg_tps']}t/s", flush=True)
            results["depths"][str(d)] = {
                "target_tokens": d,
                "prompt_tokens_s0": t0_n,
                "prompt_tokens_s1": t1_n,
                "mean_stream_tg": round(sum(x["mean_stream_tg"] for x in iters) / len(iters), 2),
                "mean_agg_tg": round(sum(x["agg_tg_tps"] for x in iters) / len(iters), 2),
                "iters": iters,
            }

        # Asymmetric check: slot0 d=49152 (pre-filled) + slot1 d=16384 concurrent decode
        m_a0, na0 = make_exact_prompt(srv, 49152, "ASYM_49K")
        m_a1, na1 = make_exact_prompt(srv, 16384, "ASYM_16K")
        # Prefill 49K first so we test concurrent decode overlap cleanly? Even better: run both with same prompt reuse.
        srv.chat(m_a0, 4, 0.0, 42, {**extra, "id_slot": 0, "cache_prompt": True}, 360)
        srv.chat(m_a1, 4, 0.0, 43, {**extra, "id_slot": 1, "cache_prompt": True}, 360)
        with ThreadPoolExecutor(max_workers=2) as ex:
            tw0 = time.monotonic()
            f0 = ex.submit(srv.chat, m_a0, 128, 0.0, 50, {**extra, "id_slot": 0, "cache_prompt": True}, 360)
            f1 = ex.submit(srv.chat, m_a1, 128, 0.0, 51, {**extra, "id_slot": 1, "cache_prompt": True}, 360)
            r0, r1 = f0.result(), f1.result()
            wall_s = time.monotonic() - tw0
        tim0, tim1 = r0.get("timings", {}), r1.get("timings", {})
        pn0, pn1 = int(tim0.get("predicted_n", 0) or 0), int(tim1.get("predicted_n", 0) or 0)
        pm0, pm1 = float(tim0.get("predicted_ms", 0.0) or 0.0), float(tim1.get("predicted_ms", 0.0) or 0.0)
        results["asymmetric"]["49k_16k"] = {
            "wall_s": round(wall_s, 3),
            "s0_ctx": na0,
            "s1_ctx": na1,
            "s0_cache_n": tim0.get("cache_n"),
            "s1_cache_n": tim1.get("cache_n"),
            "s0_tg_tps": round(float(tim0.get("predicted_per_second", 0.0) or 0.0), 2),
            "s1_tg_tps": round(float(tim1.get("predicted_per_second", 0.0) or 0.0), 2),
            "agg_tg_tps": round(1000.0 * (pn0 + pn1) / max(pm0, pm1), 2) if max(pm0, pm1) > 0 else 0.0,
        }
        print(f"  [c2 asym 49K+16K] s0={results['asymmetric']['49k_16k']['s0_tg_tps']}t/s s1={results['asymmetric']['49k_16k']['s1_tg_tps']}t/s agg={results['asymmetric']['49k_16k']['agg_tg_tps']}t/s", flush=True)
    finally:
        srv.stop()
    results["telemetry"] = srv.telemetry()
    (OUT_DIR / "c2_longctx_opt17.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"  wrote c2_longctx_opt17.json | telemetry={results['telemetry']}", flush=True)


def parse_perf_log(text: str) -> Dict:
    # ggml-vulkan perf logger emits lines like:
    #   OP_NAME  count  total_ms  ... OR per-op summary blocks on exit / interval.
    # Capture raw lines matching key ops + any summary header so we don't lose formatting details.
    op_totals: Dict[str, Dict[str, float]] = {}
    raw_lines: List[str] = []
    # Match typical ggml-vulkan perf logger line: "  OP_NAME: 123.45 us (N calls)" or table rows
    # Store lines containing key op names or summary markers.
    key_pat = re.compile(
        r"LIGHTNING_INDEXER|TOP_K_MASK|TOP_K|FLASH_ATTN|fa_sparse|tkm_fa|topk_multiwg|GDP_GDN|GATED_DELTA|MUL_MAT_ID|MUL_MAT|total|step|ms|us",
        re.IGNORECASE,
    )
    for line in text.splitlines():
        if key_pat.search(line):
            raw_lines.append(line)
    # Try parsing ggml-vulkan standard perf table format: "<op> ... <calls> ... <time>"
    row_re = re.compile(r"^\s*([A-Z0-9_]+)\s+\(?\s*([0-9]+)\s*(?:calls|x)?\)?\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)\s*(us|ms|s)\b")
    for line in text.splitlines():
        m = row_re.match(line)
        if m:
            op, cnt_s, val_s, unit = m.groups()
            us = float(val_s) * (1.0 if unit == "us" else 1000.0 if unit == "ms" else 1e6)
            entry = op_totals.setdefault(op, {"calls": 0.0, "total_us": 0.0})
            entry["calls"] += float(cnt_s)
            entry["total_us"] += us
    return {
        "parsed_ops": op_totals,
        "has_top_k_mask": any("TOP_K_MASK" in l for l in raw_lines),
        "has_fa_sparse_compact": any("fa_sparse_compact" in l.lower() for l in raw_lines),
        "raw_matching_line_count": len(raw_lines),
        "raw_tail": raw_lines[-80:],
    }


def step_c2_perf() -> None:
    print("=== Step 3b: Track 20A PERF_LOGGER_CONCURRENT=1 at c=2 d=16384 & d=32768 ===", flush=True)
    summary: Dict = {}
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    for d in (16384, 32768):
        log_path = OUT_DIR / f"perf_c2_d{d}.log"
        # Two separate phases? First prefill with unlogged server won't persist KV across restart,
        # so prefill 4 tokens (populates KV), wait briefly, then run 32 concurrent decode tokens.
        # Note: PERF_LOGGER prints cumulative stats OR per-graph stats when flushed.
        env_perf = {
            "GGML_VK_PERF_LOGGER": "1",
            "GGML_VK_PERF_LOGGER_CONCURRENT": "1",
            "GGML_VK_PERF_LOGGER_FREQUENCY": "10",
        }
        srv = TrackedServer([], log_path, extra_env=env_perf)
        try:
            m0, n0 = make_exact_prompt(srv, d, f"PERF_S0_D{d}")
            m1, n1 = make_exact_prompt(srv, d, f"PERF_S1_D{d}")
            # Populate both slots' KV caches first
            srv.chat(m0, 4, 0.0, 42, {**extra, "id_slot": 0, "cache_prompt": True}, 360)
            srv.chat(m1, 4, 0.0, 43, {**extra, "id_slot": 1, "cache_prompt": True}, 360)
            # Mark boundary in log? Can't write into server's open fd safely; record byte offset instead!
            prefill_bytes = log_path.stat().st_size if log_path.exists() else 0
            # Run 32 pure n=2 concurrent decode tokens (cache hit on both slots)
            with ThreadPoolExecutor(max_workers=2) as ex:
                f0 = ex.submit(srv.chat, m0, 32, 0.0, 100, {**extra, "id_slot": 0, "cache_prompt": True}, 360)
                f1 = ex.submit(srv.chat, m1, 32, 0.0, 101, {**extra, "id_slot": 1, "cache_prompt": True}, 360)
                r0, r1 = f0.result(), f1.result()
            tim0, tim1 = r0.get("timings", {}), r1.get("timings", {})
            print(f"  [perf c2 d={d}] decode cache_n=({tim0.get('cache_n')},{tim1.get('cache_n')}) tg=({tim0.get('predicted_per_second',0):.2f},{tim1.get('predicted_per_second',0):.2f})", flush=True)
        finally:
            srv.stop()
        full_bytes = log_path.read_bytes() if log_path.exists() else b""
        decode_text = full_bytes[prefill_bytes:].decode("utf-8", errors="replace")
        (OUT_DIR / f"perf_c2_d{d}_decode_only.log").write_text(decode_text)
        summary[str(d)] = {
            "prompt_tokens_s0": n0,
            "prompt_tokens_s1": n1,
            "prefill_log_bytes": prefill_bytes,
            "total_log_bytes": len(full_bytes),
            "decode_timings": {"s0": tim0, "s1": tim1},
            "decode_perf": parse_perf_log(decode_text),
            "telemetry": srv.telemetry(),
        }
        print(f"  [perf c2 d={d}] decode_bytes={len(full_bytes) - prefill_bytes} tel={summary[str(d)]['telemetry']}", flush=True)
    (OUT_DIR / "c2_perf_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("  wrote c2_perf_summary.json", flush=True)


def run_ngram_leg(name: str, spec_args: List[str], baseline_shas: Optional[Dict[str, str]]) -> Dict:
    print(f"  --- ngram leg: {name} args={spec_args} ---", flush=True)
    log_path = OUT_DIR / f"ngram_{name}.log"
    rec: Dict = {"name": name, "spec_args": spec_args, "ok": False}
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    try:
        srv = TrackedServer(spec_args, log_path, abort_vram_mib=32300.0)
    except Exception as e:
        rec["error"] = str(e)[:1000]
        rec["idle_after_mib"] = round(read_vram_mib(), 1)
        print(f"    [{name}] STARTUP FAILED: {str(e)[:200]}", flush=True)
        return rec
    try:
        # Warmup
        srv.chat([{"role": "user", "content": "Say ready."}], 8, 0.0, 42, extra, 120)
        m_before = srv.metrics()

        # (a) Deterministic code-edit / refactor prompt
        r_ce = srv.chat(CODE_EDIT_PROMPT, 512, 0.0, 42, extra, 300)
        m_after_ce = srv.metrics()
        tim_ce = r_ce.get("timings", {}) or {}
        txt_ce = (r_ce["choices"][0]["message"].get("content") or "")
        sha_ce = hashlib.sha256(txt_ce.encode("utf-8")).hexdigest()
        ce_drafts = m_after_ce.get("llamacpp:spec_decode_num_drafts_total", 0.0) - m_before.get("llamacpp:spec_decode_num_drafts_total", 0.0)
        ce_draft_tok = m_after_ce.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0) - m_before.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0)
        ce_acc_tok = m_after_ce.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0) - m_before.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0)

        # (b) canon5 d0
        canon_recs = []
        canon_shas: Dict[str, str] = {}
        m_before_c5 = m_after_ce
        for pname, msgs in PROMPTS:
            r = srv.chat(msgs, 256, 0.0, 42, extra, 240)
            tim = r.get("timings", {}) or {}
            txt = (r["choices"][0]["message"].get("content") or "")
            sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            canon_shas[pname] = sha
            canon_recs.append({
                "prompt": pname,
                "predicted_n": tim.get("predicted_n"),
                "predicted_per_second": round(float(tim.get("predicted_per_second", 0.0) or 0.0), 2),
                "draft_n": tim.get("draft_n"),
                "draft_n_accepted": tim.get("draft_n_accepted"),
                "sha": sha,
                "sha_match_base": (baseline_shas.get(pname) == sha) if baseline_shas else True,
            })
        m_after_c5 = srv.metrics()
        c5_drafts = m_after_c5.get("llamacpp:spec_decode_num_drafts_total", 0.0) - m_before_c5.get("llamacpp:spec_decode_num_drafts_total", 0.0)
        c5_draft_tok = m_after_c5.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0) - m_before_c5.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0)
        c5_acc_tok = m_after_c5.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0) - m_before_c5.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0)

        all_shas = {"code_edit_big": sha_ce, **canon_shas}
        rec.update({
            "ok": True,
            "code_edit": {
                "predicted_n": tim_ce.get("predicted_n"),
                "predicted_per_second": round(float(tim_ce.get("predicted_per_second", 0.0) or 0.0), 2),
                "wall_s": r_ce.get("_wall_s"),
                "draft_n": tim_ce.get("draft_n"),
                "draft_n_accepted": tim_ce.get("draft_n_accepted"),
                "metrics_drafts": ce_drafts,
                "metrics_draft_tokens": ce_draft_tok,
                "metrics_accepted_tokens": ce_acc_tok,
                "accept_rate": round(ce_acc_tok / ce_draft_tok, 4) if ce_draft_tok > 0 else 0.0,
                "sha": sha_ce,
                "sha_match_base": (baseline_shas.get("code_edit_big") == sha_ce) if baseline_shas else True,
            },
            "canon5": {
                "mean_tg_tps": round(sum(x["predicted_per_second"] for x in canon_recs) / len(canon_recs), 2),
                "metrics_drafts": c5_drafts,
                "metrics_draft_tokens": c5_draft_tok,
                "metrics_accepted_tokens": c5_acc_tok,
                "accept_rate": round(c5_acc_tok / c5_draft_tok, 4) if c5_draft_tok > 0 else 0.0,
                "sha_matches": sum(1 for x in canon_recs if x["sha_match_base"]),
                "prompts": canon_recs,
            },
            "all_shas": all_shas,
        })
    except Exception as e:
        rec["error"] = str(e)[:1000]
    finally:
        srv.stop()
    rec["telemetry"] = srv.telemetry()
    pat = re.compile(r"spec|ngram|draft|n_rs|recurrent|KV|VRAM|buffer size|compute buffer|error|warn", re.IGNORECASE)
    rec["log_snippets"] = [l for l in log_path.read_text(errors="replace").splitlines() if pat.search(l)][:40]
    if rec.get("ok"):
        print(
            f"    [{name}] ce={rec['code_edit']['predicted_per_second']}t/s (acc={rec['code_edit']['metrics_accepted_tokens']:.0f}/{rec['code_edit']['metrics_draft_tokens']:.0f}, sha={rec['code_edit']['sha_match_base']}) "
            f"| c5={rec['canon5']['mean_tg_tps']}t/s (acc={rec['canon5']['metrics_accepted_tokens']:.0f}/{rec['canon5']['metrics_draft_tokens']:.0f}, shas={rec['canon5']['sha_matches']}/5) "
            f"| vram={rec['telemetry']['peak_vram_mib']} swap={rec['telemetry']['proc_vmswap_mib']}",
            flush=True,
        )
    else:
        print(f"    [{name}] ERROR: {rec.get('error', '')[:200]} | tel={rec['telemetry']}", flush=True)
    return rec


def step_ngram() -> None:
    print("=== Step 4: Built-in draftless ngram speculation screen (2x64K) ===", flush=True)
    legs = [
        ("baseline", ["--spec-type", "none"]),
        ("ngram_simple_n12_m6", ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "12", "--spec-ngram-simple-size-m", "6", "--spec-ngram-simple-min-hits", "1"]),
        ("ngram_simple_n8_m6", ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "8", "--spec-ngram-simple-size-m", "6", "--spec-ngram-simple-min-hits", "1"]),
        ("ngram_mod_n12_m6", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "6", "--spec-ngram-mod-n-match", "12"]),
        ("ngram_cache_m6", ["--spec-type", "ngram-cache", "--spec-draft-n-min", "4", "--spec-draft-n-max", "6"]),
    ]
    out: Dict = {"legs": {}}
    base_shas: Optional[Dict[str, str]] = None
    for name, args in legs:
        rec = run_ngram_leg(name, args, base_shas)
        if name == "baseline" and rec.get("ok"):
            base_shas = rec.get("all_shas")
        rec.pop("all_shas", None)
        out["legs"][name] = rec
    (OUT_DIR / "ngram_screen_opt17.json").write_text(json.dumps(out, indent=2) + "\n")
    print("  wrote ngram_screen_opt17.json", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["startup", "c2-long", "c2-perf", "ngram", "all"])
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.cmd in ("startup", "all"):
        step_startup()
    if args.cmd in ("c2-long", "all"):
        step_c2_long()
    if args.cmd in ("c2-perf", "all"):
        step_c2_perf()
    if args.cmd in ("ngram", "all"):
        step_ngram()


if __name__ == "__main__":
    main()
