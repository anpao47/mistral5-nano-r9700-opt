#!/usr/bin/env python3
"""Shared helpers for Phase 0 llama-server launch, telemetry, and HTTP requests."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
ROCM_PREFIX = REPO_ROOT / ".venv/lib/python3.12/site-packages/_rocm_sdk_devel"
CARD1_VRAM_USED = Path("/sys/class/drm/card1/device/mem_info_vram_used")
CARD1_VRAM_TOTAL = Path("/sys/class/drm/card1/device/mem_info_vram_total")


def read_vram_used_mib() -> float:
    return int(CARD1_VRAM_USED.read_text().strip()) / (1024 * 1024)


def read_swap_used_mib() -> float:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("SwapTotal:", "SwapFree:")):
            k, v = line.split(":")
            info[k] = int(v.strip().split()[0])
    return (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / 1024.0


def read_rss_gib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return 0.0


def wait_idle_vram(max_mib: float = 500.0, timeout_s: int = 30):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        u = read_vram_used_mib()
        if u <= max_mib:
            return u
        time.sleep(1.0)
    raise RuntimeError(f"R9700 card1 VRAM not idle after {timeout_s}s: {read_vram_used_mib():.1f} MiB used")


def build_env(backend: str, extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = os.environ.copy()
    if backend == "hip":
        env["HIP_VISIBLE_DEVICES"] = "0"
        env["LD_LIBRARY_PATH"] = f"{REPO_ROOT}/build-hip/bin:{ROCM_PREFIX}/lib:{ROCM_PREFIX}/lib/llvm/lib"
    elif backend == "vk":
        env["LD_LIBRARY_PATH"] = f"{REPO_ROOT}/build-vk/bin"
    else:
        raise ValueError(f"unknown backend: {backend}")
    if extra_env:
        env.update(extra_env)
    return env


class ServerHandle:
    def __init__(self, proc: subprocess.Popen, log_path: Path, port: int):
        self.proc = proc
        self.log_path = log_path
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.swap_start_mib = read_swap_used_mib()
        self.peak_vram_mib = read_vram_used_mib()
        self.peak_rss_gib = 0.0
        self.peak_swap_delta_mib = 0.0
        self._stop_mon = threading.Event()
        self._mon = threading.Thread(target=self._monitor, daemon=True)
        self._mon.start()

    def _monitor(self):
        while not self._stop_mon.is_set():
            v = read_vram_used_mib()
            if v > self.peak_vram_mib:
                self.peak_vram_mib = v
            r = read_rss_gib(self.proc.pid)
            if r > self.peak_rss_gib:
                self.peak_rss_gib = r
            sd = read_swap_used_mib() - self.swap_start_mib
            if sd > self.peak_swap_delta_mib:
                self.peak_swap_delta_mib = sd
            time.sleep(0.25)

    def wait_ready(self, timeout_s: int = 300):
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-3000:]
                raise RuntimeError(f"llama-server exited early rc={self.proc.returncode}:\n{tail}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=3) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            time.sleep(1.0)
        raise RuntimeError(f"llama-server not healthy after {timeout_s}s")

    def chat(self, messages: List[Dict], max_tokens: int = 256, temperature: float = 0.0,
             seed: int = 42, extra: Optional[Dict] = None, timeout_s: int = 300) -> Dict:
        payload = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "stream": False,
        }
        if extra:
            payload.update(extra)
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            res = json.loads(r.read().decode("utf-8"))
        res["_wall_s"] = round(time.time() - t0, 3)
        return res

    def stop(self):
        self._stop_mon.set()
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self._mon.join(timeout=2)
        time.sleep(1.0)


def start_server(backend: str, args: List[str], log_path: Path, port: int = 18080,
                 extra_env: Optional[Dict[str, str]] = None, wait_timeout: int = 300) -> ServerHandle:
    wait_idle_vram(500.0, 30)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exe = REPO_ROOT / ("build-hip/bin/llama-server" if backend == "hip" else "build-vk/bin/llama-server")
    cmd = [str(exe), "--host", "127.0.0.1", "--port", str(port)] + args
    log_f = open(log_path, "w")
    proc = subprocess.Popen(
        cmd,
        env=build_env(backend, extra_env),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        text=True,
    )
    handle = ServerHandle(proc, log_path, port)
    try:
        handle.wait_ready(timeout_s=wait_timeout)
    except Exception:
        handle.stop()
        log_f.close()
        raise
    return handle
