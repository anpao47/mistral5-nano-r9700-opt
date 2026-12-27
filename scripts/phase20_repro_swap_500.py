#!/usr/bin/env python3
"""Isolated llama-swap repro (127.0.0.1:18081) for mod_nm12_m3 HTTP 500 (leaves live :8000 untouched)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
REPO_ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from phase20_gate4_soak_spec import WORKLOADS, build_deep32k_workload  # noqa: E402

BIN_DIR = REPO_ROOT / "builds/mistral5-nano-opt18-rc1/bin"
MODEL = "/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"
SWAP_CFG = Path("/tmp/p20_swap_repro.yaml")
PROXY_LOG = REPO_ROOT / "runs/phase20/repro_swap_proxy.log"
SERVER_LOG = REPO_ROOT / "runs/phase20/repro_swap_server.log"
OUT_JSON = REPO_ROOT / "runs/phase20/repro_swap_500.json"
LISTEN = "127.0.0.1:18081"
BASE_URL = "http://" + LISTEN
MODEL_ID = "mistral5-nano-max"
VRAM_CEIL_MIB = 32580.0
SYS_SWAP_CEIL_MIB = 200.0
MAX_RUN_S = 1200.0


def read_vram_mib() -> float:
    return int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) / 1048576.0


def read_swap_used_mib() -> float:
    tot = free = 0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("SwapTotal:"):
            tot = int(line.split()[1])
        elif line.startswith("SwapFree:"):
            free = int(line.split()[1])
    return (tot - free) / 1024.0


def find_repro_llama_server_pid() -> int | None:
    marker = str(SERVER_LOG)
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().decode("utf-8", "replace")
            if marker in cmd and "llama-server" in cmd:
                return int(d.name)
        except OSError:
            continue
    return None


def read_proc_vmswap_mib(pid: int) -> float:
    try:
        for line in Path("/proc/%d/status" % pid).read_text().splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def wait_gpu_idle(timeout_s: float = 180.0) -> float:
    t0 = time.monotonic()
    v = read_vram_mib()
    while v >= 500.0:
        if time.monotonic() - t0 > timeout_s:
            raise TimeoutError("GPU did not drop below 500 MiB within %.0fs (current=%.1f MiB)" % (timeout_s, v))
        time.sleep(2.0)
        v = read_vram_mib()
    return v


def post_chat(msgs, kw, timeout_s: int = 300):
    payload = {"model": MODEL_ID, "messages": msgs, **kw}
    req = urllib.request.Request(
        BASE_URL + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read()), None, None
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        return None, e.code, body
    except Exception as e:
        return None, -1, "%s: %s" % (type(e).__name__, e)


def fmt_resp(r: dict) -> str:
    t = r.get("timings") or {}
    return "tg=%.1f dn=%s da=%s pn=%s cn=%s" % (
        float(t.get("predicted_per_second", 0.0) or 0.0),
        t.get("draft_n"),
        t.get("draft_n_accepted"),
        t.get("prompt_n"),
        t.get("cache_n"),
    )


def main() -> None:
    PROXY_LOG.parent.mkdir(parents=True, exist_ok=True)
    SERVER_LOG.unlink(missing_ok=True)
    print("Waiting for card1 VRAM < 500 MiB (current=%.1f MiB)..." % read_vram_mib(), flush=True)
    v_start = wait_gpu_idle(180.0)
    print(
        "card1 idle at %.1f MiB; starting isolated llama-swap on %s (max_run=%.0fs, vram_ceil=%.1f)"
        % (v_start, LISTEN, MAX_RUN_S, VRAM_CEIL_MIB),
        flush=True,
    )

    cfg_text = (
        "healthCheckTimeout: 300\n"
        "logLevel: debug\n"
        "models:\n"
        "  mistral5-nano-max:\n"
        "    ttl: 600\n"
        "    env:\n"
        "    - LD_LIBRARY_PATH=" + str(BIN_DIR) + "\n"
        "    cmd: " + str(BIN_DIR / "llama-server")
        + " -m " + MODEL
        + " --alias mistral5-nano-max --device Vulkan1 --split-mode none -ngl 999 --fit off"
        + " -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on"
        + " -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0"
        + " --slot-prompt-similarity 0.50 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32"
        + " --backend-sampling --spec-type ngram-mod --spec-ngram-mod-n-min 2"
        + " --spec-ngram-mod-n-max 3 --spec-ngram-mod-n-match 12"
        + " --reasoning-budget 16384"
        + ' --reasoning-budget-message "Thinking budget reached. Provide the final answer now."'
        + " --metrics --no-webui --no-webui-mcp-proxy"
        + " --log-file " + str(SERVER_LOG)
        + " --host 127.0.0.1 --port ${PORT}\n"
    )
    SWAP_CFG.write_text(cfg_text)

    deep_msgs, deep_kw, deep_needle = build_deep32k_workload()

    proxy_f = PROXY_LOG.open("w")
    swap_proc = subprocess.Popen(
        ["/home/<user>/.local/bin/llama-swap", "--listen", LISTEN, "--config", str(SWAP_CFG)],
        stdout=proxy_f,
        stderr=subprocess.STDOUT,
    )

    sw0 = read_swap_used_mib()
    peak_vram = [read_vram_mib()]
    peak_swap_delta = [0.0]
    max_vmswap = [0.0]
    vram_samples: list[list[float]] = []
    abort_reason: list[str] = []
    stop_mon = threading.Event()
    t_mon0 = time.monotonic()

    def mon_loop() -> None:
        last_sample = -999.0
        while not stop_mon.is_set():
            v = read_vram_mib()
            if v > peak_vram[0]:
                peak_vram[0] = v
            sd = read_swap_used_mib() - sw0
            if sd > peak_swap_delta[0]:
                peak_swap_delta[0] = sd
            spid = find_repro_llama_server_pid()
            if spid is not None:
                ps = read_proc_vmswap_mib(spid)
                if ps > max_vmswap[0]:
                    max_vmswap[0] = ps
                if ps > 0.0:
                    abort_reason.append("proc_vmswap:%.1f" % ps)
                    stop_mon.set()
            el = time.monotonic() - t_mon0
            if el - last_sample >= 15.0:
                vram_samples.append([round(el, 1), round(v, 1), round(peak_vram[0], 1)])
                last_sample = el
            if v >= VRAM_CEIL_MIB:
                abort_reason.append("vram_ceil:%.1f" % v)
                stop_mon.set()
            if sd > SYS_SWAP_CEIL_MIB:
                abort_reason.append("sys_swap_ceil:%.1f" % sd)
                stop_mon.set()
            stop_mon.wait(0.5)

    mt = threading.Thread(target=mon_loop, daemon=True)
    mt.start()

    reproduced = False
    hit_cycle = None
    err_code = None
    err_body = None
    err_pair = None
    reqs = 0
    c2_waves = 0
    deep_hits = 0
    deep_runs = 0
    t0 = time.monotonic()

    try:
        # Wait for llama-swap HTTP listener
        tw = time.monotonic()
        while time.monotonic() - tw < 30.0:
            if swap_proc.poll() is not None:
                raise RuntimeError("llama-swap exited early rc=%d" % swap_proc.returncode)
            try:
                with urllib.request.urlopen(BASE_URL + "/v1/models", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.3)
        else:
            raise TimeoutError("llama-swap /v1/models timeout")

        print("llama-swap up; running exact soak warmup (triggers cold load)...", flush=True)
        for idx in (0, 4, 1):
            wn, msgs, kw = WORKLOADS[idx]
            r, ec, eb = post_chat(msgs, kw)
            reqs += 1
            if ec is not None:
                reproduced, hit_cycle, err_code, err_body, err_pair = True, "warmup", ec, eb, wn
                print("  [warm %s REPRODUCED!] code=%s body=%s" % (wn, ec, eb), flush=True)
                break
            print("  [warm %s] %s cur=%.1f pk=%.1f" % (wn, fmt_resp(r), read_vram_mib(), peak_vram[0]), flush=True)

        if not reproduced and not abort_reason:
            print("=== Exact soak rotation through llama-swap (max %.0fs) ===" % MAX_RUN_S, flush=True)
            t0 = time.monotonic()
            with ThreadPoolExecutor(max_workers=2) as ex:
                i = 0
                while not abort_reason and (time.monotonic() - t0) < MAX_RUN_S:
                    if i % 12 == 11:
                        r, ec, eb = post_chat(deep_msgs, deep_kw, timeout_s=300)
                        reqs += 1
                        deep_runs += 1
                        if ec is not None:
                            reproduced, hit_cycle, err_code, err_body, err_pair = True, i, ec, eb, "deep32k"
                            print("  [i=%3d REPRODUCED! deep32k] code=%s body=%s cur=%.1f pk=%.1f" % (i, ec, eb, read_vram_mib(), peak_vram[0]), flush=True)
                            break
                        content = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                        hit = deep_needle in content
                        if hit:
                            deep_hits += 1
                        print("  [i=%3d deep32k] hit=%s %s cur=%.1f pk=%.1f t=%.0fs" % (i, hit, fmt_resp(r), read_vram_mib(), peak_vram[0], time.monotonic() - t0), flush=True)
                    elif i % 4 == 3:
                        w0_name, m0, k0 = WORKLOADS[i % len(WORKLOADS)]
                        w1_name, m1, k1 = WORKLOADS[(i + 1) % len(WORKLOADS)]
                        f0 = ex.submit(post_chat, m0, k0)
                        f1 = ex.submit(post_chat, m1, k1)
                        (r0, ec0, eb0), (r1, ec1, eb1) = f0.result(), f1.result()
                        reqs += 2
                        c2_waves += 1
                        if ec0 is not None or ec1 is not None:
                            reproduced = True
                            hit_cycle = i
                            err_pair = "%s+%s" % (w0_name, w1_name)
                            err_code = ec0 if ec0 is not None else ec1
                            err_body = eb0 if ec0 is not None else eb1
                            print("  [i=%3d REPRODUCED! %s] code=%s body=%s cur=%.1f pk=%.1f" % (i, err_pair, err_code, err_body, read_vram_mib(), peak_vram[0]), flush=True)
                            break
                        if c2_waves % 4 == 1:
                            print("  [i=%3d c2 %s+%s] r0=[%s] r1=[%s] cur=%.1f pk=%.1f t=%.0fs" % (i, w0_name, w1_name, fmt_resp(r0), fmt_resp(r1), read_vram_mib(), peak_vram[0], time.monotonic() - t0), flush=True)
                    else:
                        w_name, m, k = WORKLOADS[i % len(WORKLOADS)]
                        r, ec, eb = post_chat(m, k)
                        reqs += 1
                        if ec is not None:
                            reproduced, hit_cycle, err_code, err_body, err_pair = True, i, ec, eb, w_name
                            print("  [i=%3d REPRODUCED! %s] code=%s body=%s" % (i, w_name, ec, eb), flush=True)
                            break
                    i += 1
    finally:
        stop_mon.set()
        mt.join(timeout=2)
        if swap_proc.poll() is None:
            swap_proc.terminate()
            try:
                swap_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                swap_proc.kill()
                swap_proc.wait(timeout=5)
        # Ensure our isolated child llama-server exited cleanly too
        spid = find_repro_llama_server_pid()
        if spid is not None:
            try:
                os.kill(spid, 15)
                time.sleep(2.0)
            except OSError:
                pass
        proxy_f.flush()
        proxy_f.close()
        SWAP_CFG.unlink(missing_ok=True)

    time.sleep(2.0)
    idle_after = round(read_vram_mib(), 1)
    proxy_lines = PROXY_LOG.read_text(errors="replace").splitlines() if PROXY_LOG.exists() else []
    srv_lines = SERVER_LOG.read_text(errors="replace").splitlines() if SERVER_LOG.exists() else []
    pat = re.compile(r"ERR|WRN|500|fail|decode|oom|alloc|exception|assert|abort|error|warn", re.I)
    srv_err_lines = [ln for ln in srv_lines if pat.search(ln)]
    proxy_err_lines = [ln for ln in proxy_lines if pat.search(ln)]

    res = {
        "reproduced": reproduced,
        "cycle": hit_cycle,
        "pair": err_pair,
        "error_code": err_code,
        "error_body": err_body,
        "abort_reason": abort_reason,
        "requests": reqs,
        "c2_waves": c2_waves,
        "deep32k_hits": deep_hits,
        "deep32k_runs": deep_runs,
        "peak_vram_mib": round(peak_vram[0], 1),
        "peak_swap_delta_mib": round(peak_swap_delta[0], 1),
        "max_proc_vmswap_mib": round(max_vmswap[0], 1),
        "idle_after_mib": idle_after,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "vram_samples": vram_samples,
        "proxy_err_lines_tail": proxy_err_lines[-60:],
        "proxy_log_tail": proxy_lines[-80:],
        "server_err_lines_tail": srv_err_lines[-80:],
        "server_log_tail": srv_lines[-80:],
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print("=== SWAP REPRO SUMMARY ===", flush=True)
    print("reproduced=%s cycle=%s pair=%s error_code=%s abort_reason=%s reqs=%d c2=%d deep=%d/%d" % (
        reproduced, hit_cycle, err_pair, err_code, abort_reason, reqs, c2_waves, deep_hits, deep_runs), flush=True)
    print("error_body=%s" % err_body, flush=True)
    print("peak_vram=%.1f peak_swap_d=%.1f proc_vmswap=%.1f idle_after=%.1f elapsed=%.1fs" % (
        res["peak_vram_mib"], res["peak_swap_delta_mib"], res["max_proc_vmswap_mib"], idle_after, res["elapsed_s"]), flush=True)
    print("=== PROXY ERR LINES (last 20) ===", flush=True)
    for ln in proxy_err_lines[-20:]:
        print(ln, flush=True)
    print("=== SERVER ERR LINES (last 30) ===", flush=True)
    for ln in srv_err_lines[-30:]:
        print(ln, flush=True)


if __name__ == "__main__":
    main()
