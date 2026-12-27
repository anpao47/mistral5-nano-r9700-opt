#!/usr/bin/env python3
"""Post-promotion 60-minute guarded soak on live :8000 mistral5-nano-max (opt18-rc1 + mod_nm12_m3)."""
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
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "runs/phase20/gate4/gate4_soak_opt18_rc2_mod_nm12_m3.json"
CFG_PATH = Path(os.environ.get("LLAMA_SWAP_CONFIG", str(Path.home() / ".config/llama-swap/config.yaml")))
BASE_URL = os.environ.get("LLAMA_SWAP_URL", "http://127.0.0.1:8000")
MODEL_ID = "mistral5-nano-max"

DURATION_S = float(sys.argv[1]) if len(sys.argv) > 1 else 3600.0
VRAM_CEIL_MIB = 32400.0
SYS_SWAP_CEIL_MIB = 200.0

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

WORKLOADS = [
    ("probe_mergesort", [{"role": "user", "content": "Write a concise Python merge_sort(arr) implementation with docstring and O(n log n) comment."}], {"max_tokens": 384, "temperature": 0.0, "seed": 42}),
    ("code_edit_json", [{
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
    }], {"max_tokens": 512, "temperature": 0.0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}),
    ("code_lookup", [
        {"role": "user", "content": "Refactor this Python function to add input validation and type hints without changing behavior:\n```python\ndef merge_ranges(xs):\n    xs = sorted(xs)\n    out = []\n    for a, b in xs:\n        if out and a <= out[-1][1]:\n            out[-1] = (out[-1][0], max(out[-1][1], b))\n        else:\n            out.append((a, b))\n    return out\n```"}
    ], {"max_tokens": 256, "temperature": 0.0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}),
    ("json_structured", [{"role": "user", "content": "Return ONLY valid JSON describing an HTTP circuit breaker config with keys failure_threshold, recovery_timeout_s, half_open_max_calls, and fallback_status."}], {"max_tokens": 200, "temperature": 0.0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}),
    ("sampled_code", [{"role": "user", "content": "Explain Python generators vs iterators in 3 concise bullet points with a short example."}], {"max_tokens": 256, "temperature": 0.7, "top_p": 0.95, "top_k": 40, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}),
    ("sampled_reason", [{"role": "user", "content": "A train leaves A at 60 mph and another leaves B (240 miles away) at 60 mph heading toward each other. When do they meet?"}], {"max_tokens": 256, "temperature": 0.6, "top_p": 0.95, "top_k": 64, "seed": 42}),
]


def load_api_key() -> str:
    env_key = os.environ.get("LLAMA_SWAP_API_KEY", "").strip()
    if env_key:
        return env_key
    txt = CFG_PATH.read_text()
    m = re.search(r"apiKeys:\s*\n\s*-\s*(\S+)", txt)
    assert m, "Could not find API key in config.yaml"
    return m.group(1)


def find_llama_server_pid() -> int | None:
    try:
        cg = subprocess.check_output(
            ["systemctl", "--user", "show", "-p", "ControlGroup", "--value", "fleet-inference.service"],
            text=True,
        ).strip()
        if not cg:
            return None
        for p in Path("/sys/fs/cgroup" + cg + "/cgroup.procs").read_text().split():
            try:
                if os.readlink("/proc/%s/exe" % p).endswith("/llama-server"):
                    return int(p)
            except OSError:
                continue
    except Exception:
        pass
    return None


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


def read_proc_status_mib(pid: int) -> tuple[float, float]:
    rss = sw = 0.0
    try:
        for line in Path("/proc/%d/status" % pid).read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024.0
            elif line.startswith("VmSwap:"):
                sw = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return rss, sw


def read_hwmon() -> dict:
    res = {}
    for p in Path("/sys/class/drm/card1/device/hwmon").glob("hwmon*"):
        for name_f in p.glob("temp*_label"):
            lbl = name_f.read_text().strip()
            val_f = name_f.with_name(name_f.name.replace("_label", "_input"))
            if val_f.exists():
                res[lbl] = round(int(val_f.read_text().strip()) / 1000.0, 1)
        ppt_f = p / "power1_average"
        if ppt_f.exists():
            res["PPT"] = round(int(ppt_f.read_text().strip()) / 1e6, 1)
    return res


def build_deep32k_workload():
    unit = (
        "Telemetry node checks channel refresh timing, queue depth, DRAM bank intervals, "
        "and cache coherence metrics during steady scanning.\n"
    )
    needle_code = "749203"
    n_lines = 32000 // 23
    half = n_lines // 2
    txt = (
        "Context archive:\n"
        + (unit * half)
        + ("Special verification passkey: %s.\n" % needle_code)
        + (unit * half)
        + "\nWhat is the 6-digit verification passkey in the archive? Reply with only the 6 digits."
    )
    msgs = [{"role": "user", "content": txt}]
    kw = {
        "max_tokens": 32,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    return msgs, kw, needle_code


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    api_key = load_api_key()
    hdrs = {"Authorization": "Bearer " + api_key, "Content-Type": "application/json"}

    def post_chat(msgs, kw, timeout_s: int = 300) -> dict:
        payload = {"model": MODEL_ID, "messages": msgs, **kw}
        req = urllib.request.Request(
            BASE_URL + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers=hdrs,
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            raise RuntimeError("HTTP %d: %s" % (e.code, body[:600]))

    deep_msgs, deep_kw, deep_needle = build_deep32k_workload()

    # Warmup ARGMAX, TOPK, and ngram-mod drafting before starting monitor baseline
    post_chat(WORKLOADS[0][1], WORKLOADS[0][2])
    post_chat(WORKLOADS[4][1], WORKLOADS[4][2])
    post_chat(WORKLOADS[1][1], WORKLOADS[1][2])

    init_pid = find_llama_server_pid()
    assert init_pid is not None, "Could not locate live llama-server PID in fleet-inference.service"
    sw0 = read_swap_used_mib()
    peak_vram = [read_vram_mib()]
    peak_rss_gib = [0.0]
    max_proc_vmswap = [0.0]
    peak_swap_delta = [0.0]
    max_hwmon: dict = {}
    abort_reason: list[str] = []
    error_details: list[str] = []
    vram_samples: list[list[float]] = []
    seen_pids = {init_pid}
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
            hw = read_hwmon()
            for k, val in hw.items():
                if val > max_hwmon.get(k, 0.0):
                    max_hwmon[k] = val
            el = time.monotonic() - t_mon0
            if el - last_sample >= 60.0:
                vram_samples.append([round(el, 1), round(v, 1), round(peak_vram[0], 1)])
                last_sample = el
            pid = find_llama_server_pid()
            if pid is not None:
                seen_pids.add(pid)
                rss_mib, ps = read_proc_status_mib(pid)
                if rss_mib / 1024.0 > peak_rss_gib[0]:
                    peak_rss_gib[0] = rss_mib / 1024.0
                if ps > max_proc_vmswap[0]:
                    max_proc_vmswap[0] = ps
                if ps > 0.0:
                    abort_reason.append("proc_vmswap:%.1f" % ps)
                    stop_mon.set()
            if v >= VRAM_CEIL_MIB:
                abort_reason.append("vram_ceil:%.1f" % v)
                stop_mon.set()
            if sd > SYS_SWAP_CEIL_MIB:
                abort_reason.append("sys_swap_ceil:%.1f" % sd)
                stop_mon.set()
            stop_mon.wait(2.0)

    mt = threading.Thread(target=mon_loop, daemon=True)
    mt.start()

    t0 = time.monotonic()
    last_log = t0
    reqs = 0
    c2_waves = 0
    deep32k_runs = 0
    deep32k_hits = 0
    spec_draft_tokens = 0
    spec_accepted = 0
    errors = 0
    by_wl: dict = {}
    first10_tps: list[float] = []
    last10_tps: list[float] = []

    def record(wname: str, resp: dict, check_edit: bool = False) -> None:
        nonlocal spec_draft_tokens, spec_accepted, errors
        tim = resp.get("timings", {}) or {}
        tg = float(tim.get("predicted_per_second", 0.0) or 0.0)
        dn = int(tim.get("draft_n", 0) or 0)
        da = int(tim.get("draft_n_accepted", 0) or 0)
        st = by_wl.setdefault(wname, {"n": 0, "tgs": [], "draft_n": 0, "draft_acc": 0})
        st["n"] += 1
        st["tgs"].append(tg)
        st["draft_n"] += dn
        st["draft_acc"] += da
        if "code_edit_json" in wname:
            spec_draft_tokens += dn
            spec_accepted += da
        if check_edit:
            content = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            if ("2.5.0" not in content) or ("900" not in content) or ("debug" not in content):
                errors += 1
                print("  [ERR] %s content check failed: %r" % (wname, content[:120]), flush=True)
        elapsed = time.monotonic() - t0
        if wname == "probe_mergesort":
            if elapsed <= 600.0:
                first10_tps.append(tg)
            if elapsed >= DURATION_S - 600.0:
                last10_tps.append(tg)

    try:
        i = 0
        with ThreadPoolExecutor(max_workers=2) as ex:
            while (time.monotonic() - t0) < DURATION_S and not abort_reason:
                # Every 12th cycle run deep-context ~32K needle check
                if i % 12 == 11:
                    i += 1
                    try:
                        r = post_chat(deep_msgs, deep_kw, timeout_s=300)
                        reqs += 1
                        deep32k_runs += 1
                        content = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                        if deep_needle in content:
                            deep32k_hits += 1
                        else:
                            errors += 1
                            print("  [ERR] deep32k needle miss: got=%r" % (content[:80],), flush=True)
                        record("deep32k_needle", r)
                    except Exception as e:
                        errors += 1
                        error_details.append("deep32k: %s" % e)
                        print("  [ERR] deep32k: %s" % e, flush=True)
                # Every 4th cycle run concurrent c=2 dual wave (includes code_edit_json regularly)
                elif i % 4 == 3:
                    w0_name, m0, k0 = WORKLOADS[i % len(WORKLOADS)]
                    w1_name, m1, k1 = WORKLOADS[(i + 1) % len(WORKLOADS)]
                    i += 1
                    try:
                        f0 = ex.submit(post_chat, m0, k0)
                        f1 = ex.submit(post_chat, m1, k1)
                        r0, r1 = f0.result(), f1.result()
                        reqs += 2
                        c2_waves += 1
                        record("c2_" + w0_name, r0, check_edit=(w0_name == "code_edit_json"))
                        record("c2_" + w1_name, r1, check_edit=(w1_name == "code_edit_json"))
                    except Exception as e:
                        errors += 1
                        error_details.append("c2_wave(%s+%s): %s" % (w0_name, w1_name, e))
                        print("  [ERR] c2_wave: %s" % e, flush=True)
                else:
                    wl_name, msgs, kw = WORKLOADS[i % len(WORKLOADS)]
                    i += 1
                    try:
                        r = post_chat(msgs, kw)
                        reqs += 1
                        record(wl_name, r, check_edit=(wl_name == "code_edit_json"))
                    except Exception as e:
                        errors += 1
                        error_details.append("%s: %s" % (wl_name, e))
                        print("  [ERR] %s: %s" % (wl_name, e), flush=True)

                if errors >= 3:
                    abort_reason.append("too_many_errors:%d" % errors)
                    break

                now = time.monotonic()
                if now - last_log >= 300.0:
                    acc_pct = (spec_accepted / spec_draft_tokens * 100.0) if spec_draft_tokens > 0 else 0.0
                    print(
                        "  [soak t=%6.0fs] reqs=%d c2_waves=%d deep32k=%d/%d spec=%d/%d (%.1f%%) "
                        "err=%d vram=%.1f MiB proc_sw=%.1f sys_sw_d=%.1f hw=%s"
                        % (
                            now - t0, reqs, c2_waves, deep32k_hits, deep32k_runs,
                            spec_accepted, spec_draft_tokens, acc_pct, errors,
                            peak_vram[0], max_proc_vmswap[0], peak_swap_delta[0], max_hwmon,
                        ),
                        flush=True,
                    )
                    last_log = now
    finally:
        stop_mon.set()
        mt.join(timeout=3)

    f_mean = round(sum(first10_tps) / len(first10_tps), 2) if first10_tps else 0.0
    l_mean = round(sum(last10_tps) / len(last10_tps), 2) if last10_tps else 0.0
    drift_pct = round((l_mean / f_mean - 1.0) * 100.0, 3) if f_mean > 0 and l_mean > 0 else 0.0
    acc_rate = round(spec_accepted / spec_draft_tokens, 4) if spec_draft_tokens > 0 else 0.0
    res = {
        "duration_s": round(time.monotonic() - t0, 1),
        "endpoint": BASE_URL,
        "model_id": MODEL_ID,
        "spec_preset": "mod_nm12_m3",
        "spec_args": ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "2", "--spec-ngram-mod-n-max", "3", "--spec-ngram-mod-n-match", "12"],
        "pids_seen": sorted(seen_pids),
        "requests": reqs,
        "c2_waves": c2_waves,
        "deep32k_runs": deep32k_runs,
        "deep32k_hits": deep32k_hits,
        "spec_draft_tokens": spec_draft_tokens,
        "spec_accepted": spec_accepted,
        "spec_accept_rate": acc_rate,
        "errors": errors,
        "error_details": error_details,
        "aborted": bool(abort_reason),
        "abort_reason": abort_reason,
        "peak_vram_mib": round(peak_vram[0], 1),
        "vram_samples": vram_samples,
        "peak_rss_gib": round(peak_rss_gib[0], 2),
        "max_proc_vmswap_mib": round(max_proc_vmswap[0], 1),
        "peak_swap_delta_mib": round(peak_swap_delta[0], 1),
        "max_hwmon": max_hwmon,
        "probe_first10_tps": f_mean,
        "probe_last10_tps": l_mean,
        "drift_pct": drift_pct,
        "by_workload": {
            k: {
                "n": v["n"],
                "mean_tg_tps": round(sum(v["tgs"]) / max(len(v["tgs"]), 1), 2),
                "draft_n": v["draft_n"],
                "draft_acc": v["draft_acc"],
            }
            for k, v in by_wl.items()
        },
        "passed": (
            not abort_reason
            and errors == 0
            and deep32k_runs > 0
            and deep32k_hits == deep32k_runs
            and spec_draft_tokens > 0
            and acc_rate > 0.80
            and peak_vram[0] < VRAM_CEIL_MIB
            and max_proc_vmswap[0] == 0.0
            and peak_swap_delta[0] <= SYS_SWAP_CEIL_MIB
            and abs(drift_pct) < 1.0
        ),
    }
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    print("GATE 4 SOAK (mod_nm12_m3) DONE:", json.dumps(res, indent=2), flush=True)
    if not res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
