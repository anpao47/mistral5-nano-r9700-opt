#!/usr/bin/env python3
"""Track 20E Gate 4: 60-minute guarded mixed c=1 + c=2 + deep-context 32K soak on mistral5-nano-opt18-rc1."""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server  # noqa: E402

MODEL = "/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"
OUT = REPO_ROOT / "runs/phase20/gate4/gate4_soak.json"
LOG = Path("/tmp/p20_gate4_soak_srv.log")

DURATION_S = float(sys.argv[1]) if len(sys.argv) > 1 else 3600.0
VRAM_CEIL_MIB = 32300.0
SYS_SWAP_CEIL_MIB = 200.0

WORKLOADS = [
    ("probe_mergesort", [{"role": "user", "content": "Write a concise Python merge_sort(arr) implementation with docstring and O(n log n) comment."}], {"max_tokens": 384, "temperature": 0.0, "seed": 42}),
    ("code_lookup", [
        {"role": "user", "content": "Refactor this Python function to add input validation and type hints without changing behavior:\n```python\ndef merge_ranges(xs):\n    xs = sorted(xs)\n    out = []\n    for a, b in xs:\n        if out and a <= out[-1][1]:\n            out[-1] = (out[-1][0], max(out[-1][1], b))\n        else:\n            out.append((a, b))\n    return out\n```"}
    ], {"max_tokens": 256, "temperature": 0.0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}),
    ("json_structured", [{"role": "user", "content": "Return ONLY valid JSON describing an HTTP circuit breaker config with keys failure_threshold, recovery_timeout_s, half_open_max_calls, and fallback_status."}], {"max_tokens": 200, "temperature": 0.0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}),
    ("sampled_code", [{"role": "user", "content": "Explain Python generators vs iterators in 3 concise bullet points with a short example."}], {"max_tokens": 256, "temperature": 0.7, "top_p": 0.95, "top_k": 40, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}),
    ("sampled_reason", [{"role": "user", "content": "A train leaves A at 60 mph and another leaves B (240 miles away) at 60 mph heading toward each other. When do they meet?"}], {"max_tokens": 256, "temperature": 0.6, "top_p": 0.95, "top_k": 64, "seed": 42}),
]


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


def post_chat(msgs, kw, timeout_s: int = 240) -> dict:
    payload = {"messages": msgs, **kw}
    req = urllib.request.Request(
        "http://127.0.0.1:18080/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read())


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


def read_proc_vmswap_mib(pid: int) -> float:
    try:
        for line in Path("/proc/%d/status" % pid).read_text().splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
    assert v < 524288000, "GPU busy before soak: %d" % v
    args = [
        "-m", MODEL, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0", "--slot-prompt-similarity", "0.50",
        "--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32",
        "--backend-sampling", "--spec-type", "none",
        "--reasoning-budget", "16384",
        "--reasoning-budget-message", "Thinking budget reached. Provide the final answer now.",
    ]
    deep_msgs, deep_kw, deep_needle = build_deep32k_workload()

    srv = start_server("vk", args, LOG, port=18080, wait_timeout=300)
    stop_mon = threading.Event()
    max_hwmon: dict = {}
    max_proc_vmswap = [0.0]
    abort_reason: list[str] = []

    def mon_loop() -> None:
        while not stop_mon.is_set():
            hw = read_hwmon()
            for k, val in hw.items():
                if val > max_hwmon.get(k, 0.0):
                    max_hwmon[k] = val
            ps = read_proc_vmswap_mib(srv.proc.pid)
            if ps > max_proc_vmswap[0]:
                max_proc_vmswap[0] = ps
            if srv.peak_vram_mib >= VRAM_CEIL_MIB:
                abort_reason.append("vram_ceil:%.1f" % srv.peak_vram_mib)
                stop_mon.set()
            if ps > 0.0:
                abort_reason.append("proc_vmswap:%.1f" % ps)
                stop_mon.set()
            if srv.peak_swap_delta_mib > SYS_SWAP_CEIL_MIB:
                abort_reason.append("sys_swap_ceil:%.1f" % srv.peak_swap_delta_mib)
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
    errors = 0
    by_wl: dict = {}
    first10_tps: list[float] = []
    last10_tps: list[float] = []
    try:
        # Warmup ARGMAX and TOPK
        post_chat(WORKLOADS[0][1], WORKLOADS[0][2])
        post_chat(WORKLOADS[3][1], WORKLOADS[3][2])
        i = 0
        with ThreadPoolExecutor(max_workers=2) as ex:
            while (time.monotonic() - t0) < DURATION_S and not abort_reason:
                # Every 12th cycle run a deep-context ~32K needle check (exercises Wave32 Q8_0 LIGHTNING_INDEXER).
                if i % 12 == 11:
                    i += 1
                    try:
                        r = post_chat(deep_msgs, deep_kw, timeout_s=300)
                        reqs += 1
                        deep32k_runs += 1
                        content = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                        hit = deep_needle in content
                        if hit:
                            deep32k_hits += 1
                        else:
                            errors += 1
                            print("  [ERR] deep32k needle miss: got=%r" % (content[:80],), flush=True)
                            if errors >= 3:
                                abort_reason.append("too_many_errors:%d" % errors)
                                break
                        tim = r.get("timings", {}) or {}
                        tg = float(tim.get("predicted_per_second", 0.0) or 0.0)
                        st = by_wl.setdefault("deep32k_needle", {"n": 0, "tgs": []})
                        st["n"] += 1
                        st["tgs"].append(tg)
                    except Exception as e:
                        errors += 1
                        print("  [ERR] deep32k: %s" % e, flush=True)
                        if errors >= 3:
                            abort_reason.append("too_many_errors:%d" % errors)
                            break
                # Every 4th cycle run a concurrent c=2 dual-request wave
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
                        for wname, resp in [("c2_%s" % w0_name, r0), ("c2_%s" % w1_name, r1)]:
                            tg = float((resp.get("timings", {}) or {}).get("predicted_per_second", 0.0) or 0.0)
                            st = by_wl.setdefault(wname, {"n": 0, "tgs": []})
                            st["n"] += 1
                            st["tgs"].append(tg)
                    except Exception as e:
                        errors += 1
                        print("  [ERR] c2_wave: %s" % e, flush=True)
                        if errors >= 3:
                            abort_reason.append("too_many_errors:%d" % errors)
                            break
                else:
                    wl_name, msgs, kw = WORKLOADS[i % len(WORKLOADS)]
                    i += 1
                    try:
                        r = post_chat(msgs, kw)
                        reqs += 1
                        tim = r.get("timings", {}) or {}
                        tg = float(tim.get("predicted_per_second", 0.0) or 0.0)
                        st = by_wl.setdefault(wl_name, {"n": 0, "tgs": []})
                        st["n"] += 1
                        st["tgs"].append(tg)
                        elapsed = time.monotonic() - t0
                        if wl_name == "probe_mergesort":
                            if elapsed <= 600.0:
                                first10_tps.append(tg)
                            if elapsed >= DURATION_S - 600.0:
                                last10_tps.append(tg)
                    except Exception as e:
                        errors += 1
                        print("  [ERR] %s: %s" % (wl_name, e), flush=True)
                        if errors >= 3:
                            abort_reason.append("too_many_errors:%d" % errors)
                            break
                now = time.monotonic()
                if now - last_log >= 300.0:
                    print(
                        "  [soak t=%6.0fs] reqs=%d c2_waves=%d deep32k=%d/%d err=%d "
                        "vram=%.1f MiB proc_sw=%.1f sys_sw_d=%.1f hw=%s"
                        % (
                            now - t0,
                            reqs,
                            c2_waves,
                            deep32k_hits,
                            deep32k_runs,
                            errors,
                            srv.peak_vram_mib,
                            max_proc_vmswap[0],
                            srv.peak_swap_delta_mib,
                            max_hwmon,
                        ),
                        flush=True,
                    )
                    last_log = now
    finally:
        stop_mon.set()
        mt.join(timeout=3)
        srv.stop()
        LOG.unlink(missing_ok=True)
    time.sleep(1.5)
    idle_after = round(int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) / 1048576.0, 1)
    f_mean = round(sum(first10_tps) / len(first10_tps), 2) if first10_tps else 0.0
    l_mean = round(sum(last10_tps) / len(last10_tps), 2) if last10_tps else 0.0
    drift_pct = round((l_mean / f_mean - 1.0) * 100.0, 3) if f_mean > 0 and l_mean > 0 else 0.0
    res = {
        "duration_s": round(time.monotonic() - t0, 1),
        "model": MODEL,
        "requests": reqs,
        "c2_waves": c2_waves,
        "deep32k_runs": deep32k_runs,
        "deep32k_hits": deep32k_hits,
        "errors": errors,
        "aborted": bool(abort_reason),
        "abort_reason": abort_reason,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_rss_gib": round(srv.peak_rss_gib, 2),
        "max_proc_vmswap_mib": round(max_proc_vmswap[0], 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
        "idle_vram_after_mib": idle_after,
        "max_hwmon": max_hwmon,
        "probe_first10_tps": f_mean,
        "probe_last10_tps": l_mean,
        "drift_pct": drift_pct,
        "by_workload": {
            k: {"n": v["n"], "mean_tg_tps": round(sum(v["tgs"]) / max(len(v["tgs"]), 1), 2)}
            for k, v in by_wl.items()
        },
        "passed": (
            not abort_reason
            and errors == 0
            and deep32k_runs > 0
            and deep32k_hits == deep32k_runs
            and srv.peak_vram_mib < VRAM_CEIL_MIB
            and max_proc_vmswap[0] == 0.0
            and srv.peak_swap_delta_mib <= SYS_SWAP_CEIL_MIB
            and abs(drift_pct) < 0.5
            and idle_after < 500.0
        ),
    }
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    print("GATE 4 SOAK DONE:", json.dumps(res, indent=2), flush=True)
    if not res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
