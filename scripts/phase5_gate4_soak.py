#!/usr/bin/env python3
"""Gate 4: 60-minute guarded soak on mistral5-nano-opt4 (MXFP4Edge6 2x64K -b 1024)."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server

EDGE6 = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4Edge6.gguf"
MTP   = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3  = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OUT   = REPO_ROOT / "runs/phase5/track5e/gate4_soak_60m.json"
LOG   = REPO_ROOT / "runs/phase5/track5e/gate4_soak_60m.log"

DURATION_S = float(sys.argv[1]) if len(sys.argv) > 1 else 3600.0
VRAM_CEIL_MIB = 32300.0
SWAP_CEIL_MIB = 50.0

WORKLOADS = [
    ("probe_mergesort", [{"role": "user", "content": "Write a concise Python merge_sort(arr) implementation with docstring and O(n log n) comment."}], {"max_tokens": 384, "temperature": 0.0, "seed": 42}),
    ("code_lookup", [
        {"role": "user", "content": "Refactor this Python function to add input validation and type hints without changing behavior:\n```python\ndef merge_ranges(xs):\n    xs = sorted(xs)\n    out = []\n    for a, b in xs:\n        if out and a <= out[-1][1]:\n            out[-1] = (out[-1][0], max(out[-1][1], b))\n        else:\n            out.append((a, b))\n    return out\n```"}
    ], {"max_tokens": 256, "temperature": 0.0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}),
    ("json_structured", [{"role": "user", "content": "Return ONLY valid JSON describing an HTTP circuit breaker config with keys failure_threshold, recovery_timeout_s, half_open_max_calls, and fallback_status."}], {"max_tokens": 200, "temperature": 0.0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}),
]

import urllib.request
def post_chat(msgs, kw, timeout_s=180):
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

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "-m", EDGE6, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0", "--slot-prompt-similarity", "0.50",
        "-md", MTP, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--spec-draft-longctx-pos", "24576", "--spec-draft-longctx-n", "2",
        "--spec-draft-batch-slots", "1", "--spec-draft-batch-n", "2",
        "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "22",
        "--prefill-itl-target-ms", "100", "--prefill-itl-min-chunk", "128",
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]
    srv = start_server("vk", args, LOG, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
    stop_mon = threading.Event()
    max_hwmon = {}
    abort_reason = []

    def mon_loop():
        while not stop_mon.is_set():
            hw = read_hwmon()
            for k, v in hw.items():
                if v > max_hwmon.get(k, 0.0):
                    max_hwmon[k] = v
            if srv.peak_vram_mib >= VRAM_CEIL_MIB:
                abort_reason.append(f"vram_ceil:{srv.peak_vram_mib:.1f}")
                stop_mon.set()
            if srv.peak_swap_delta_mib > SWAP_CEIL_MIB:
                abort_reason.append(f"swap_ceil:{srv.peak_swap_delta_mib:.1f}")
                stop_mon.set()
            stop_mon.wait(2.0)

    mt = threading.Thread(target=mon_loop, daemon=True)
    mt.start()

    total_reqs = 0
    errors = []
    probe_samples = []  # (elapsed_s, tg_tps)
    by_wl = {w[0]: [] for w in WORKLOADS}
    t0 = time.monotonic()
    last_print = t0
    try:
        # Warmup
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        idx = 0
        while (time.monotonic() - t0) < DURATION_S and not abort_reason:
            wname, msgs, kw = WORKLOADS[idx % len(WORKLOADS)]
            idx += 1
            total_reqs += 1
            try:
                res = post_chat(msgs, kw, timeout_s=180)
                tim = res.get("timings", {})
                tg = float(tim.get("predicted_per_second", 0.0) or 0.0)
                if tg > 0:
                    by_wl[wname].append(tg)
                    if wname == "probe_mergesort":
                        probe_samples.append((time.monotonic() - t0, tg))
            except Exception as e:
                errors.append({"req": total_reqs, "wl": wname, "elapsed_s": round(time.monotonic() - t0, 1), "err": str(e)[:200]})
                if len(errors) >= 5:
                    abort_reason.append("too_many_errors")
                    break
            now = time.monotonic()
            if total_reqs <= 3 or (now - last_print >= 300.0):
                last_print = now
                print(f"  [soak {int(now-t0):4d}s] reqs={total_reqs} errs={len(errors)} vram={srv.peak_vram_mib:.1f} MiB swap_d={srv.peak_swap_delta_mib:.1f} hwmon={max_hwmon}", flush=True)
    finally:
        stop_mon.set()
        mt.join(timeout=5.0)
        srv.stop()

    time.sleep(2.0)
    idle_vram = round(int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) / 1048576.0, 1)
    dur_actual = round(time.monotonic() - t0, 1)
    q_s = min(900.0, dur_actual * 0.25)
    first_q = [tg for el, tg in probe_samples if el <= q_s]
    last_q = [tg for el, tg in probe_samples if el >= dur_actual - q_s]
    f_mean = round(sum(first_q) / len(first_q), 2) if first_q else None
    l_mean = round(sum(last_q) / len(last_q), 2) if last_q else None
    drift = round(100.0 * (l_mean - f_mean) / f_mean, 3) if (f_mean and l_mean) else None

    out = {
        "model": Path(EDGE6).name,
        "duration_target_s": DURATION_S,
        "duration_actual_s": dur_actual,
        "total_requests": total_reqs,
        "error_count": len(errors),
        "errors": errors,
        "abort_reason": abort_reason,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_rss_gib": round(srv.peak_rss_gib, 2),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
        "idle_vram_after_mib": idle_vram,
        "max_hwmon": max_hwmon,
        "probe_first_n": len(first_q),
        "probe_first_mean_tps": f_mean,
        "probe_last_n": len(last_q),
        "probe_last_mean_tps": l_mean,
        "throughput_drift_pct": drift,
        "by_workload": {k: {"n": len(v), "mean_tg_tps": round(sum(v) / len(v), 2) if v else None} for k, v in by_wl.items()},
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print("SOAK DONE:", json.dumps(out, indent=2), flush=True)

if __name__ == "__main__":
    main()
