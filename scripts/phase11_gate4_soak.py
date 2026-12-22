#!/usr/bin/env python3
"""Track 11E Gate 4: 60-minute guarded soak on mistral5-nano-opt10 (BF16NoIQ1S 2x64K -b 1024 t=80 mc=32)."""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server

PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
MTP = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OUT = REPO_ROOT / "runs/phase11/gate4/gate4_soak.json"
LOG = REPO_ROOT / "runs/phase11/gate4/gate4_soak.log"

DURATION_S = float(sys.argv[1]) if len(sys.argv) > 1 else 3600.0
VRAM_CEIL_MIB = 32300.0
SWAP_CEIL_MIB = 50.0

WORKLOADS = [
    ("probe_mergesort", [{"role": "user", "content": "Write a concise Python merge_sort(arr) implementation with docstring and O(n log n) comment."}], {"max_tokens": 384, "temperature": 0.0, "seed": 42}),
    ("code_lookup", [
        {"role": "user", "content": "Refactor this Python function to add input validation and type hints without changing behavior:\n```python\ndef merge_ranges(xs):\n    xs = sorted(xs)\n    out = []\n    for a, b in xs:\n        if out and a <= out[-1][1]:\n            out[-1] = (out[-1][0], max(out[-1][1], b))\n        else:\n            out.append((a, b))\n    return out\n```"}
    ], {"max_tokens": 256, "temperature": 0.0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}),
    ("json_structured", [{"role": "user", "content": "Return ONLY valid JSON describing an HTTP circuit breaker config with keys failure_threshold, recovery_timeout_s, half_open_max_calls, and fallback_status."}], {"max_tokens": 200, "temperature": 0.0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}),
    ("sampled_code_11a", [{"role": "user", "content": "Explain Python generators vs iterators in 3 concise bullet points with a short example."}], {"max_tokens": 256, "temperature": 0.7, "top_p": 0.95, "top_k": 40, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}),
    ("sampled_reason_11a", [{"role": "user", "content": "A train leaves A at 60 mph and another leaves B (240 miles away) at 60 mph heading toward each other. When do they meet?"}], {"max_tokens": 256, "temperature": 0.6, "top_p": 0.95, "top_k": 64, "seed": 42}),
]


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
    v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
    assert v < 524288000, f"GPU busy before soak: {v}"
    args = [
        "-m", PROMOTED, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0", "--slot-prompt-similarity", "0.50",
        "-md", MTP, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--spec-draft-longctx-pos", "24576", "--spec-draft-longctx-n", "2",
        "--spec-draft-batch-slots", "1", "--spec-draft-batch-n", "2",
        "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "28",
        "--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32",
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
            for k, val in hw.items():
                if val > max_hwmon.get(k, 0.0):
                    max_hwmon[k] = val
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
    probe_tps = []
    t_start = time.monotonic()
    last_print = 0.0
    try:
        # Warmup
        post_chat(WORKLOADS[0][1], WORKLOADS[0][2])
        while (time.monotonic() - t_start) < DURATION_S and not abort_reason:
            for name, msgs, kw in WORKLOADS:
                if abort_reason or (time.monotonic() - t_start) >= DURATION_S:
                    break
                try:
                    r = post_chat(msgs, kw)
                    total_reqs += 1
                    if name == "probe_mergesort":
                        tps = float(r.get("timings", {}).get("predicted_per_second", 0.0) or 0.0)
                        probe_tps.append(tps)
                except Exception as e:
                    errors.append({"t": round(time.monotonic() - t_start, 1), "name": name, "err": str(e)[:200]})
                    if len(errors) >= 3:
                        abort_reason.append("too_many_errors")
                        break
            elapsed = time.monotonic() - t_start
            if elapsed - last_print >= 300.0:
                last_print = elapsed
                print(f"  [soak t={elapsed:.0f}s] reqs={total_reqs} err={len(errors)} vram={srv.peak_vram_mib:.1f} MiB swap_d={srv.peak_swap_delta_mib:.1f} last_probe={probe_tps[-1] if probe_tps else 0:.2f}", flush=True)
    finally:
        stop_mon.set()
        mt.join(timeout=5)
        srv.stop()
        LOG.unlink(missing_ok=True)

    time.sleep(2.0)
    idle_vram_mib = round(int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) / 1048576.0, 1)
    elapsed_s = round(time.monotonic() - t_start, 1)
    n_edge = max(1, min(10, len(probe_tps) // 4))
    start_mean = round(sum(probe_tps[:n_edge]) / n_edge, 2) if probe_tps else 0.0
    end_mean = round(sum(probe_tps[-n_edge:]) / n_edge, 2) if probe_tps else 0.0
    drift_pct = round(100.0 * (end_mean - start_mean) / start_mean, 3) if start_mean else 0.0
    out = {
        "model": PROMOTED,
        "itl_target_ms": 80,
        "itl_min_chunk": 32,
        "duration_s": elapsed_s,
        "target_duration_s": DURATION_S,
        "total_requests": total_reqs,
        "error_count": len(errors),
        "errors": errors,
        "abort_reason": abort_reason,
        "probe_count": len(probe_tps),
        "probe_start_mean_tps": start_mean,
        "probe_end_mean_tps": end_mean,
        "drift_pct": drift_pct,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_rss_gib": round(srv.peak_rss_gib, 2),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
        "idle_vram_after_mib": idle_vram_mib,
        "max_hwmon": max_hwmon,
        "passed": (
            not abort_reason
            and len(errors) == 0
            and abs(drift_pct) < 0.5
            and srv.peak_vram_mib < VRAM_CEIL_MIB
            and srv.peak_swap_delta_mib == 0.0
            and idle_vram_mib < 500.0
        ),
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
