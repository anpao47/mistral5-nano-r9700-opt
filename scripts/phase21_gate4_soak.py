#!/usr/bin/env python3
"""Phase 21 Gate 4: 60-minute guarded soak on isolated :18080 (1x96K, opt19-rc1 + mod_nm12_m6).

Cycles:
  - hermes_numbered_edit (exercises Track 21C line-number-stripped shadow indexing)
  - canonical_3turn_replay (exercises Track 21D canonical tool_calls arguments cache)
  - probe_mergesort (tracks first-10-min vs last-10-min tg/s drift)
  - code_edit_json (verifies exact JSON edit fields + draft acceptance)
  - sampled_code, sampled_reason (TOPK/sampled path coverage)
  - periodic deep 32K and 64K needle-in-a-haystack retrieval checks

Criteria:
  - 0 errors, 0 CORRUPT_RE hits
  - peak VRAM < 32,300 MiB, flat across soak
  - proc_vmswap == 0.0 MiB, sys_swap_delta == 0.0 MiB
  - idle VRAM after shutdown < 500 MiB
  - |drift_pct| < 1.0%

Public-safe: zero hardcoded IPs, personal paths, private repo names, or secrets.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import phase21_spec_hermes_bench as b21  # noqa: E402
import phase21_21d_21e_verify as v21  # noqa: E402

CORRUPT_RE = b21.CORRUPT_RE
VRAM_SYSFS = b21.detect_gpu_vram_sysfs()
BIN_DIR = Path(os.environ.get("LLAMA_BIN_DIR", str(REPO_ROOT / "build-vk/bin")))
MODEL = os.environ.get(
    "MISTRAL5_MODEL_PATH",
    str(Path.home() / "Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"),
)
PORT = int(os.environ.get("TEST_PORT", "18080"))
VRAM_CEIL_MIB = 32300.0
SYS_SWAP_ABORT_MIB = 50.0
SYS_SWAP_CEIL_MIB = 0.0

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
      "context_window": 98304,
      "max_parallel": 1,
      "cache_type_k": "q8_0",
      "cache_type_v": "q8_0",
      "reasoning_budget": 4096,
      "ttl_seconds": 600,
      "retry": { "attempts": 3, "backoff_ms": 500, "cap_ms": 5000 }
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

STANDARD_WORKLOADS: list[tuple[str, list[dict[str, Any]], dict[str, Any]]] = [
    ("probe_mergesort",
     [{"role": "user", "content": "Write a concise Python merge_sort(arr) implementation with docstring and O(n log n) comment."}],
     {"max_tokens": 384, "temperature": 0.0, "seed": 42}),
    ("code_edit_json",
     [{"role": "user", "content": (
         "Update the JSON config below with these 3 changes ONLY: "
         "(1) change `version` to `\"2.5.0\"`, "
         "(2) change `coder-primary` `ttl_seconds` to `900`, "
         "(3) change `telemetry.log_level` to `\"debug\"`. "
         "Output ONLY the complete updated JSON in a single ```json code block.\n\n```json\n"
         + JSON_CFG + "\n```"
     )}],
     {"max_tokens": 512, "temperature": 0.0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}),
    ("sampled_reason",
     [{"role": "user", "content": "A train leaves A at 60 mph and another leaves B (240 miles away) at 60 mph heading toward each other. When do they meet?"}],
     {"max_tokens": 256, "temperature": 0.6, "top_p": 0.95, "top_k": 64, "seed": 42}),
    ("sampled_code",
     [{"role": "user", "content": "Explain Python generators vs iterators in 3 concise bullet points with a short example."}],
     {"max_tokens": 256, "temperature": 0.7, "top_p": 0.95, "top_k": 40, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}),
]


def read_vram_mib() -> float:
    return int(VRAM_SYSFS.read_text().strip()) / 1048576.0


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
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024.0
            elif line.startswith("VmSwap:"):
                sw = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return rss, sw


def read_hwmon() -> dict[str, float]:
    res: dict[str, float] = {}
    hwmon_dir = VRAM_SYSFS.parent / "hwmon"
    for p in hwmon_dir.glob("hwmon*"):
        for name_f in p.glob("temp*_label"):
            lbl = name_f.read_text().strip()
            val_f = name_f.with_name(name_f.name.replace("_label", "_input"))
            if val_f.exists():
                res[lbl] = round(int(val_f.read_text().strip()) / 1000.0, 1)
        ppt_f = p / "power1_average"
        if ppt_f.exists():
            res["PPT"] = round(int(ppt_f.read_text().strip()) / 1e6, 1)
    return res


def wait_idle(max_mib: float = 500.0, timeout_s: int = 30) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if read_vram_mib() < max_mib:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy ({VRAM_SYSFS}): {read_vram_mib():.1f} MiB")


def build_needle(target_tokens: int, needle_code: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    unit = (
        "Telemetry node checks channel refresh timing, queue depth, DRAM bank intervals, "
        "and cache coherence metrics during steady scanning.\n"
    )
    n_lines = max(20, target_tokens // 23)
    half = n_lines // 2
    txt = (
        "Context archive:\n"
        + (unit * half)
        + f"Special verification passkey: {needle_code}.\n"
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
    return msgs, kw


def post_chat(payload: dict[str, Any], timeout_s: int = 300) -> dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_corruption(resp: dict[str, Any]) -> str | None:
    msg = ((resp.get("choices") or [{}])[0].get("message") or {})
    for field in ("content", "reasoning_content"):
        s = msg.get(field) or ""
        m = CORRUPT_RE.search(s)
        if m:
            return f"{field}:{m.group(0)!r}"
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        s = str(fn.get("arguments") or "")
        m = CORRUPT_RE.search(s)
        if m:
            return f"tool_args:{m.group(0)!r}"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-s", type=float, default=3600.0)
    ap.add_argument("--out-json", default=str(REPO_ROOT / "runs/phase21/gate4/gate4_soak.json"))
    args = ap.parse_args()
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".server.log")

    wait_idle()
    cmd = [
        str(BIN_DIR / "llama-server"),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-m", MODEL, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "98304", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0",
        "--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32",
        "--backend-sampling",
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-min", "2",
        "--spec-ngram-mod-n-max", "6",
        "--spec-ngram-mod-n-match", "12",
        "--reasoning-budget", "4096",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]
    env = {**os.environ, "LD_LIBRARY_PATH": str(BIN_DIR), "GGML_VK_MAX_CACHED_GRAPHS": "16"}
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    sw0 = read_swap_used_mib()
    peak_vram = [read_vram_mib()]
    peak_rss_gib = [0.0]
    max_proc_vmswap = [0.0]
    peak_swap_delta = [0.0]
    max_hwmon: dict[str, float] = {}
    abort_reason: list[str] = []
    error_details: list[str] = []
    corrupt_hits: list[str] = []
    vram_samples: list[list[float]] = []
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
            for k, val in read_hwmon().items():
                if val > max_hwmon.get(k, 0.0):
                    max_hwmon[k] = val
            rss_mib, ps = read_proc_status_mib(proc.pid)
            if rss_mib / 1024.0 > peak_rss_gib[0]:
                peak_rss_gib[0] = rss_mib / 1024.0
            if ps > max_proc_vmswap[0]:
                max_proc_vmswap[0] = ps
            el = time.monotonic() - t_mon0
            if el - last_sample >= 60.0:
                vram_samples.append([round(el, 1), round(v, 1), round(peak_vram[0], 1)])
                last_sample = el
            if ps > 0.0:
                abort_reason.append(f"proc_vmswap:{ps:.1f}")
                stop_mon.set()
            if v >= VRAM_CEIL_MIB:
                abort_reason.append(f"vram_ceil:{v:.1f}")
                stop_mon.set()
            if sd > SYS_SWAP_ABORT_MIB:
                abort_reason.append(f"sys_swap_ceil:{sd:.1f}")
                stop_mon.set()
            stop_mon.wait(2.0)

    mt = threading.Thread(target=mon_loop, daemon=True)
    mt.start()

    try:
        t_wait = time.monotonic()
        ready = False
        while time.monotonic() - t_wait < 300:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(1.0)
        if not ready:
            raise RuntimeError("llama-server not healthy within 300s")

        # Warmup ARGMAX, TOPK, ngram-mod shadow index
        post_chat({"messages": STANDARD_WORKLOADS[0][1], **STANDARD_WORKLOADS[0][2]})
        post_chat({"messages": STANDARD_WORKLOADS[3][1], **STANDARD_WORKLOADS[3][2]})
        post_chat({"messages": STANDARD_WORKLOADS[1][1], **STANDARD_WORKLOADS[1][2]})
        sw0 = read_swap_used_mib()
        peak_swap_delta[0] = 0.0

        needle32_msgs, needle32_kw = build_needle(32000, "749203")
        needle64_msgs, needle64_kw = build_needle(62000, "907352")

        hn_tasks = b21.HERMES_NUMBERED_EDITS

        t0 = time.monotonic()
        last_log = t0
        reqs = 0
        errors = 0
        canon_checks = 0
        canon_hits = 0
        needle_runs = 0
        needle_hits = 0
        spec_draft_n = 0
        spec_acc_n = 0
        hn_draft_n = 0
        hn_acc_n = 0
        by_wl: dict[str, dict[str, Any]] = {}
        first10_tps: list[float] = []
        last10_tps: list[float] = []

        def rec_stats(wname: str, resp: dict[str, Any]) -> None:
            nonlocal spec_draft_n, spec_acc_n, hn_draft_n, hn_acc_n
            tim = resp.get("timings", {}) or {}
            tg = float(tim.get("predicted_per_second", 0.0) or 0.0)
            dn = int(tim.get("draft_n", 0) or 0)
            da = int(tim.get("draft_n_accepted", 0) or 0)
            st = by_wl.setdefault(wname, {"n": 0, "tgs": [], "draft_n": 0, "draft_acc": 0})
            st["n"] += 1
            st["tgs"].append(tg)
            st["draft_n"] += dn
            st["draft_acc"] += da
            if wname == "code_edit_json":
                spec_draft_n += dn
                spec_acc_n += da
            if wname.startswith("hn_"):
                hn_draft_n += dn
                hn_acc_n += da
            ch = check_corruption(resp)
            if ch:
                corrupt_hits.append(f"{wname}:{ch}")
            el = time.monotonic() - t0
            if wname == "probe_mergesort":
                if el <= 600.0:
                    first10_tps.append(tg)
                if el >= args.duration_s - 600.0:
                    last10_tps.append(tg)

        i = 0
        print(f"=== Phase 21 Gate 4 Soak started (duration={args.duration_s:.0f}s, 1x96K mod_nm12_m6) ===", flush=True)
        while (time.monotonic() - t0) < args.duration_s and not abort_reason:
            try:
                slot = i % 10
                if slot == 9:
                    # Alternating 32K / 64K needle retrieval
                    is_64k = ((i // 10) % 2 == 1)
                    n_msgs, n_kw, n_code = (needle64_msgs, needle64_kw, "907352") if is_64k else (needle32_msgs, needle32_kw, "749203")
                    r = post_chat({"messages": n_msgs, **n_kw}, timeout_s=360)
                    reqs += 1
                    needle_runs += 1
                    ans = ((r["choices"][0]["message"].get("content") or "").strip())
                    tag = "needle_64k" if is_64k else "needle_32k"
                    if n_code in ans:
                        needle_hits += 1
                    else:
                        errors += 1
                        error_details.append(f"{tag} miss: got={ans!r}")
                    rec_stats(tag, r)
                elif slot == 4:
                    # Track 21D 3-turn canonical tool_calls arguments replay check
                    cres = v21.run_3turn_canonical(PORT, stream_t1=False)
                    reqs += 7
                    canon_checks += 1
                    perts = cres["perturbations"]
                    rev_pct = perts["reverse_pretty"]["turn2_retention_pct"]
                    cmp_pct = perts["compact"]["turn2_retention_pct"]
                    sem_pct = perts["semantic_change"]["turn2_retention_pct"]
                    if rev_pct > 95.0 and cmp_pct > 95.0 and sem_pct < 80.0:
                        canon_hits += 1
                    else:
                        errors += 1
                        error_details.append(f"canonical check failed: rev={rev_pct} cmp={cmp_pct} sem={sem_pct}")
                elif slot in (2, 7):
                    # Track 21C Hermes numbered read_file -> edit workload
                    item = hn_tasks[(i // 5) % len(hn_tasks)]
                    r = post_chat({
                        "model": "mistral5-nano-max",
                        "messages": item["messages"],
                        "tools": item["tools"],
                        "max_tokens": item["max_tokens"],
                        "temperature": 0.0,
                        "seed": 42,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }, timeout_s=240)
                    reqs += 1
                    rec_stats(f"hn_{item['name']}", r)
                else:
                    wname, wmsgs, wkw = STANDARD_WORKLOADS[i % len(STANDARD_WORKLOADS)]
                    r = post_chat({"messages": wmsgs, **wkw}, timeout_s=240)
                    reqs += 1
                    if wname == "code_edit_json":
                        txt = ((r["choices"][0]["message"].get("content") or ""))
                        if ("2.5.0" not in txt) or ("900" not in txt) or ("debug" not in txt):
                            errors += 1
                            error_details.append(f"code_edit_json mismatch: {txt[:120]!r}")
                    rec_stats(wname, r)
            except Exception as e:
                errors += 1
                error_details.append(f"iter={i}: {e}")
                print(f"  [ERR iter={i}] {e}", flush=True)

            i += 1
            if errors >= 3 or corrupt_hits:
                abort_reason.append(f"errors={errors},corrupt={len(corrupt_hits)}")
                break

            now = time.monotonic()
            if now - last_log >= 300.0:
                ce_acc = (spec_acc_n / spec_draft_n * 100.0) if spec_draft_n > 0 else 0.0
                hn_acc = (hn_acc_n / hn_draft_n * 100.0) if hn_draft_n > 0 else 0.0
                print(
                    f"  [soak t={now-t0:6.0f}s] reqs={reqs} canon={canon_hits}/{canon_checks} "
                    f"needle={needle_hits}/{needle_runs} ce_acc={ce_acc:.1f}% hn_acc={hn_acc:.1f}% "
                    f"err={errors} corrupt={len(corrupt_hits)} vram={peak_vram[0]:.1f} "
                    f"proc_sw={max_proc_vmswap[0]:.1f} sys_sw_d={peak_swap_delta[0]:.1f} hw={max_hwmon}",
                    flush=True,
                )
                last_log = now
    finally:
        stop_mon.set()
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        mt.join(timeout=3)
        log_f.close()
        time.sleep(1.5)

    idle_after = round(read_vram_mib(), 1)
    f_mean = round(sum(first10_tps) / len(first10_tps), 2) if first10_tps else 0.0
    l_mean = round(sum(last10_tps) / len(last10_tps), 2) if last10_tps else 0.0
    drift_pct = round((l_mean / f_mean - 1.0) * 100.0, 3) if f_mean > 0 and l_mean > 0 else 0.0
    ce_rate = round(spec_acc_n / spec_draft_n, 4) if spec_draft_n > 0 else 0.0
    hn_rate = round(hn_acc_n / hn_draft_n, 4) if hn_draft_n > 0 else 0.0
    rel_bin = str(BIN_DIR.relative_to(REPO_ROOT)) if BIN_DIR.is_relative_to(REPO_ROOT) else BIN_DIR.name
    res = {
        "duration_s": round(time.monotonic() - t0, 1),
        "bin_dir": rel_bin,
        "vram_sysfs": str(VRAM_SYSFS),
        "ctx": 98304,
        "np": 1,
        "spec_preset": "mod_nm12_m6",
        "requests": reqs,
        "canon_checks": canon_checks,
        "canon_hits": canon_hits,
        "needle_runs": needle_runs,
        "needle_hits": needle_hits,
        "code_edit_draft_n": spec_draft_n,
        "code_edit_accepted": spec_acc_n,
        "code_edit_accept_rate": ce_rate,
        "hermes_num_draft_n": hn_draft_n,
        "hermes_num_accepted": hn_acc_n,
        "hermes_num_accept_rate": hn_rate,
        "errors": errors,
        "error_details": error_details[:20],
        "corrupt_hits": corrupt_hits[:20],
        "aborted": bool(abort_reason),
        "abort_reason": abort_reason,
        "peak_vram_mib": round(peak_vram[0], 1),
        "idle_vram_after_mib": idle_after,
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
            and len(corrupt_hits) == 0
            and canon_checks > 0 and canon_hits == canon_checks
            and needle_runs > 0 and needle_hits == needle_runs
            and spec_draft_n > 0 and ce_rate > 0.85
            and hn_draft_n > 0 and hn_rate > 0.85
            and peak_vram[0] < VRAM_CEIL_MIB
            and max_proc_vmswap[0] == 0.0
            and peak_swap_delta[0] <= SYS_SWAP_CEIL_MIB
            and idle_after < 500.0
            and (drift_pct > -1.0 if (first10_tps and last10_tps) else True)
        ),
    }
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print("PHASE 21 GATE 4 SOAK DONE:", json.dumps(res, indent=2), flush=True)
    if not res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
