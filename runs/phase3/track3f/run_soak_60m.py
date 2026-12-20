#!/usr/bin/env python3
"""Phase 3 Track 3F Gate 4: 60-minute guarded soak on 1x64K opt1."""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
BIN = ROOT / "build-vk/bin/llama-server"
MODEL = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
MTP = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3 = ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin"
DEV = Path("/sys/class/drm/card1/device")
OUT = ROOT / "runs/phase3/track3f/gate4_soak_60m.json"
LOG = ROOT / "runs/phase3/track3f/gate4_soak_server.log"
PORT = 18080
URL = f"http://127.0.0.1:{PORT}"
DURATION_S = 3600.0
VRAM_CEILING_MIB = 32300.0


def read_num(p: Path) -> int:
    try:
        return int(p.read_text().strip())
    except Exception:
        return -1


def hwmon_info() -> dict:
    out = {}
    hw = DEV / "hwmon"
    if hw.is_dir():
        for h in sorted(hw.glob("hwmon*")):
            for pat, div in (("temp*_input", 1000.0), ("power*_average", 1e6)):
                for f in sorted(h.glob(pat)):
                    lp = h / f.name.replace("_input", "_label").replace("_average", "_label")
                    lbl = lp.read_text().strip() if lp.is_file() else f.stem
                    v = read_num(f)
                    if v >= 0:
                        out[lbl] = round(v / div, 1)
    return out


def vram_mib() -> float:
    return read_num(DEV / "mem_info_vram_used") / (1024 * 1024)


def gtt_mib() -> float:
    return read_num(DEV / "mem_info_gtt_used") / (1024 * 1024)


def swap_mib() -> float:
    d = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        d[k] = int(v.strip().split()[0])
    return (d["SwapTotal"] - d["SwapFree"]) / 1024.0


def proc_rss_gib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / (1024 * 1024)
    except Exception:
        pass
    return 0.0


def wait_health(proc, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("health timeout")


def post(path: str, body: dict, timeout=300) -> dict:
    req = urllib.request.Request(
        f"{URL}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


GBNF = r"""
root ::= "{" ws "\"ok\":" ws ("true"|"false") "," ws "\"items\":" ws "[" ws item ("," ws item)* ws "]" ws "}" ws
item ::= "{" ws "\"id\":" ws [0-9]+ "," ws "\"tag\":" ws "\"" [a-z0-9_-]{3,16} "\"" ws "}"
ws ::= | " " | "\n"
"""

CODE_BASE = """class LedgerAccount:
    def __init__(self, account_id: str, balance_cents: int = 0):
        self.account_id = account_id
        self.balance_cents = balance_cents
        self.entries = []

    def deposit(self, amount_cents: int, memo: str = "") -> int:
        if amount_cents <= 0:
            raise ValueError("amount must be positive")
        self.balance_cents += amount_cents
        self.entries.append(("deposit", amount_cents, memo))
        return self.balance_cents

    def withdraw(self, amount_cents: int, memo: str = "") -> int:
        if amount_cents <= 0:
            raise ValueError("amount must be positive")
        if amount_cents > self.balance_cents:
            raise ValueError("insufficient funds")
        self.balance_cents -= amount_cents
        self.entries.append(("withdraw", -amount_cents, memo))
        return self.balance_cents
"""

# Fixed deterministic drift probe (identical every time, cache_prompt=False)
PROBE_PROMPT = "Write a clean Python implementation of iterative merge sort with docstrings and type hints, plus a quick unit test."

WORKLOADS = [
    ("probe_mergesort", "chat", {"messages": [{"role": "user", "content": PROBE_PROMPT}], "max_tokens": 512, "temperature": 0.0, "seed": 42, "cache_prompt": False}),
    ("code_lookup", "chat", {"messages": [{"role": "user", "content": f"Reproduce this class verbatim, adding a `freeze()` method at the end:\n```python\n{CODE_BASE}```"}], "max_tokens": 512, "temperature": 0.0, "seed": 42, "cache_prompt": False}),
    ("json_gbnf", "completion", {"prompt": "Return JSON with 6 items:\n", "grammar": GBNF, "n_predict": 256, "temperature": 0.0, "seed": 42, "cache_prompt": False}),
    ("reasoning", "chat", {"messages": [{"role": "user", "content": "Explain the difference between std::move, std::forward, and RVO in C++17 concisely."}], "max_tokens": 512, "temperature": 0.0, "seed": 42, "cache_prompt": False}),
]


def main():
    v0 = vram_mib()
    assert v0 < 500.0, f"card1 VRAM not idle: {v0:.1f}"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(ROOT / "build-vk/bin")
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = str(DVM3)
    cmd = [
        str(BIN), "-m", MODEL, "--device", "Vulkan1", "-ngl", "999",
        "-c", "65536", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "512", "-ub", "512",
        "-md", MTP, "-ngld", "999", "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    sw0 = swap_mib()
    peak_vram = v0
    peak_gtt = gtt_mib()
    peak_rss = 0.0
    peak_swap_d = 0.0
    max_temps = {}
    errors = []
    samples = []
    probes = []

    print(f"=== Gate 4: 60-minute guarded soak started (target {DURATION_S:.0f}s) ===", flush=True)
    with open(LOG, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            wait_health(proc)
            # One warmup call before clock starts
            post("/v1/chat/completions", WORKLOADS[0][2])
            t_start = time.time()
            it = 0
            while True:
                elapsed = time.time() - t_start
                if elapsed >= DURATION_S:
                    break
                wname, kind, body = WORKLOADS[it % len(WORKLOADS)]
                try:
                    t0 = time.time()
                    if kind == "chat":
                        d = post("/v1/chat/completions", body)
                    else:
                        d = post("/completion", body)
                    dt = time.time() - t0
                    tim = d.get("timings", {})
                    tg = float(tim.get("predicted_per_second", 0.0) or 0.0)
                    pn = int(tim.get("predicted_n", 0) or 0)
                    v = vram_mib()
                    g = gtt_mib()
                    rss = proc_rss_gib(proc.pid)
                    swd = swap_mib() - sw0
                    hw = hwmon_info()
                    peak_vram = max(peak_vram, v)
                    peak_gtt = max(peak_gtt, g)
                    peak_rss = max(peak_rss, rss)
                    peak_swap_d = max(peak_swap_d, swd)
                    for k, val in hw.items():
                        if k not in max_temps or val > max_temps[k]:
                            max_temps[k] = val
                    rec = {
                        "iter": it, "t_s": round(elapsed, 1), "workload": wname,
                        "pred_n": pn, "tg_tps": round(tg, 2), "wall_s": round(dt, 2),
                        "vram_mib": round(v, 1), "gtt_mib": round(g, 1),
                        "rss_gib": round(rss, 2), "swap_d_mib": round(swd, 1), "hw": hw,
                    }
                    samples.append(rec)
                    if wname == "probe_mergesort" and tg > 0:
                        probes.append((elapsed, tg))
                    if v >= VRAM_CEILING_MIB:
                        errors.append(f"VRAM ceiling trip at iter={it}: {v:.1f} MiB")
                        break
                    if swd > 1.0:
                        errors.append(f"Swap delta trip at iter={it}: {swd:.1f} MiB")
                        break
                    if it % 20 == 0:
                        print(f"  [t={elapsed:6.1f}s iter={it:04d}] {wname.ljust(16)} tg={tg:6.2f} vram={v:7.1f} rss={rss:.2f} swap_d={swd:.1f} hw={hw}", flush=True)
                except Exception as e:
                    errors.append(f"iter={it} ({wname}) error: {e}")
                    print(f"  ERROR iter={it} ({wname}): {e}", flush=True)
                    if len(errors) >= 5:
                        break
                it += 1
                # Small pause so GPU isn't pegged synthetically at 100% IPC loop without breathing room
                time.sleep(0.25)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            time.sleep(2.5)

    first15 = [tg for t, tg in probes if t <= 900.0]
    last15 = [tg for t, tg in probes if t >= DURATION_S - 900.0]
    m_first = sum(first15) / len(first15) if first15 else 0.0
    m_last = sum(last15) / len(last15) if last15 else 0.0
    drift_pct = ((m_last - m_first) / m_first * 100.0) if m_first > 0 else 0.0
    idle_after = vram_mib()

    # Summarize per-workload means
    by_wl = {}
    for s in samples:
        by_wl.setdefault(s["workload"], []).append(s["tg_tps"])
    wl_summary = {k: {"n": len(v), "mean_tg_tps": round(sum(v) / len(v), 2)} for k, v in by_wl.items()}

    out = {
        "duration_target_s": DURATION_S,
        "duration_actual_s": round(samples[-1]["t_s"], 1) if samples else 0.0,
        "total_requests": len(samples),
        "error_count": len(errors),
        "errors": errors,
        "peak_vram_mib": round(peak_vram, 1),
        "peak_gtt_mib": round(peak_gtt, 1),
        "peak_rss_gib": round(peak_rss, 2),
        "peak_swap_delta_mib": round(peak_swap_d, 1),
        "idle_vram_after_mib": round(idle_after, 1),
        "max_hwmon": max_temps,
        "probe_first15_n": len(first15),
        "probe_first15_mean_tps": round(m_first, 2),
        "probe_last15_n": len(last15),
        "probe_last15_mean_tps": round(m_last, 2),
        "throughput_drift_pct": round(drift_pct, 3),
        "by_workload": wl_summary,
        "pass_vram": peak_vram < VRAM_CEILING_MIB,
        "pass_swap": peak_swap_d <= 0.0,
        "pass_drift_lt_1pct": abs(drift_pct) < 1.0,
        "pass_zero_errors": len(errors) == 0,
        "pass_idle_recovery": idle_after < 500.0,
        "samples_head": samples[:5],
        "samples_tail": samples[-5:],
        "probes": [[round(t, 1), round(tg, 2)] for t, tg in probes],
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(f"\n=== Gate 4 COMPLETE: reqs={len(samples)} errs={len(errors)} drift={drift_pct:+.3f}% peak_vram={peak_vram:.1f} swap_d={peak_swap_d:.1f} ===", flush=True)
    print("  Wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
