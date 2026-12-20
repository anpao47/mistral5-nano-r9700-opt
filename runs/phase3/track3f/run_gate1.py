#!/usr/bin/env python3
"""Phase 3 Track 3F Gate 1: VRAM, RSS, Swap & D3cold idle/wake across 1x64K, 2x64K, 1x256K."""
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
OUT = ROOT / "runs/phase3/track3f/gate1_vram_d3cold.json"
PORT = 18080
URL = f"http://127.0.0.1:{PORT}"
CEILING_MIB = 32300.0


def read_num(p: Path) -> int:
    try:
        return int(p.read_text().strip())
    except Exception:
        return -1


def read_text(p: Path) -> str:
    try:
        return p.read_text().strip()
    except Exception:
        return "N/A"


def hwmon_temps() -> dict:
    out = {}
    hw = DEV / "hwmon"
    if hw.is_dir():
        for h in sorted(hw.glob("hwmon*")):
            for t in sorted(h.glob("temp*_input")):
                lbl_p = h / t.name.replace("_input", "_label")
                lbl = read_text(lbl_p) if lbl_p.is_file() else t.stem
                v = read_num(t)
                if v >= 0:
                    out[lbl] = round(v / 1000.0, 1)
    return out


def snap() -> dict:
    vram_mib = round(read_num(DEV / "mem_info_vram_used") / (1024 * 1024), 1)
    vram_tot_mib = round(read_num(DEV / "mem_info_vram_total") / (1024 * 1024), 1)
    gtt_mib = round(read_num(DEV / "mem_info_gtt_used") / (1024 * 1024), 1)
    d = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        d[k] = int(v.strip().split()[0])
    swap_mib = round((d["SwapTotal"] - d["SwapFree"]) / 1024.0, 1)
    return {
        "vram_used_mib": vram_mib,
        "vram_total_mib": vram_tot_mib,
        "gtt_used_mib": gtt_mib,
        "swap_used_mib": swap_mib,
        "runtime_status": read_text(DEV / "power/runtime_status"),
        "power_control": read_text(DEV / "power/control"),
        "temps_c": hwmon_temps(),
    }


def wait_idle_vram(limit_mib=500.0, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = snap()
        if s["vram_used_mib"] < limit_mib:
            return s
        time.sleep(1.0)
    raise RuntimeError(f"card1 VRAM not idle: {snap()}")


def wait_health(proc: subprocess.Popen, timeout=240):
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


def proc_rss_gib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def chat_smoke(max_tokens=128) -> dict:
    body = {
        "model": "nemochonk",
        "messages": [{"role": "user", "content": "Write a 3-line Python function returning Fibonacci(n)."}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    tim = d.get("timings", {})
    return {
        "ok": True,
        "predicted_n": tim.get("predicted_n", 0),
        "predicted_tps": round(tim.get("predicted_per_second", 0.0) or 0.0, 2),
        "wall_s": round(time.time() - t0, 2),
    }


def wait_runtime_status(target="suspended", timeout=35):
    t0 = time.time()
    statuses = []
    while time.time() - t0 < timeout:
        st = read_text(DEV / "power/runtime_status")
        if not statuses or statuses[-1][1] != st:
            statuses.append([round(time.time() - t0, 1), st])
        if st == target:
            return {"reached": True, "elapsed_s": round(time.time() - t0, 1), "transitions": statuses}
        time.sleep(1.0)
    return {"reached": False, "elapsed_s": round(time.time() - t0, 1), "final_status": read_text(DEV / "power/runtime_status"), "transitions": statuses}


def run_profile(name: str, ctx: int, np_slots: int) -> dict:
    idle_before = wait_idle_vram()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(ROOT / "build-vk/bin")
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = str(DVM3)
    log_path = ROOT / "runs/phase3/track3f" / f"gate1_{name}.log"
    cmd = [
        str(BIN), "-m", MODEL, "--device", "Vulkan1", "-ngl", "999",
        "-c", str(ctx), "-np", str(np_slots),
        "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "512", "-ub", "512",
        "-md", MTP, "-ngld", "999", "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    print(f"\n=== Gate 1 Profile: {name} (-c {ctx} -np {np_slots}) ===", flush=True)
    with open(log_path, "w") as lf:
        t0 = time.time()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            wait_health(proc)
            load_s = round(time.time() - t0, 2)
            ready = snap()
            ready_rss = proc_rss_gib(proc.pid)
            smoke = chat_smoke()
            post_smoke = snap()
            post_rss = proc_rss_gib(proc.pid)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            time.sleep(2.0)

    idle_after = wait_idle_vram()
    peak_vram = max(ready["vram_used_mib"], post_smoke["vram_used_mib"])
    swap_delta = round(max(ready["swap_used_mib"], post_smoke["swap_used_mib"]) - idle_before["swap_used_mib"], 1)
    peak_rss = max(ready_rss, post_rss)
    pass_vram = peak_vram < CEILING_MIB
    pass_swap = swap_delta <= 0.0
    res = {
        "profile": name,
        "ctx": ctx,
        "np": np_slots,
        "load_s": load_s,
        "idle_before": idle_before,
        "ready": ready,
        "post_smoke": post_smoke,
        "idle_after": idle_after,
        "peak_vram_mib": peak_vram,
        "headroom_mib": round(CEILING_MIB - peak_vram, 1),
        "peak_rss_gib": peak_rss,
        "swap_delta_mib": swap_delta,
        "smoke": smoke,
        "pass_vram_lt_32300": pass_vram,
        "pass_swap_0": pass_swap,
        "pass_idle_recovery": idle_after["vram_used_mib"] < 500.0,
    }
    print(f"  load={load_s}s vram_peak={peak_vram:.1f} MiB (headroom {res['headroom_mib']:.1f}) rss={peak_rss:.2f} GiB swap_d={swap_delta:.1f} smoke={smoke['predicted_tps']} t/s", flush=True)
    return res


def main():
    profiles = [
        ("1x64k", 65536, 1),
        ("2x64k", 131072, 2),
        ("1x256k", 262144, 1),
    ]
    results = []
    for name, ctx, np_s in profiles:
        results.append(run_profile(name, ctx, np_s))

    print("\n=== Gate 1 D3cold / runtime PM transition check ===", flush=True)
    d3_wait = wait_runtime_status("suspended", timeout=40)
    print("  idle wait:", d3_wait, flush=True)
    # Cold wake check after D3cold/idle
    wake = run_profile("1x64k_d3wake", 65536, 1)
    d3_after = wait_runtime_status("suspended", timeout=30)

    out = {
        "ceiling_mib": CEILING_MIB,
        "profiles": results,
        "d3cold_before_wake": d3_wait,
        "d3cold_wake_profile": wake,
        "d3cold_after_wake": d3_after,
        "all_pass": all(r["pass_vram_lt_32300"] and r["pass_swap_0"] and r["pass_idle_recovery"] for r in results + [wake]),
    }
    OUT.write_text(json.dumps(out, indent=2))
    print("\nWrote", OUT, "all_pass=", out["all_pass"], flush=True)


if __name__ == "__main__":
    main()
