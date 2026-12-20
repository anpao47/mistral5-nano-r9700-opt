#!/usr/bin/env python3
"""Phase 2 Track 2E Gate 3: Long-context needle retrieval (1x64K: 29K/58K, 1x256K: 108K/200K)."""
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
OUT = ROOT / "runs/phase2/track2e/gate3_longctx_needle.json"
PORT = 18080
URL = f"http://127.0.0.1:{PORT}"


def vram_mib() -> float:
    return int((DEV / "mem_info_vram_used").read_text().strip()) / (1024 * 1024)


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


def make_prompt(n_lines: int, needle: str) -> str:
    # ~20 tokens/line: 1450~29K, 2900~58K, 5400~108K, 10000~200K
    lines = [
        f"Log entry {i:05d}: subsystem=scheduler status=ok latency_ms={(i*7)%97} worker={i%16}."
        for i in range(n_lines)
    ]
    lines.insert(n_lines // 2, f"CRITICAL SECRET CODE: {needle}. Remember this exact code.")
    return "\n".join(lines) + "\n\nWhat is the exact CRITICAL SECRET CODE mentioned above? Reply with ONLY the code."


def run_profile(label: str, ctx: int, cases: list) -> dict:
    assert vram_mib() < 500.0, f"VRAM not idle: {vram_mib():.1f}"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(ROOT / "build-vk/bin")
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = str(DVM3)
    log_path = ROOT / "runs/phase2/track2e" / f"gate3_needle_{label}.log"
    cmd = [
        str(BIN), "-m", MODEL, "--device", "Vulkan1", "-ngl", "999",
        "-c", str(ctx), "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "512", "-ub", "512",
        "-md", MTP, "-ngld", "999", "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    sw0 = swap_mib()
    peak_vram = 0.0
    peak_rss = 0.0
    peak_swap_d = 0.0
    out_cases = {}
    print(f"\n=== Gate 3 Needle Profile: {label} (-c {ctx}) ===", flush=True)
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            wait_health(proc)
            peak_vram = max(peak_vram, vram_mib())
            peak_rss = max(peak_rss, proc_rss_gib(proc.pid))
            for cname, n_lines, code in cases:
                prompt = make_prompt(n_lines, code)
                body = {
                    "model": "nemochonk",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "seed": 42,
                    "max_tokens": 512,
                    "cache_prompt": False,
                }
                req = urllib.request.Request(
                    f"{URL}/v1/chat/completions",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=900) as r:
                    d = json.loads(r.read().decode())
                dt = round(time.time() - t0, 2)
                msg = d["choices"][0]["message"]
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or ""
                tim = d.get("timings", {})
                ok = (code in content)
                peak_vram = max(peak_vram, vram_mib())
                peak_rss = max(peak_rss, proc_rss_gib(proc.pid))
                peak_swap_d = max(peak_swap_d, swap_mib() - sw0)
                out_cases[cname] = {
                    "prompt_n": tim.get("prompt_n"),
                    "pp_tps": round(tim.get("prompt_per_second", 0.0) or 0.0, 2),
                    "pred_n": tim.get("predicted_n"),
                    "tg_tps": round(tim.get("predicted_per_second", 0.0) or 0.0, 2),
                    "needle_expected": code,
                    "needle_ok": ok,
                    "content": content[:200],
                    "reasoning_len": len(reasoning),
                    "wall_s": dt,
                }
                print(f"  {cname}: prompt_n={tim.get('prompt_n')} pp={out_cases[cname]['pp_tps']} tg={out_cases[cname]['tg_tps']} ok={ok} wall={dt}s content={content[:60]!r}", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            time.sleep(2.5)
    return {
        "label": label,
        "ctx": ctx,
        "peak_vram_mib": round(peak_vram, 1),
        "peak_rss_gib": round(peak_rss, 2),
        "peak_swap_delta_mib": round(peak_swap_d, 1),
        "cases": out_cases,
        "all_pass": all(c["needle_ok"] for c in out_cases.values()) and peak_vram < 32300.0 and peak_swap_d <= 0.0,
    }


def main():
    res = {
        "1x64k": run_profile("1x64k", 65536, [
            ("ctx_29k", 1450, "COBALT-8831-SIGMA"),
            ("ctx_58k", 2900, "VERMILION-4092-OMEGA"),
        ]),
        "1x256k": run_profile("1x256k", 262144, [
            ("ctx_108k", 5400, "CERULEAN-7315-DELTA"),
            ("ctx_200k", 10000, "OBSIDIAN-2948-KAPPA"),
        ]),
    }
    res["all_pass"] = all(v["all_pass"] for v in res.values())
    OUT.write_text(json.dumps(res, indent=2))
    print("\nWrote", OUT, "all_pass=", res["all_pass"], flush=True)


if __name__ == "__main__":
    main()
