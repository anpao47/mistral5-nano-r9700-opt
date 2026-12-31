#!/usr/bin/env python3
"""Phase 21 Gate 1: VRAM & per-process VmSwap certification (< 32,300 MiB, 0.0 MiB VmSwap) for opt19-rc1.

Tests:
  - iq2s_trim_r1_1x96k_none            (1x96K, GGML_VK_MAX_CACHED_GRAPHS=16, --spec-type none)
  - iq2s_trim_r1_1x96k_spec_nm12_m6    (1x96K, GGML_VK_MAX_CACHED_GRAPHS=16, mod_nm12_m6)
  - iq2s_trim_r1_2x64k_none            (2x64K, --spec-type none)
  - iq2s_trim_r1_2x64k_spec_nm12_m3    (2x64K, mod_nm12_m3)
  - vision_1x64k_none                  (1x64K, UD-IQ2_XXS + mmproj-F16)

Public-safe: zero hardcoded IPs, personal paths, private repo names, or secrets.
"""
from __future__ import annotations

import json
import os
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
from phase21_spec_hermes_bench import detect_gpu_vram_sysfs  # noqa: E402

BIN_DIR = Path(os.environ.get("LLAMA_BIN_DIR", str(REPO_ROOT / "build-vk/bin")))
MODEL_IQ2S = os.environ.get(
    "MISTRAL5_MODEL_PATH",
    str(Path.home() / "Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"),
)
MODEL_STOCK = os.environ.get(
    "MISTRAL5_STOCK_PATH",
    str(Path.home() / "Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"),
)
MMPROJ = os.environ.get(
    "MISTRAL5_MMPROJ_PATH",
    str(Path.home() / "Models/mistral5-nano/mmproj/mmproj-F16.gguf"),
)
PORT = int(os.environ.get("TEST_PORT", "18080"))
VRAM_SYSFS = detect_gpu_vram_sysfs()
OUT = REPO_ROOT / "runs/phase21/gate1/gate1_vram.json"

NM12_M6 = ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "2", "--spec-ngram-mod-n-max", "6", "--spec-ngram-mod-n-match", "12"]
NM12_M3 = ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "2", "--spec-ngram-mod-n-max", "3", "--spec-ngram-mod-n-match", "12"]

CASES = [
    ("iq2s_trim_r1_1x96k_none",         MODEL_IQ2S,  98304, 1, 1024, None,   ["--spec-type", "none"], {"GGML_VK_MAX_CACHED_GRAPHS": "16"}, "4096"),
    ("iq2s_trim_r1_1x96k_spec_nm12_m6", MODEL_IQ2S,  98304, 1, 1024, None,   NM12_M6,                 {"GGML_VK_MAX_CACHED_GRAPHS": "16"}, "4096"),
    ("iq2s_trim_r1_2x64k_none",         MODEL_IQ2S,  131072, 2, 1024, None,  ["--spec-type", "none"], {},                                  "8192"),
    ("iq2s_trim_r1_2x64k_spec_nm12_m3", MODEL_IQ2S,  131072, 2, 1024, None,  NM12_M3,                 {},                                  "8192"),
    ("vision_1x64k_none",               MODEL_STOCK, 65536, 1, 1024, MMPROJ, ["--spec-type", "none"], {},                                  None),
]


def read_vram_mib() -> float:
    return int(VRAM_SYSFS.read_text().strip()) / 1048576.0


def read_swap_used_mib() -> float:
    info: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("SwapTotal:", "SwapFree:")):
            k, v = line.split(":")
            info[k] = int(v.strip().split()[0])
    return (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / 1024.0


def read_proc_mem(pid: int) -> tuple[float, float]:
    rss_gib = sw_mib = 0.0
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss_gib = int(line.split()[1]) / 1048576.0
            elif line.startswith("VmSwap:"):
                sw_mib = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return rss_gib, sw_mib


def wait_idle(max_mib: float = 500.0, timeout_s: int = 30) -> float:
    t0 = time.monotonic()
    v = 0.0
    while time.monotonic() - t0 < timeout_s:
        v = read_vram_mib()
        if v < max_mib:
            return v
        time.sleep(0.5)
    raise AssertionError(f"GPU busy ({VRAM_SYSFS}): {v:.1f} MiB")


def post_chat(messages: list[dict[str, Any]], max_tokens: int, temperature: float, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": 42,
        "stream": False,
    }
    if extra:
        payload.update(extra)
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_case(tag: str, mpath: str, ctx_sz: int, np_slots: int, bsz: int, mmproj: str | None,
             spec_args: list[str], env_extra: dict[str, str], rbudget: str | None) -> dict[str, Any]:
    wait_idle()
    args = [
        str(BIN_DIR / "llama-server"),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-m", mpath, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", str(ctx_sz), "-np", str(np_slots), "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on",
        "-b", str(bsz), "-ub", str(bsz),
        "--no-context-shift", "--cache-reuse", "0",
        "--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32",
        "--backend-sampling",
    ] + spec_args
    if np_slots > 1:
        args += ["--no-kv-unified", "--slot-prompt-similarity", "0.50"]
    if mmproj:
        args += ["--mmproj", mmproj]
    elif rbudget is not None:
        args += [
            "--reasoning-budget", rbudget,
            "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
        ]

    rec: dict[str, Any] = {
        "ctx": ctx_sz, "np": np_slots, "batch": bsz,
        "model": Path(mpath).name, "mmproj": Path(mmproj).name if mmproj else None,
        "spec_args": spec_args, "env_extra": env_extra, "reasoning_budget": rbudget,
    }
    log_p = Path(f"/tmp/p21_g1_{tag}.log")
    env = {**os.environ, "LD_LIBRARY_PATH": str(BIN_DIR), **env_extra}
    sw0 = read_swap_used_mib()
    peak_v = [read_vram_mib()]
    peak_rss = [0.0]
    peak_psw = [0.0]
    peak_swd = [0.0]
    stop = threading.Event()
    log_f = open(log_p, "w")
    proc = subprocess.Popen(args, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    def mon() -> None:
        while not stop.is_set():
            v = read_vram_mib()
            if v > peak_v[0]:
                peak_v[0] = v
            r, ps = read_proc_mem(proc.pid)
            if r > peak_rss[0]:
                peak_rss[0] = r
            if ps > peak_psw[0]:
                peak_psw[0] = ps
            sd = read_swap_used_mib() - sw0
            if sd > peak_swd[0]:
                peak_swd[0] = sd
            stop.wait(0.25)

    th = threading.Thread(target=mon, daemon=True)
    th.start()
    try:
        t0 = time.monotonic()
        ready = False
        while time.monotonic() - t0 < 300:
            if proc.poll() is not None:
                tail = log_p.read_text(errors="replace")[-1200:]
                raise RuntimeError(f"llama-server exited rc={proc.returncode}: {tail}")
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

        r1 = post_chat([{"role": "user", "content": "What is 17 * 23? Answer with only the number."}], 32, 0.0,
                       {"chat_template_kwargs": {"enable_thinking": False}} if not mmproj else None)
        rec["greedy_ans"] = ((r1["choices"][0]["message"].get("content") or "").strip())
        rec["pred_n"] = (r1.get("timings") or {}).get("predicted_n")
        if not mmproj:
            r2 = post_chat(
                [{"role": "user", "content": "Name two primary colors."}], 24, 0.7,
                {"top_p": 0.95, "top_k": 40, "chat_template_kwargs": {"enable_thinking": False}},
            )
            rec["sampled_pred_n"] = (r2.get("timings") or {}).get("predicted_n")
        rec["ok"] = ("391" in rec["greedy_ans"]) if not mmproj else bool(rec["greedy_ans"])
    except Exception as e:
        rec["ok"] = False
        rec["error"] = str(e)[:400]
    finally:
        stop.set()
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        th.join(timeout=2)
        log_f.close()
        log_p.unlink(missing_ok=True)
        time.sleep(1.5)

    rec["peak_vram_mib"] = round(peak_v[0], 1)
    rec["peak_rss_gib"] = round(peak_rss[0], 2)
    rec["proc_vmswap_mib"] = round(peak_psw[0], 1)
    rec["peak_swap_delta_mib"] = round(peak_swd[0], 1)
    rec["idle_vram_after_mib"] = round(read_vram_mib(), 1)
    rec["fits_32300"] = (
        peak_v[0] < 32300.0
        and peak_psw[0] == 0.0
        and peak_swd[0] == 0.0
        and rec["idle_vram_after_mib"] < 500.0
    )
    return rec


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"=== Phase 21 Gate 1 VRAM & VmSwap Ceiling (bin={BIN_DIR}, vram_sysfs={VRAM_SYSFS}) ===", flush=True)
    rel_bin = str(BIN_DIR.relative_to(REPO_ROOT)) if BIN_DIR.is_relative_to(REPO_ROOT) else BIN_DIR.name
    out: dict[str, Any] = {"bin_dir": rel_bin, "vram_sysfs": str(VRAM_SYSFS), "cases": {}}
    for args in CASES:
        tag = args[0]
        rec = run_case(*args)
        out["cases"][tag] = rec
        print(
            f"  [{tag:33s}] ok={rec.get('ok')} fits={rec.get('fits_32300')} "
            f"vram={rec.get('peak_vram_mib')} MiB rss={rec.get('peak_rss_gib')} GiB "
            f"proc_sw={rec.get('proc_vmswap_mib')} sys_sw_d={rec.get('peak_swap_delta_mib')} "
            f"idle={rec.get('idle_vram_after_mib')} MiB ans={rec.get('greedy_ans')!r} err={rec.get('error')}",
            flush=True,
        )
    out["all_passed"] = all(c.get("ok") and c.get("fits_32300") for c in out["cases"].values())
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {OUT} | all_passed={out['all_passed']}", flush=True)
    if not out["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
