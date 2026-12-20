#!/usr/bin/env python3
"""Read-only Track 4B runner: Step 1B 16K on certified qwen4-35b-a3b-coder (opt19-rc1).

Does NOT modify any Qwen4 binary, GGUF, config.yaml, or harness/phase1_hard_quality_gate.py.
Uses exact production command from llama-swap config.yaml, only overriding --port 18080,
--reasoning-budget 8192 (apples-to-apples with mistral5-nano rb8192), and --loop-default-depth.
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

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, read_rss_gib, read_swap_used_mib, read_vram_used_mib, wait_idle_vram

QWEN4_BIN_DIR = "/home/<user>/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt19-rc1/bin"
QWEN4_BIN = f"{QWEN4_BIN_DIR}/llama-server"
QWEN4_DVM3 = "/home/<user>/Projects/DISIRI_MODEL_OPTIMIZATION/profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin"
QWEN4_MODEL = "/home/<user>/Models/qwen4-35b-a3b/unsloth-ud-q4-k-xl-mtp1207/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
QWEN4_ENGRAM = "/home/<user>/Models/qwen4-35b-a3b/engram-q8-0-85a5118/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
QWEN4_MMPROJ = "/home/<user>/Models/qwen4-35b-a3b/mmproj-bf16/mmproj-BF16.gguf"
QWEN4_LOOP = "/home/<user>/Models/qwen4-35b-a3b/looped-qwen4-35b-a3b-v22/loop_qwen4_35b_v22_t3.gguf"
OUT_DIR = REPO_ROOT / "runs/phase4/track4b"
STEP1B_WRAP = str(REPO_ROOT / "scripts/phase4_step1b_existing.py")


def build_cmd(loop_depth: int, cd_omega: float, port: int = 18080) -> list[str]:
    return [
        QWEN4_BIN,
        "-m", QWEN4_MODEL,
        "--alias", "qwen4-35b-a3b-coder",
        "--parallel", "2",
        "--ctx-size", "131072",
        "--device", "Vulkan1",
        "--split-mode", "none",
        "-ngl", "999",
        "--fit", "off",
        "--flash-attn", "on",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "--no-kv-unified",
        "--batch-size", "1024", "--ubatch-size", "1024",
        "--ctx-checkpoints", "2",
        "--no-context-shift", "--cache-reuse", "0", "--cache-ram", "0",
        "--load-mode", "none", "--lazy-mode", "off",
        "--jinja",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
        "--reasoning-format", "deepseek",
        "--metrics", "--no-webui", "--no-webui-mcp-proxy",
        "--host", "127.0.0.1", "--port", str(port),
        "--ple", QWEN4_ENGRAM,
        "-ot", "per_layer_token_embd=CPU",
        "--mmproj", QWEN4_MMPROJ, "--no-mmproj-offload", "--mmproj-idle-unload", "60",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "4",
        "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "22",
        "--spec-draft-longctx-pos", "24576", "--spec-draft-longctx-n", "2",
        "--spec-draft-batch-slots", "1", "--spec-draft-batch-n", "2",
        "--prefill-itl-target-ms", "100", "--prefill-itl-min-chunk", "256",
        "--backend-sampling",
        "--slot-prompt-similarity", "0.50",
        "--loop-adapter", QWEN4_LOOP,
        "--loop-default-depth", str(loop_depth),
        "--loop-cd-omega", str(cd_omega),
    ]


def run_arm(label: str, loop_depth: int, cd_omega: float, out_name: str) -> None:
    print(f"\n=== [4B.qwen4] {label} (depth={loop_depth}, omega={cd_omega}, rb=8192) ===", flush=True)
    wait_idle_vram(500.0, 30)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / f"srv_{label}.log"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = QWEN4_BIN_DIR
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = QWEN4_DVM3
    env["GGML_VK_MMVQ_W32_MIN_N"] = "2"

    swap_start = read_swap_used_mib()
    peak = {"vram": read_vram_used_mib(), "rss": 0.0, "swap_d": 0.0}
    stop_ev = threading.Event()
    log_f = open(log_path, "w")
    proc = subprocess.Popen(build_cmd(loop_depth, cd_omega, 18080), env=env, stdout=log_f, stderr=subprocess.STDOUT)

    def mon() -> None:
        while not stop_ev.is_set():
            peak["vram"] = max(peak["vram"], read_vram_used_mib())
            peak["rss"] = max(peak["rss"], read_rss_gib(proc.pid))
            peak["swap_d"] = max(peak["swap_d"], read_swap_used_mib() - swap_start)
            time.sleep(0.5)

    mt = threading.Thread(target=mon, daemon=True)
    mt.start()
    out_json = OUT_DIR / out_name
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 240:
            if proc.poll() is not None:
                raise RuntimeError(f"qwen4 server exited early rc={proc.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=3) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(1.0)
        else:
            raise RuntimeError("qwen4 server not ready in 240s")

        extra = json.dumps({"loop_depth": loop_depth, "loop_cd_omega": cd_omega if loop_depth > 1 else 0.0})
        subprocess.run([
            sys.executable, STEP1B_WRAP,
            "--port", "18080", "--label", label,
            "--max-tokens", "8192", "--extra-json", extra,
            "--out-json", str(out_json),
        ], check=True)
    finally:
        stop_ev.set()
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        mt.join(timeout=2)
        log_f.close()
        time.sleep(2.0)

    if out_json.exists():
        d = json.loads(out_json.read_text())
        d["server_telemetry"] = {
            "peak_vram_mib": round(peak["vram"], 1),
            "peak_rss_gib": round(peak["rss"], 2),
            "peak_swap_delta_mib": round(peak["swap_d"], 1),
        }
        out_json.write_text(json.dumps(d, indent=2) + "\n")
        print(f"  [telem] {out_name}: vram={peak['vram']:.1f} MiB  rss={peak['rss']:.2f} GiB  swap_d={peak['swap_d']:.1f} MiB", flush=True)


def main() -> int:
    run_arm("qwen4_opt19_t1_rb8192", 1, 0.20, "qwen4_step1b_16k_t1.json")
    run_arm("qwen4_opt19_v22_t3_rb8192", 3, 0.20, "qwen4_step1b_16k_v22_t3.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
