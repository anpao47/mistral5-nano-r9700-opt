#!/usr/bin/env python3
"""Track 6D Stage 2 qualification: Step 1B 16K, spb40, qwen4_qualify10, Qualify10, and 2x64K ITL."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/harness")
sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
import phase0_qualify10 as q10_mod

MTP = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
STEP1B = str(REPO_ROOT / "scripts/phase4_step1b_existing.py")
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
ITL_PY = "/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_concurrent_itl.py"
OUT_DIR = REPO_ROOT / "runs/phase6/track6d"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATHS = {
    "candE": "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf",
    "candF": "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S-MXFP4Edge2.gguf",
    "candG": "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16DownPlus.gguf",
}


def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def srv_2x64_args(mpath: str) -> list[str]:
    return [
        "-m", mpath, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0", "--slot-prompt-similarity", "0.50",
        "-md", MTP, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--spec-draft-longctx-pos", "24576", "--spec-draft-longctx-n", "2",
        "--spec-draft-batch-slots", "1", "--spec-draft-batch-n", "2",
        "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "28",
        "--prefill-itl-target-ms", "100", "--prefill-itl-min-chunk", "64",
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]


def stamp_telem(jpath: Path, srv):
    d = json.loads(jpath.read_text())
    d["server_telemetry"] = {
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_rss_gib": round(srv.peak_rss_gib, 2),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
    }
    jpath.write_text(json.dumps(d, indent=2) + "\n")


def run_step1b(tags: list[str]):
    for tag in tags:
        mpath = MODEL_PATHS[tag]
        print(f"=== [s1b] {tag} ===", flush=True)
        wait_idle()
        srv = start_server("vk", srv_2x64_args(mpath), OUT_DIR / f"s2_s1b_{tag}.log", port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
        try:
            p_out = OUT_DIR / f"s2_{tag}_step1b_16k.json"
            subprocess.run([
                sys.executable, STEP1B, "--port", "18080", "--label", f"opt5_{tag}",
                "--max-tokens", "16384", "--out-json", str(p_out),
            ], check=True)
            stamp_telem(p_out, srv)
        finally:
            srv.stop()


def run_full(tag: str):
    mpath = MODEL_PATHS[tag]
    print(f"=== [full] {tag}: ITL + qwen4_q10 + spb40 ===", flush=True)
    wait_idle()
    srv = start_server("vk", srv_2x64_args(mpath), OUT_DIR / f"s2_full_{tag}.log", port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
    try:
        p_itl = OUT_DIR / f"s2_{tag}_itl.json"
        subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", f"opt5_{tag}_2x64k", "--out-json", str(p_itl)], check=True)
        stamp_telem(p_itl, srv)

        p_q10 = OUT_DIR / f"s2_{tag}_qwen4_q10.json"
        subprocess.run([sys.executable, WRAPPER, "--suite", "q10", "--port", "18080", "--label", f"opt5_{tag}_2x64k", "--out-json", str(p_q10)], check=True)
        stamp_telem(p_q10, srv)

        p_spb = OUT_DIR / f"s2_{tag}_spb40.json"
        subprocess.run([
            sys.executable, WRAPPER, "--suite", "spb", "--port", "18080", "--label", f"opt5_{tag}_2x64k",
            "--reasoning-budget", "8192", "--max-tokens", "16384", "--concurrency", "2", "--out-json", str(p_spb),
        ], check=True)
        stamp_telem(p_spb, srv)
    finally:
        srv.stop()

    print(f"=== [full] {tag}: Qualify10 (-np 1, rb8192) ===", flush=True)
    wait_idle()
    os.environ["LLAMA_MTP_DRAFT_VOCAB_MAP"] = DVM3
    q_args = [
        "-m", mpath, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "-md", MTP, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]
    q_res = q10_mod.run_suite(f"opt5_{tag}_q10", "vk", q_args, OUT_DIR / f"s2_{tag}_qualify10.log")
    (OUT_DIR / f"s2_{tag}_qualify10.json").write_text(json.dumps(q_res, indent=2) + "\n")
    print(f"FULL QUALIFY DONE: {tag}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "s1b":
        run_step1b(sys.argv[2:])
    elif mode == "full":
        run_full(sys.argv[2])
    else:
        raise SystemExit(f"Unknown mode {mode}")
