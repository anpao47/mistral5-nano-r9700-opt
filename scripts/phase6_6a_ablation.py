#!/usr/bin/env python3
import json, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/harness")
sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
EDGE6 = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4Edge6.gguf"
MTP   = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3  = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
ITL_PY = "/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_concurrent_itl.py"
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
OUT_DIR = REPO_ROOT / "runs/phase6/track6a"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def wait_idle():
    for _ in range(40):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")

def srv_args(mpath, min_chunk=128, lmin=12, lmax=22):
    return [
        "-m", mpath, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0", "--slot-prompt-similarity", "0.50",
        "-md", MTP, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--spec-draft-longctx-pos", "24576", "--spec-draft-longctx-n", "2",
        "--spec-draft-batch-slots", "1", "--spec-draft-batch-n", "2",
        "--spec-mtp-lookup-min", str(lmin), "--spec-mtp-lookup-max", str(lmax),
        "--prefill-itl-target-ms", "100", "--prefill-itl-min-chunk", str(min_chunk),
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]

print("=== 6A-1: ITL min-chunk ablation ===", flush=True)
itl_results = {}
for mtag, mpath, chunks in [("stock", STOCK, [64, 96, 128]), ("edge6", EDGE6, [64, 128])]:
    itl_results[mtag] = {}
    for mc in chunks:
        wait_idle()
        label = f"opt5_6a_{mtag}_mc{mc}"
        out_j = OUT_DIR / f"itl_{mtag}_mc{mc}.json"
        log_p = OUT_DIR / f"itl_{mtag}_mc{mc}.log"
        srv = start_server("vk", srv_args(mpath, min_chunk=mc), log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
        try:
            subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", label, "--out-json", str(out_j)], check=True)
            d = json.loads(out_j.read_text())
            d["server_telemetry"] = {
                "peak_vram_mib": round(srv.peak_vram_mib, 1),
                "peak_rss_gib": round(srv.peak_rss_gib, 2),
                "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
            }
            out_j.write_text(json.dumps(d, indent=2) + "\n")
            itl_results[mtag][str(mc)] = d
            print(f"  [ITL {mtag} mc={mc}] keys={list(d.keys())} telem={d['server_telemetry']}", flush=True)
        finally:
            srv.stop()
        if log_p.exists():
            log_p.unlink()

(OUT_DIR / "itl_chunk_ablation.json").write_text(json.dumps(itl_results, indent=2) + "\n")

print("=== 6A-2: Lookup min/max 3x3 ablation (stock) ===", flush=True)
lookup_results = {}
for lmin in (8, 10, 12):
    for lmax in (22, 28, 32):
        wait_idle()
        key = f"min{lmin}_max{lmax}"
        out_j = OUT_DIR / f"ces_{key}.json"
        log_p = OUT_DIR / f"ces_{key}.log"
        srv = start_server("vk", srv_args(STOCK, min_chunk=64, lmin=lmin, lmax=lmax), log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
        try:
            subprocess.run([sys.executable, WRAPPER, "--suite", "ces", "--port", "18080", "--label", f"opt5_6a_{key}", "--out-json", str(out_j)], check=True)
            d = json.loads(out_j.read_text())
            lookup_results[key] = d
            summary = {k: d.get(k) for k in ("mean_tok_s", "mean_tps", "valid_count", "empty_count", "summary") if k in d}
            print(f"  [CES {key}] {summary}", flush=True)
        finally:
            srv.stop()
        if log_p.exists():
            log_p.unlink()

(OUT_DIR / "lookup_ablation.json").write_text(json.dumps(lookup_results, indent=2) + "\n")
print("TRACK_6A_DONE", flush=True)
