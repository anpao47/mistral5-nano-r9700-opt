#!/usr/bin/env python3
import json, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
MTP   = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3  = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BENCH = str(REPO_ROOT / "build-vk/bin/llama-bench")
ITL_PY = "/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_concurrent_itl.py"
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
OUT_DIR = REPO_ROOT / "runs/phase6/track6b"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def wait_idle():
    for _ in range(40):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000: return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")

print("=== [1/3] llama-bench r=5 (d=0, d=8192) ===", flush=True)
bench = {}
for d in (0, 8192):
    for fp, fn, key in [("512","0",f"d{d}_pp512"),("1024","0",f"d{d}_pp1024"),("2048","0",f"d{d}_pp2048"),("0","128",f"d{d}_tg128")]:
        wait_idle()
        cmd = [BENCH, "-m", STOCK, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-r", "5", "-o", "json"]
        if fp != "0": cmd += ["-b","1024","-ub","1024","-p",fp,"-n","0"]
        else: cmd += ["-p","0","-n",fn]
        if d > 0: cmd += ["-d", str(d)]
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        bench[key] = round(float(json.loads(p.stdout)[0]["avg_ts"]), 2)
print("  BENCH:", bench, flush=True)
(OUT_DIR / "6b_llama_bench.json").write_text(json.dumps(bench, indent=2) + "\n")

def srv_2x64_args(mc):
    return [
        "-m", STOCK, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0", "--slot-prompt-similarity", "0.50",
        "-md", MTP, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--spec-draft-longctx-pos", "24576", "--spec-draft-longctx-n", "2",
        "--spec-draft-batch-slots", "1", "--spec-draft-batch-n", "2",
        "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "28",
        "--prefill-itl-target-ms", "100", "--prefill-itl-min-chunk", str(mc),
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]

print("=== [2/3] 2x64K ITL (mc=64 & mc=128) + hermes_cache ===", flush=True)
for mc in (64, 128):
    wait_idle()
    log_p = OUT_DIR / f"6b_2x64k_mc{mc}.log"
    srv = start_server("vk", srv_2x64_args(mc), log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
    try:
        out_j = OUT_DIR / f"6b_itl_mc{mc}.json"
        subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", f"opt5_6b_stock_mc{mc}", "--out-json", str(out_j)], check=True)
        d = json.loads(out_j.read_text())
        d["server_telemetry"] = {"peak_vram_mib": round(srv.peak_vram_mib, 1), "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1)}
        out_j.write_text(json.dumps(d, indent=2) + "\n")
        if mc == 64:
            hrm_j = OUT_DIR / "6b_hermes_mc64.json"
            subprocess.run([sys.executable, WRAPPER, "--suite", "hermes", "--port", "18080", "--label", "opt5_6b_stock_mc64", "--out-json", str(hrm_j)], check=True)
    finally:
        srv.stop()
    log_p.unlink(missing_ok=True)

print("=== [3/3] Quick canon5 warm MTP (stock) ===", flush=True)
import urllib.request
sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/harness")
wait_idle()
log_p = OUT_DIR / "6b_canon5.log"
args = [
    "-m", STOCK, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
    "-c", "8192", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "-fa", "on",
    "-b", "1024", "-ub", "1024", "-md", MTP, "-ngld", "999",
    "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0", "--backend-sampling",
]
srv = start_server("vk", args, log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=180)
try:
    prompts = [
        "Write a clean C++20 thread-safe bounded ring buffer with push/pop and unit tests.",
        "Explain how Raft consensus ensures log matching and leader completeness in detail.",
        "Implement Dijkstra shortest path in Python using heapq with path reconstruction.",
        "Derive the time complexity of building a binary heap bottom-up in O(n) time.",
        "Design a lock-free single-producer single-consumer queue with acquire/release atomics.",
    ]
    # Warmup
    body = {"prompt": "Hello", "n_predict": 16, "temperature": 0.0}
    urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18080/completion", data=json.dumps(body).encode(), headers={"Content-Type":"application/json"}), timeout=60).read()
    tgs = []
    for i, pr in enumerate(prompts):
        body = {"prompt": pr, "n_predict": 256, "temperature": 0.0, "seed": 42}
        d = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18080/completion", data=json.dumps(body).encode(), headers={"Content-Type":"application/json"}), timeout=120).read().decode())
        tgs.append(round(float(d["timings"]["predicted_per_second"]), 2))
    print(f"  canon5 warm MTP: mean={sum(tgs)/len(tgs):.2f} t/s per={tgs}", flush=True)
    (OUT_DIR / "6b_canon5.json").write_text(json.dumps({"mean_tg_tps": round(sum(tgs)/len(tgs), 2), "per_prompt": tgs}, indent=2) + "\n")
finally:
    srv.stop()
log_p.unlink(missing_ok=True)
print("TRACK_6B_VERIFY_DONE", flush=True)
