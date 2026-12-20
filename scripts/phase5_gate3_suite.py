#!/usr/bin/env python3
import json, os, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/harness")
sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
import phase0_qualify10 as q10_mod

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
EDGE6 = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4Edge6.gguf"
MTP   = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3  = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BENCH = str(REPO_ROOT / "build-vk/bin/llama-bench")
ITL_PY = "/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_concurrent_itl.py"
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
OUT_DIR = REPO_ROOT / "runs/phase5/track5e"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def wait_idle():
    for _ in range(40):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")

def bench_model(tag, mpath):
    res = {}
    for d in (0, 8192):
        for flag_p, flag_n, key in [("512", "0", f"d{d}_pp512"), ("1024", "0", f"d{d}_pp1024"), ("2048", "0", f"d{d}_pp2048"), ("0", "128", f"d{d}_tg128")]:
            wait_idle()
            cmd = [BENCH, "-m", mpath, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-r", "5", "-o", "json"]
            if flag_p != "0":
                cmd += ["-b", "1024", "-ub", "1024", "-p", flag_p, "-n", "0"]
            else:
                cmd += ["-p", "0", "-n", flag_n]
            if d > 0:
                cmd += ["-d", str(d)]
            p = subprocess.run(cmd, capture_output=True, text=True, check=True)
            rows = json.loads(p.stdout)
            res[key] = round(float(rows[0]["avg_ts"]), 2)
    print(f"  [bench {tag}] {res}", flush=True)
    return res

def srv_2x64_args(mpath):
    return [
        "-m", mpath, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0", "--slot-prompt-similarity", "0.50",
        "-md", MTP, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--spec-draft-longctx-pos", "24576", "--spec-draft-longctx-n", "2",
        "--spec-draft-batch-slots", "1", "--spec-draft-batch-n", "2",
        "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "22",
        "--prefill-itl-target-ms", "100", "--prefill-itl-min-chunk", "128",
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]

def stamp_telem(jpath, srv):
    d = json.loads(jpath.read_text())
    d["server_telemetry"] = {"peak_vram_mib": round(srv.peak_vram_mib, 1), "peak_rss_gib": round(srv.peak_rss_gib, 2), "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1)}
    jpath.write_text(json.dumps(d, indent=2) + "\n")

print("=== [1/4] llama-bench r=5 (d=0, d=8192) ===", flush=True)
bench_out = {
    "stock_ud_iq2xxs": bench_model("stock", STOCK),
    "mxfp4_edge6":     bench_model("edge6", EDGE6),
}
(OUT_DIR / "gate3_llama_bench.json").write_text(json.dumps(bench_out, indent=2) + "\n")

print("=== [2/4] Stock UD-IQ2_XXS 2x64K (itl, ces, hermes, q10) ===", flush=True)
wait_idle()
srv = start_server("vk", srv_2x64_args(STOCK), OUT_DIR / "g3_stock_2x64k.log", port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
try:
    p_itl = OUT_DIR / "gate3_stock_itl.json"
    subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", "opt4_stock_2x64k", "--out-json", str(p_itl)], check=True)
    stamp_telem(p_itl, srv)
    p_ces = OUT_DIR / "gate3_stock_ces.json"
    subprocess.run([sys.executable, WRAPPER, "--suite", "ces", "--port", "18080", "--label", "opt4_stock_2x64k", "--out-json", str(p_ces)], check=True)
    stamp_telem(p_ces, srv)
    p_hrm = OUT_DIR / "gate3_stock_hermes.json"
    subprocess.run([sys.executable, WRAPPER, "--suite", "hermes", "--port", "18080", "--label", "opt4_stock_2x64k", "--out-json", str(p_hrm)], check=True)
    stamp_telem(p_hrm, srv)
    p_q10 = OUT_DIR / "gate3_stock_q10.json"
    subprocess.run([sys.executable, WRAPPER, "--suite", "q10", "--port", "18080", "--label", "opt4_stock_2x64k", "--out-json", str(p_q10)], check=True)
    stamp_telem(p_q10, srv)
finally:
    srv.stop()

print("=== [3/4] MXFP4Edge6 2x64K (ces, hermes) ===", flush=True)
wait_idle()
srv = start_server("vk", srv_2x64_args(EDGE6), OUT_DIR / "g3_edge6_2x64k.log", port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
try:
    p_ces = OUT_DIR / "gate3_edge6_ces.json"
    subprocess.run([sys.executable, WRAPPER, "--suite", "ces", "--port", "18080", "--label", "opt4_edge6_2x64k", "--out-json", str(p_ces)], check=True)
    stamp_telem(p_ces, srv)
    p_hrm = OUT_DIR / "gate3_edge6_hermes.json"
    subprocess.run([sys.executable, WRAPPER, "--suite", "hermes", "--port", "18080", "--label", "opt4_edge6_2x64k", "--out-json", str(p_hrm)], check=True)
    stamp_telem(p_hrm, srv)
finally:
    srv.stop()

print("=== [4/4] MXFP4Edge6 warm Qualify10 (rb8192) ===", flush=True)
wait_idle()
os.environ["LLAMA_MTP_DRAFT_VOCAB_MAP"] = DVM3
q_args = [
    "-m", EDGE6, "--device", "Vulkan1", "-ngl", "999",
    "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
    "--load-mode", "none", "--jinja", "-fa", "on", "-b", "512", "-ub", "512",
    "-md", MTP, "-ngld", "999",
    "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
    "--backend-sampling",
    "--reasoning-budget", "8192",
    "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
]
q_res = q10_mod.run_suite("opt4_edge6_q10", "vk", q_args, OUT_DIR / "g3_edge6_qualify10.log")
(OUT_DIR / "gate3_edge6_qualify10.json").write_text(json.dumps(q_res, indent=2) + "\n")
print("GATE 3 COMPLETE", flush=True)
