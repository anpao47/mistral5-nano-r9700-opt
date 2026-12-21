#!/usr/bin/env python3
"""Track 7C-1 verification: perf logger, warm ABBA, greedy parity, and 2x64K / 1x256K VRAM."""
import json, os, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BENCH = str(REPO_ROOT / "build-vk/bin/llama-bench")
OUT_DIR = REPO_ROOT / "runs/phase7/track7c"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")

def run_perf(disable_nc: bool):
    wait_idle()
    env = os.environ.copy()
    if disable_nc: env["GGML_VK_DISABLE_PREFILL_CONV_NOCOPY"] = "1"
    else: env.pop("GGML_VK_DISABLE_PREFILL_CONV_NOCOPY", None)
    # Warmup
    subprocess.run([BENCH, "-m", STOCK, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024", "-p", "1024", "-n", "0", "-r", "2"], env=env, capture_output=True, check=True)
    env["GGML_VK_PERF_LOGGER"] = "1"
    p = subprocess.run([BENCH, "-m", STOCK, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024", "-p", "1024", "-n", "0", "-r", "1"], env=env, capture_output=True, text=True, check=True)
    last = (p.stdout + "\n" + p.stderr).split("Vulkan Timings:")[-1]
    keep = [ln.strip() for ln in last.splitlines() if "GDP_PREFILL_CONV_SILU" in ln or "Total time:" in ln or "pp1024" in ln]
    return keep

def run_bench(tag: str, disable_nc: bool):
    wait_idle()
    env = os.environ.copy()
    if disable_nc: env["GGML_VK_DISABLE_PREFILL_CONV_NOCOPY"] = "1"
    else: env.pop("GGML_VK_DISABLE_PREFILL_CONV_NOCOPY", None)
    res = {}
    for fp, fn, key in [("512","0","pp512"),("1024","0","pp1024"),("2048","0","pp2048"),("0","128","tg128")]:
        c = [BENCH, "-m", STOCK, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-r", "5", "-o", "json"]
        if fp != "0": c += ["-b","1024","-ub","1024","-p",fp,"-n","0"]
        else: c += ["-p","0","-n",fn]
        p = subprocess.run(c, env=env, capture_output=True, text=True, check=True)
        res[key] = round(float(json.loads(p.stdout)[0]["avg_ts"]), 2)
    print(f"  [bench {tag}] {res}", flush=True)
    return res

EXTRA_128 = (
    "long_n128",
    [{"role": "user", "content": (
        "Provide a detailed technical comparison of hybrid gated delta rule layers and grouped-query attention "
        "in long-context language models. Specifically cover: (1) recurrent state memory scaling versus linear KV "
        "cache growth across 64K to 256K tokens, (2) causal depthwise convolution preprocessing over QKV channels "
        "and how state updates work during chunked prefill versus rollback speculative decoding, (3) chunked parallel "
        "matrix-multiply prefill using BF16 cooperative matrix instructions versus sequential decode recurrence, and "
        "(4) practical trade-offs for KV cache quantization, context shifting, and concurrent multi-slot serving."
    )}],
)

def run_parity(tag: str, disable_nc: bool):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable_nc: env["GGML_VK_DISABLE_PREFILL_CONV_NOCOPY"] = "1"
    args = [
        "-m", STOCK, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
    ]
    log_p = OUT_DIR / f"7c1_par_{tag}.log"
    srv = start_server("vk", args, log_p, port=18080, extra_env=env, wait_timeout=240)
    texts = {}
    pns = {}
    try:
        srv.chat([{"role":"user","content":"Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in list(PROMPTS) + [EXTRA_128]:
            r = srv.chat(msgs, max_tokens=256, temperature=0.0, seed=42, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts[pname] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
            pns[pname] = int(r.get("timings", {}).get("prompt_n", 0) or 0)
    finally:
        srv.stop()
    log_p.unlink(missing_ok=True)
    return texts, pns

def check_vram(tag: str, mpath: str, ctx: int, np: int):
    wait_idle()
    args = [
        "-m", mpath, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", str(ctx), "-np", str(np), "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
    ]
    if np == 2:
        args += ["--no-kv-unified", "--prefill-itl-target-ms", "100", "--prefill-itl-min-chunk", "64",
                 "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "28"]
    log_p = OUT_DIR / f"7c1_vram_{tag}.log"
    srv = start_server("vk", args, log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
    try:
        # Also trigger a >1024-token prefill so prefill conv non-aliasing buffer is allocated at peak!
        big_p = "Explain distributed consensus in detail. " * 90
        srv.chat([{"role":"user","content":big_p}], max_tokens=16, temperature=0.0, seed=42, timeout_s=180)
        time.sleep(0.5)
    finally:
        srv.stop()
    log_p.unlink(missing_ok=True)
    rec = {"peak_vram_mib": round(srv.peak_vram_mib, 1), "peak_rss_gib": round(srv.peak_rss_gib, 2), "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1), "pass": srv.peak_vram_mib < 32300.0 and srv.peak_swap_delta_mib == 0.0}
    print(f"  [vram {tag}] {rec}", flush=True)
    return rec

print("=== [1/4] Warm perf logger OFF vs ON ===", flush=True)
perf = {"off": run_perf(True), "on": run_perf(False)}
print("  OFF:", perf["off"], flush=True)
print("  ON: ", perf["on"], flush=True)

print("=== [2/4] Warm ABBA (-r 5, stock UD-IQ2_XXS) ===", flush=True)
a1 = run_bench("A1_OFF", True)
b1 = run_bench("B1_ON", False)
b2 = run_bench("B2_ON", False)
a2 = run_bench("A2_OFF", True)
bsum = {}
for k in ("pp512","pp1024","pp2048","tg128"):
    off = round((a1[k]+a2[k])/2, 2); on = round((b1[k]+b2[k])/2, 2)
    bsum[k] = {"off": off, "on": on, "delta_pct": round(100*(on-off)/off, 2)}
    print(f"  => {k}: OFF={off:.2f}  ON={on:.2f}  delta={bsum[k]['delta_pct']:+.2f}%", flush=True)

print("=== [3/4] Greedy parity (-b 1024) ===", flush=True)
toff, pns = run_parity("OFF", True)
ton, _ = run_parity("ON", False)
exact = {p: (toff[p] == ton[p]) for p in toff}
print(f"  => parity={sum(exact.values())}/{len(exact)} prompt_n={pns} detail={exact}", flush=True)

print("=== [4/4] VRAM checks (BF16NoIQ1S 2x64K & Stock 1x256K) ===", flush=True)
vram = {
    "bf16_noiq1s_2x64k": check_vram("bf16_2x64k", PROMOTED, 131072, 2),
    "stock_1x256k": check_vram("stock_1x256k", STOCK, 262144, 1),
}

out = {"perf": perf, "bench_summary": bsum, "bench_runs": {"A1_OFF":a1,"B1_ON":b1,"B2_ON":b2,"A2_OFF":a2}, "parity": {"exact_n": sum(exact.values()), "total": len(exact), "prompt_n": pns, "by_prompt": exact}, "vram": vram}
(OUT_DIR / "7c1_verify.json").write_text(json.dumps(out, indent=2) + "\n")
print("TRACK_7C1_VERIFY_DONE", flush=True)
