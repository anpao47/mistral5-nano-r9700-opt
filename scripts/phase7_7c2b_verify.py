#!/usr/bin/env python3
"""Track 7C-2b verification: MMID_PREFILL_RELU_SQR perf logger, warm ABBA, parity, PPL, and mc=64 ITL."""
import json, os, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BENCH = str(REPO_ROOT / "build-vk/bin/llama-bench")
PPL_BIN = str(REPO_ROOT / "build-vk/bin/llama-perplexity")
ITL_PY = "/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_concurrent_itl.py"
EVAL_TXT = Path("/tmp/phase6_6d_heldout_eval.txt")
OUT_DIR = REPO_ROOT / "runs/phase7/track7c"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000: return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")

def run_perf(disable_act: bool):
    wait_idle()
    env = os.environ.copy()
    if disable_act: env["GGML_VK_DISABLE_MMID_ACT_FUSE"] = "1"
    else: env.pop("GGML_VK_DISABLE_MMID_ACT_FUSE", None)
    subprocess.run([BENCH, "-m", STOCK, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024", "-p", "1024", "-n", "0", "-r", "2"], env=env, capture_output=True, check=True)
    env["GGML_VK_PERF_LOGGER"] = "1"
    p = subprocess.run([BENCH, "-m", STOCK, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024", "-p", "1024", "-n", "0", "-r", "1"], env=env, capture_output=True, text=True, check=True)
    last = (p.stdout + "\n" + p.stderr).split("Vulkan Timings:")[-1]
    return [ln.strip() for ln in last.splitlines() if any(k in ln for k in ("MMID_PREFILL_RELU_SQR", "MUL_MAT_ID", "SCALE+TANH+SCALE+RELU+SQR", "Total time:"))]

def run_bench(tag: str, mpath: str, disable_act: bool):
    wait_idle()
    env = os.environ.copy()
    if disable_act: env["GGML_VK_DISABLE_MMID_ACT_FUSE"] = "1"
    else: env.pop("GGML_VK_DISABLE_MMID_ACT_FUSE", None)
    res = {}
    for fp, fn, key in [("512","0","pp512"),("1024","0","pp1024"),("2048","0","pp2048"),("0","128","tg128")]:
        c = [BENCH, "-m", mpath, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-r", "5", "-o", "json"]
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

def run_parity(tag: str, disable_act: bool):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable_act: env["GGML_VK_DISABLE_MMID_ACT_FUSE"] = "1"
    args = [
        "-m", STOCK, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
    ]
    log_p = OUT_DIR / f"7c2b_par_{tag}.log"
    srv = start_server("vk", args, log_p, port=18080, extra_env=env, wait_timeout=240)
    texts = {}
    try:
        srv.chat([{"role":"user","content":"Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in list(PROMPTS) + [EXTRA_128]:
            r = srv.chat(msgs, max_tokens=256, temperature=0.0, seed=42, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts[pname] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
    finally:
        srv.stop()
    log_p.unlink(missing_ok=True)
    return texts

def run_ppl(tag: str, disable_act: bool):
    wait_idle()
    env = os.environ.copy()
    if disable_act: env["GGML_VK_DISABLE_MMID_ACT_FUSE"] = "1"
    else: env.pop("GGML_VK_DISABLE_MMID_ACT_FUSE", None)
    p = subprocess.run([PPL_BIN, "-m", STOCK, "-ngl", "99", "-dev", "Vulkan1", "-fa", "on", "-b", "1024", "-ub", "1024", "-c", "512", "--chunks", "10", "-f", str(EVAL_TXT)], env=env, capture_output=True, text=True, check=True)
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", p.stdout + "\n" + p.stderr)
    assert m
    rec = {"ppl": float(m.group(1)), "se": float(m.group(2))}
    print(f"  [PPL {tag}] {rec}", flush=True)
    return rec

def run_itl(label: str, mpath: str):
    wait_idle()
    args = [
        "-m", mpath, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--no-context-shift", "--cache-reuse", "0", "--slot-prompt-similarity", "0.50",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--spec-draft-longctx-pos", "24576", "--spec-draft-longctx-n", "2",
        "--spec-draft-batch-slots", "1", "--spec-draft-batch-n", "2",
        "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "28",
        "--prefill-itl-target-ms", "100", "--prefill-itl-min-chunk", "64",
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]
    out_j = OUT_DIR / f"7c2b_itl_{label}.json"
    log_p = OUT_DIR / f"7c2b_itl_{label}.log"
    srv = start_server("vk", args, log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
    try:
        subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", label, "--out-json", str(out_j)], check=True)
        d = json.loads(out_j.read_text())
        d["server_telemetry"] = {"peak_vram_mib": round(srv.peak_vram_mib, 1), "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1)}
        out_j.write_text(json.dumps(d, indent=2) + "\n")
    finally:
        srv.stop()
    log_p.unlink(missing_ok=True)
    return d["server_telemetry"]

print("=== [1/4] Warm PERF_LOGGER OFF vs ON ===", flush=True)
perf = {"off": run_perf(True), "on": run_perf(False)}
print("--- OFF ---", flush=True)
for l in perf["off"]: print("  " + l, flush=True)
print("--- ON ---", flush=True)
for l in perf["on"]: print("  " + l, flush=True)

print("=== [2/4] Warm ABBA (-r 5) stock & bf16noiq1s ===", flush=True)
abba = {}
for mtag, mp in [("stock", STOCK), ("bf16noiq1s", PROMOTED)]:
    a1 = run_bench(f"{mtag}_A1_OFF", mp, True)
    b1 = run_bench(f"{mtag}_B1_ON", mp, False)
    b2 = run_bench(f"{mtag}_B2_ON", mp, False)
    a2 = run_bench(f"{mtag}_A2_OFF", mp, True)
    bsum = {}
    for k in ("pp512","pp1024","pp2048","tg128"):
        off = round((a1[k]+a2[k])/2, 2); on = round((b1[k]+b2[k])/2, 2)
        dp = round(100*(on-off)/off, 2)
        bsum[k] = {"off": off, "on": on, "delta_pct": dp}
        print(f"  [{mtag}] => {k}: OFF={off:.2f}  ON={on:.2f}  delta={dp:+.2f}%", flush=True)
    abba[mtag] = {"summary": bsum, "runs": {"A1_OFF":a1,"B1_ON":b1,"B2_ON":b2,"A2_OFF":a2}}

print("=== [3/4] Parity & PPL ===", flush=True)
toff = run_parity("OFF", True)
ton  = run_parity("ON", False)
exact = {p: (toff[p] == ton[p]) for p in toff}
poff = run_ppl("OFF", True)
pon  = run_ppl("ON", False)
dppl = round(pon["ppl"] - poff["ppl"], 5)
print(f"  => parity={sum(exact.values())}/{len(exact)} {exact} dPPL={dppl:+.5f}", flush=True)

print("=== [4/4] 2x64K mc=64 ITL (stock & bf16noiq1s) ===", flush=True)
itl = {
    "stock": run_itl("stock", STOCK),
    "bf16noiq1s": run_itl("bf16noiq1s", PROMOTED),
}

out = {"perf": perf, "abba": abba, "parity": {"exact_n": sum(exact.values()), "total": len(exact), "by_prompt": exact, "ppl_off": poff, "ppl_on": pon, "delta_ppl": dppl}, "itl_telem": itl}
(OUT_DIR / "7c2b_mmid_act_verify.json").write_text(json.dumps(out, indent=2) + "\n")
print("TRACK_7C2B_DONE", flush=True)
