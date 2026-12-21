#!/usr/bin/env python3
"""Track 7A-1: qkv_concat gate 128->64 verification, warm ABBA, parity, and mc=64 ITL."""
import json, os, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BENCH = str(REPO_ROOT / "build-vk/bin/llama-bench")
ITL_PY = "/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_concurrent_itl.py"
OUT_DIR = REPO_ROOT / "runs/phase7/track7a"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def check_idle():
    for _ in range(60):
        vram = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if vram < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {vram} bytes")

def run_perf_logger(disable_64: bool) -> dict:
    check_idle()
    env = os.environ.copy()
    env["GGML_VK_PERF_LOGGER"] = "1"
    if disable_64:
        env["GGML_VK_DISABLE_QKV_CONCAT_64"] = "1"
    else:
        env.pop("GGML_VK_DISABLE_QKV_CONCAT_64", None)
    cmd = [BENCH, "-m", STOCK, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "64", "-ub", "64", "-p", "64", "-n", "0", "-r", "1"]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    txt = p.stdout + "\n" + p.stderr
    last = txt.split("Vulkan Timings:")[-1]
    keep = {}
    for ln in last.splitlines():
        ls = ln.strip()
        for key in ("FUSED_QKV_CONCAT", "CONCAT", "MUL_MAT", "GDP_PREFILL_CONV_SILU", "Total time:"):
            if ls.startswith(key) or (key != "Total time:" and f" {key} " in f" {ls} "):
                keep[key] = keep.get(key, []) + [ls]
    return {"disable_64": disable_64, "lines": keep, "tail": last.strip().splitlines()[-25:]}

def run_bench(tag: str, disable_64: bool) -> dict:
    check_idle()
    env = os.environ.copy()
    if disable_64:
        env["GGML_VK_DISABLE_QKV_CONCAT_64"] = "1"
    else:
        env.pop("GGML_VK_DISABLE_QKV_CONCAT_64", None)
    res = {}
    for bsz, fp, fn, key in [
        ("64", "64", "0", "pp64"),
        ("1024", "1024", "0", "pp1024"),
        ("1024", "0", "128", "tg128"),
    ]:
        c = [BENCH, "-m", STOCK, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-r", "5", "-o", "json"]
        if fp != "0":
            c += ["-b", bsz, "-ub", bsz, "-p", fp, "-n", "0"]
        else:
            c += ["-p", "0", "-n", fn]
        p = subprocess.run(c, env=env, capture_output=True, text=True, check=True)
        row = json.loads(p.stdout)[0]
        res[key] = round(float(row["avg_ts"]), 2)
        res[f"{key}_std"] = round(float(row.get("stddev_ts", 0.0)), 2)
    print(f"  [bench {tag}] pp64={res['pp64']:.2f} (+/-{res['pp64_std']:.2f})  pp1024={res['pp1024']:.2f}  tg128={res['tg128']:.2f}", flush=True)
    return res

EXTRA_128_PROMPT = (
    "long_n64_check",
    [{"role": "user", "content": (
        "Provide a concise technical summary of how hybrid state-space and attention architectures "
        "combine gated delta rule recurrence with grouped-query attention in modern long-context "
        "language models. Cover: (1) constant-size recurrent state memory scaling versus linear KV "
        "cache growth, (2) causal depthwise convolution preprocessing over QKV projections, "
        "(3) chunked parallel prefill via matrix multiplication versus sequential token-by-token "
        "decode updates, and (4) practical trade-offs for speculative decoding and KV cache eviction."
    )}],
)

def run_parity(tag: str, disable_64: bool):
    check_idle()
    log_path = OUT_DIR / f"7a1_parity_{tag}.log"
    extra_env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable_64:
        extra_env["GGML_VK_DISABLE_QKV_CONCAT_64"] = "1"
    args = [
        "-m", STOCK, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "64", "-ub", "64",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
    ]
    srv = start_server("vk", args, log_path, port=18080, extra_env=extra_env, wait_timeout=240)
    texts = {}
    prompt_ns = {}
    tgs = []
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in list(PROMPTS) + [EXTRA_128_PROMPT]:
            res = srv.chat(msgs, max_tokens=256, temperature=0.0, seed=42, timeout_s=240)
            tim = res.get("timings", {})
            msg = res["choices"][0]["message"]
            texts[pname] = (msg.get("reasoning_content") or "") + "\n<<CONTENT>>\n" + (msg.get("content") or "")
            prompt_ns[pname] = int(tim.get("prompt_n", 0) or 0)
            if pname != "long_n64_check":
                tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
    finally:
        srv.stop()
    log_path.unlink(missing_ok=True)
    rec = {"mean_tg_tps": round(sum(tgs)/len(tgs), 2), "prompt_n": prompt_ns, "peak_vram_mib": round(srv.peak_vram_mib, 1), "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1)}
    print(f"  [parity {tag}] mean_tg={rec['mean_tg_tps']} prompt_n={prompt_ns}", flush=True)
    return rec, texts

def srv_2x64_args(mpath: str):
    return [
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

def run_itl(label: str, mpath: str, disable_64: bool, out_json: Path):
    check_idle()
    log_path = OUT_DIR / f"7a1_itl_{label}.log"
    extra_env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable_64:
        extra_env["GGML_VK_DISABLE_QKV_CONCAT_64"] = "1"
    srv = start_server("vk", srv_2x64_args(mpath), log_path, port=18080, extra_env=extra_env, wait_timeout=300)
    try:
        subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", label, "--out-json", str(out_json)], check=True)
        d = json.loads(out_json.read_text())
        d["server_telemetry"] = {"peak_vram_mib": round(srv.peak_vram_mib, 1), "peak_rss_gib": round(srv.peak_rss_gib, 2), "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1)}
        out_json.write_text(json.dumps(d, indent=2) + "\n")
    finally:
        srv.stop()
    log_path.unlink(missing_ok=True)
    print(f"  [itl {label}] vram={d['server_telemetry']['peak_vram_mib']} MiB swap_d={d['server_telemetry']['peak_swap_delta_mib']}", flush=True)

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "perf"):
        print("=== [1/4] GGML_VK_PERF_LOGGER pp64 OFF vs ON ===", flush=True)
        perf = {"off": run_perf_logger(True), "on": run_perf_logger(False)}
        (OUT_DIR / "7a1_perf_logger.json").write_text(json.dumps(perf, indent=2) + "\n")
        for k in ("off", "on"):
            print(f"  [{k}] Total: {perf[k]['lines'].get('Total time:', [])}", flush=True)
            print(f"  [{k}] FUSED_QKV_CONCAT: {perf[k]['lines'].get('FUSED_QKV_CONCAT', [])}", flush=True)
            print(f"  [{k}] CONCAT: {perf[k]['lines'].get('CONCAT', [])}", flush=True)
    if mode in ("all", "abba"):
        print("=== [2/4] Warm ABBA (-r 5) ===", flush=True)
        ba1 = run_bench("A1_OFF", True)
        bb1 = run_bench("B1_ON", False)
        bb2 = run_bench("B2_ON", False)
        ba2 = run_bench("A2_OFF", True)
        bsum = {}
        for k in ("pp64", "pp1024", "tg128"):
            off = round((ba1[k] + ba2[k]) / 2.0, 2)
            on = round((bb1[k] + bb2[k]) / 2.0, 2)
            bsum[k] = {"off": off, "on": on, "delta_pct": round(100.0 * (on - off) / off, 2)}
            print(f"  => {k}: OFF={off:.2f}  ON={on:.2f}  delta={bsum[k]['delta_pct']:+.2f}%", flush=True)
        print("=== [3/4] Greedy parity at -b 64 -ub 64 ===", flush=True)
        roff, toff = run_parity("OFF", True)
        ron, ton = run_parity("ON", False)
        exact = {p: (toff[p] == ton[p]) for p in toff}
        c5_names = [p for p, _ in PROMPTS]
        exact_c5 = sum(exact[p] for p in c5_names)
        print(f"  => parity canon5={exact_c5}/{len(c5_names)}  all={sum(exact.values())}/{len(exact)}  detail={exact}", flush=True)
        out = {
            "bench_summary": bsum,
            "bench_runs": {"A1_OFF": ba1, "B1_ON": bb1, "B2_ON": bb2, "A2_OFF": ba2},
            "parity": {"off": roff, "on": ron, "canon5_exact": f"{exact_c5}/{len(c5_names)}", "all_exact": f"{sum(exact.values())}/{len(exact)}", "by_prompt": exact},
        }
        (OUT_DIR / "7a1_abba.json").write_text(json.dumps(out, indent=2) + "\n")
    if mode in ("all", "itl"):
        print("=== [4/4] bench_concurrent_itl.py (mc=64) ===", flush=True)
        run_itl("opt6_7a1_stock_off", STOCK, True, OUT_DIR / "7a1_itl_stock_off.json")
        run_itl("opt6_7a1_stock_on", STOCK, False, OUT_DIR / "7a1_itl_stock_on.json")
        run_itl("opt6_7a1_bf16noiq1s_on", PROMOTED, False, OUT_DIR / "7a1_itl_bf16noiq1s_on.json")
    print("TRACK_7A1_SCRIPT_DONE", flush=True)

if __name__ == "__main__":
    main()
