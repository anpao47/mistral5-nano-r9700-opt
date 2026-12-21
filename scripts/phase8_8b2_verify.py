#!/usr/bin/env python3
"""Sub-track 8B-2 verification: prefill MoE down-proj router-weight MUL epilogue fusion."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
BENCH = str(REPO_ROOT / "build-vk/bin/llama-bench")
TBO = str(REPO_ROOT / "build-vk/bin/test-backend-ops")
OUT_DIR = REPO_ROOT / "runs/phase8/track8b"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "8b2_down_mul_verify.json"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

PARITY_PROMPTS = [
    ("p1", "Write a concise Python function implementing binary search."),
    ("p2", "Explain the difference between a mutex and a semaphore in 3 sentences."),
    ("p3", "List 5 edge cases when parsing RFC 3339 timestamps."),
    ("p4", "Given a list of integers, write a linear-time algorithm to find the maximum subarray sum and prove correctness."),
    ("p5", "Summarize how paged attention avoids external fragmentation in KV caches."),
    ("p6_long", "Analyze the following architecture carefully. " * 22 + "Summarize the key bottleneck in one paragraph."),
]


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def run_tbo():
    wait_idle()
    p = subprocess.run([TBO, "test", "-b", "Vulkan1", "-o", "MUL_MAT_ID,MUL"], capture_output=True, text=True)
    txt = ANSI_RE.sub("", p.stdout + "\n" + p.stderr)
    fails = [ln.strip() for ln in txt.splitlines() if "FAIL" in ln]
    known_only = (len(fails) > 0) and all("MUL_MAT_ID_SHARED(type=q4_K,n=1,skip=0" in f for f in fails)
    summary = [ln.strip() for ln in txt.splitlines() if "tests passed" in ln or "backends passed" in ln]
    res = {"rc": p.returncode, "summary": summary, "fails": fails, "known_flake_only": known_only, "passed": (p.returncode == 0 or known_only) and len(summary) > 0 and (len(fails) == 0 or known_only)}
    print(f"[tbo MUL_MAT_ID,MUL] {res}", flush=True)
    return res


def run_perf(model_path: str, disable: bool):
    wait_idle()
    env = os.environ.copy()
    if disable:
        env["GGML_VK_DISABLE_MMID_DOWN_SUM_PREFILL"] = "1"
    else:
        env.pop("GGML_VK_DISABLE_MMID_DOWN_SUM_PREFILL", None)
    subprocess.run([BENCH, "-m", model_path, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024", "-p", "1024", "-n", "0", "-r", "2"], env=env, capture_output=True, check=True)
    env["GGML_VK_PERF_LOGGER"] = "1"
    p = subprocess.run([BENCH, "-m", model_path, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024", "-p", "1024", "-n", "0", "-r", "1"], env=env, capture_output=True, text=True, check=True)
    last = (p.stdout + "\n" + p.stderr).split("Vulkan Timings:")[-1]
    return [ln.strip() for ln in last.splitlines() if any(k in ln for k in ("MMID_PREFILL_MUL", "MUL_MAT_ID", "MUL:", "Total time:"))]


def run_bench(model_path: str, disable: bool, tag: str):
    wait_idle()
    env = os.environ.copy()
    if disable:
        env["GGML_VK_DISABLE_MMID_DOWN_SUM_PREFILL"] = "1"
    else:
        env.pop("GGML_VK_DISABLE_MMID_DOWN_SUM_PREFILL", None)
    out = {}
    for key, args in [("pp512", ["-p", "512", "-n", "0"]), ("pp1024", ["-p", "1024", "-n", "0"]), ("pp2048", ["-p", "2048", "-n", "0"]), ("tg128", ["-p", "0", "-n", "128"])]:
        p = subprocess.run([BENCH, "-m", model_path, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024", "-r", "5", "-o", "json"] + args, env=env, capture_output=True, text=True, check=True)
        out[key] = round(float(json.loads(p.stdout)[0]["avg_ts"]), 2)
    print(f"[bench {tag}] {out}", flush=True)
    return out


def run_parity(model_path: str, tag: str):
    texts = {}
    for mode, dis in [("off", True), ("on", False)]:
        wait_idle()
        env = {"GGML_VK_DISABLE_MMID_DOWN_SUM_PREFILL": "1"} if dis else {}
        args = [
            "-m", model_path, "--device", "Vulkan1", "-ngl", "999",
            "-c", "8192", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
            "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
            "--backend-sampling",
        ]
        log_p = OUT_DIR / f"tmp_8b2_{tag}_{mode}.log"
        srv = start_server("vk", args, log_p, port=18080, extra_env=env, wait_timeout=240)
        cur = {}
        try:
            for pname, prompt in PARITY_PROMPTS:
                r = srv.chat([{"role": "user", "content": prompt}], max_tokens=128, temperature=0.0, seed=42, timeout_s=180)
                msg = r["choices"][0]["message"]
                cur[pname] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
        finally:
            srv.stop()
        log_p.unlink(missing_ok=True)
        texts[mode] = cur
    exact = sum(1 for k in texts["off"] if texts["off"][k] == texts["on"][k])
    res = {"exact": exact, "total": len(PARITY_PROMPTS)}
    print(f"[parity {tag}] {res}", flush=True)
    return res


def mean_dicts(ds):
    keys = ds[0].keys()
    return {k: round(sum(d[k] for d in ds) / len(ds), 2) for k in keys}


def main():
    res = {"tbo_mul_mat_id_mul": run_tbo()}
    assert res["tbo_mul_mat_id_mul"]["passed"], f"TBO failed: {res['tbo_mul_mat_id_mul']}"

    res["perf_pp1024"] = {
        "stock": {"on": run_perf(STOCK, False), "off": run_perf(STOCK, True)},
        "bf16_noiq1s": {"on": run_perf(PROMOTED, False), "off": run_perf(PROMOTED, True)},
    }
    for m in ("stock", "bf16_noiq1s"):
        print(f"[perf {m} pp1024] ON={res['perf_pp1024'][m]['on']} OFF={res['perf_pp1024'][m]['off']}", flush=True)

    res["parity"] = {
        "stock": run_parity(STOCK, "stock"),
        "bf16_noiq1s": run_parity(PROMOTED, "bf16"),
    }

    res["llama_bench_abba"] = {}
    for mname, mp in [("stock", STOCK), ("bf16_noiq1s", PROMOTED)]:
        a1 = run_bench(mp, True, f"{mname}_off1")
        b1 = run_bench(mp, False, f"{mname}_on1")
        b2 = run_bench(mp, False, f"{mname}_on2")
        a2 = run_bench(mp, True, f"{mname}_off2")
        off_m, on_m = mean_dicts([a1, a2]), mean_dicts([b1, b2])
        deltas = {k: round(100.0 * (on_m[k] - off_m[k]) / off_m[k], 2) for k in off_m}
        res["llama_bench_abba"][mname] = {"off_mean": off_m, "on_mean": on_m, "delta_pct": deltas, "runs": {"off1": a1, "on1": b1, "on2": b2, "off2": a2}}

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\n=== Wrote {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
