#!/usr/bin/env python3
"""Phase 3 Track 3F Gate 2: Full test-backend-ops -b Vulkan1 + Greedy/Toggle/Budget Parity."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
BIN_DIR = ROOT / "build-vk/bin"
SRV_BIN = BIN_DIR / "llama-server"
OPS_BIN = BIN_DIR / "test-backend-ops"
MODEL = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
MTP = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3 = ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin"
OUT_LOG = ROOT / "runs/phase3/track3f/gate2_test_backend_ops.log"
OUT_JSON = ROOT / "runs/phase3/track3f/gate2_ops_parity.json"
PORT = 18080
URL = f"http://127.0.0.1:{PORT}"
DEV = Path("/sys/class/drm/card1/device")

PROMPTS = [
    ("py_sort", "Write a concise Python function for merge sort with type hints."),
    ("math", "A train leaves A at 60 mph and another leaves B (240 miles away) at 80 mph 30 minutes later. When do they meet? Show exact fractions."),
    ("json", "Output a JSON object with keys city, country, population for Tokyo."),
    ("cpp", "Explain std::move vs std::forward in 3 concise bullet points."),
    ("code", "Write a Python function to reverse a singly linked list iteratively."),
]


def vram_mib() -> float:
    return int((DEV / "mem_info_vram_used").read_text().strip()) / (1024 * 1024)


def wait_idle(limit=500.0, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if vram_mib() < limit:
            return
        time.sleep(1.0)
    raise RuntimeError(f"VRAM not idle: {vram_mib():.1f}")


def wait_health(proc, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("health timeout")


def post(path: str, body: dict, timeout=180) -> dict:
    req = urllib.request.Request(
        f"{URL}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def run_ops() -> dict:
    wait_idle()
    print("=== Gate 2A: Full test-backend-ops -b Vulkan1 ===", flush=True)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(BIN_DIR)
    t0 = time.time()
    with open(OUT_LOG, "w") as lf:
        p = subprocess.run(
            [str(OPS_BIN), "-b", "Vulkan1"],
            stdout=lf, stderr=subprocess.STDOUT, env=env, check=False
        )
    dt = round(time.time() - t0, 2)
    text = OUT_LOG.read_text(errors="replace")
    m_all = re.findall(r"(\d+)/(\d+) tests passed", text)
    failed_lines = [ln.strip() for ln in text.splitlines() if "FAIL" in ln or "failed" in ln.lower()]
    # Keep concise summary of failures
    ops_passed, ops_total = (int(m_all[-1][0]), int(m_all[-1][1])) if m_all else (0, 0)
    print(f"  rc={p.returncode} wall={dt}s summary={m_all[-1] if m_all else 'N/A'} fail_lines={len(failed_lines)}", flush=True)
    for ln in failed_lines[:20]:
        print("   ", ln, flush=True)
    return {
        "rc": p.returncode,
        "wall_s": dt,
        "passed": ops_passed,
        "total": ops_total,
        "all_summaries": m_all,
        "failed_lines": failed_lines[:50],
    }


def start_and_run(name: str, extra_args: list, extra_env: dict, fn):
    wait_idle()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(BIN_DIR)
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = str(DVM3)
    env.update(extra_env)
    log_path = ROOT / "runs/phase3/track3f" / f"gate2_{name}.log"
    cmd = [
        str(SRV_BIN), "-m", MODEL, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "512", "-ub", "512",
        "--host", "127.0.0.1", "--port", str(PORT),
    ] + extra_args
    print(f"\n=== Gate 2B Arm: {name} ===", flush=True)
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            wait_health(proc)
            return fn()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            time.sleep(2.0)


def gen_greedy(max_tokens=160) -> dict:
    out = {}
    for k, prompt in PROMPTS:
        d = post("/v1/chat/completions", {
            "model": "nemochonk",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": max_tokens,
            "cache_prompt": False,
        })
        msg = d["choices"][0]["message"]
        out[k] = (msg.get("reasoning_content") or "") + "|||" + (msg.get("content") or "")
    return out


def gen_logprobs(n_tokens=8) -> dict:
    prompt = "The capital of France is Paris, and the capital of Germany is"
    d = post("/completion", {
        "prompt": prompt,
        "n_predict": n_tokens,
        "temperature": 0.0,
        "seed": 42,
        "n_probs": 5,
        "cache_prompt": False,
    })
    return {
        "content": d.get("content", ""),
        "probs": d.get("completion_probabilities", []),
    }


def compare(ref: dict, cand: dict) -> dict:
    exact = sum(1 for k in ref if ref[k] == cand.get(k))
    mism = [k for k in ref if ref[k] != cand.get(k)]
    return {"exact": exact, "total": len(ref), "mismatch": mism}


def main():
    ops = run_ops()

    mtp_args = [
        "-md", MTP, "-ngld", "999", "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
    ]
    bs_args = mtp_args + ["--backend-sampling"]
    rb_args = mtp_args + [
        "--reasoning-budget", "128",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]

    # 1. Default opt2 (dmax=2, --backend-sampling)
    opt2_d2 = start_and_run("opt2_d2_bs", bs_args, {}, gen_greedy)
    # 2. dmax=0 parity (no MTP)
    opt2_d0 = start_and_run("opt2_d0", ["--backend-sampling"], {}, gen_greedy)
    # 3. Disable toggles against opt2_d2_bs
    toggles = {
        "no_argmax_mp": {"GGML_VK_DISABLE_ARGMAX_MP": "1"},
        "no_gdp_conv": {"GGML_VK_DISABLE_GDP_CONV_FUSE": "1"},
        "no_gdp_gdn": {"GGML_VK_DISABLE_GDP_GDN_FUSE": "1"},
        "no_hc_opt": {"GGML_VK_DISABLE_HC_OPT": "1"},
        "no_all_phase3": {
            "GGML_VK_DISABLE_ARGMAX_MP": "1",
            "GGML_VK_DISABLE_GDP_CONV_FUSE": "1",
            "GGML_VK_DISABLE_GDP_GDN_FUSE": "1",
            "GGML_VK_DISABLE_HC_OPT": "1",
        },
    }
    toggle_cmp = {}
    for tname, tenv in toggles.items():
        res = start_and_run(tname, bs_args, tenv, gen_greedy)
        c = compare(opt2_d2, res)
        toggle_cmp[tname] = c
        print(f"  parity opt2_d2 vs {tname}: {c}", flush=True)

    # 4. --reasoning-budget 128 CPU vs GPU forcing
    rb_cpu = start_and_run("rb128_cpu", rb_args, {}, gen_greedy)
    rb_gpu = start_and_run("rb128_gpu", rb_args + ["--backend-sampling"], {}, gen_greedy)
    rb_cmp = compare(rb_cpu, rb_gpu)
    print(f"  parity rb128 CPU vs GPU: {rb_cmp}", flush=True)

    # 5. Logprob delta HC_OPT ON vs OFF vs NOFUSE (dmax=0 deterministic prompt)
    lp_on = start_and_run("lp_hc_on", [], {}, gen_logprobs)
    lp_off = start_and_run("lp_hc_off", [], {"GGML_VK_DISABLE_HC_OPT": "1"}, gen_logprobs)
    lp_nf = start_and_run("lp_nofuse", [], {"GGML_VK_DISABLE_FUSION": "1"}, gen_logprobs)

    def max_lp_diff(a, b):
        mx = 0.0
        toks_match = 0
        pa = a["probs"]
        pb = b["probs"]
        for xa, xb in zip(pa, pb):
            if xa.get("id") == xb.get("id"):
                toks_match += 1
            ta = {t["id"]: t["logprob"] for t in xa.get("top_logprobs", [])}
            tb = {t["id"]: t["logprob"] for t in xb.get("top_logprobs", [])}
            for tid in set(ta) & set(tb):
                mx = max(mx, abs(ta[tid] - tb[tid]))
        return {"toks_match": toks_match, "total": len(pa), "max_abs_logprob_diff": round(mx, 6)}

    lp_summary = {
        "on_vs_off": max_lp_diff(lp_on, lp_off),
        "on_vs_nofuse": max_lp_diff(lp_on, lp_nf),
        "off_vs_nofuse": max_lp_diff(lp_off, lp_nf),
        "text_on_eq_off": lp_on["content"] == lp_off["content"],
        "text_on_eq_nofuse": lp_on["content"] == lp_nf["content"],
    }
    print(f"  logprobs HC_OPT: {lp_summary}", flush=True)

    # Compare d0 vs d2 too (note: MTP speculative numerical order can vary slightly, record it)
    d0_vs_d2 = compare(opt2_d0, opt2_d2)
    print(f"  parity d0 vs d2: {d0_vs_d2}", flush=True)

    out = {
        "test_backend_ops": ops,
        "toggle_parity_vs_opt2_d2": toggle_cmp,
        "d0_vs_d2_parity": d0_vs_d2,
        "rb128_cpu_vs_gpu_parity": rb_cmp,
        "hc_opt_logprob_parity": lp_summary,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print("\nWrote", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
