#!/usr/bin/env python3
"""Phase 21 Track 21A: Warm ABBA benchmark for adaptive Vulkan fence spin-polling.

Compares:
  A1/A2: GGML_VK_DISABLE_FENCE_SPIN=1 (upstream almost_ready_fence + 1000x YIELD)
  B1/B2: Default Track 21A ON (GGML_VK_FENCE_SPIN_US=15000, skips almost_ready on short runs)

Measures:
  - test-backend-ops -b Vulkan1 -o MUL_MAT (ON & OFF)
  - llama-bench d0_tg128, d8192_tg128, d0_pp1024 (r=5)
  - canon5_d0 greedy & sampled via llama-server (1x96K), checking 5/5 SHA-256 parity
  - code_edit_clean (mod_nm12_m3), checking 3/3 SHA-256 parity

Public-safe: zero hardcoded IPs, personal paths, private repo names, or secrets.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import phase21_spec_hermes_bench as b21  # noqa: E402

BIN_DIR = REPO_ROOT / "build-vk/bin"
MODEL = b21.DEFAULT_MODEL
OUT = REPO_ROOT / "runs/phase21/track21a/abba_21a.json"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mK]")


def run_cmd(cmd: list[str], env_extra: dict[str, str]) -> str:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(BIN_DIR) + (f":{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else "")
    env.update(env_extra)
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    return ANSI_RE.sub("", p.stdout + "\n" + p.stderr)


def parse_tbo(out: str) -> str:
    m = re.search(r"(\d+/\d+)\s+tests passed", out)
    return m.group(1) if m else "UNKNOWN"


def run_bench(label: str, env_extra: dict[str, str]) -> dict[str, float]:
    b21.wait_gpu_idle()
    base = [
        str(BIN_DIR / "llama-bench"),
        "-m", MODEL,
        "-dev", "Vulkan1",
        "-sm", "none",
        "-ngl", "999",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-fa", "1",
        "-b", "1024", "-ub", "1024",
        "-o", "json",
    ]
    res: dict[str, float] = {}
    for name, extra in [
        ("d0_tg128", ["-p", "0", "-n", "128", "-d", "0", "-r", "5"]),
        ("d8192_tg128", ["-p", "0", "-n", "128", "-d", "8192", "-r", "5"]),
        ("d0_pp1024", ["-p", "1024", "-n", "0", "-d", "0", "-r", "5"]),
    ]:
        out = run_cmd(base + extra, env_extra)
        # Extract JSON array from stdout
        s_idx = out.find("[")
        e_idx = out.rfind("]")
        arr = json.loads(out[s_idx:e_idx + 1])
        res[name] = round(float(arr[0]["avg_ts"]), 2)
    print(f"  [bench {label}] {res}", flush=True)
    return res


def run_server_leg(label: str, env_extra: dict[str, str], spec_preset: str) -> dict[str, Any]:
    b21.wait_gpu_idle()
    log_path = OUT.parent / f"server_{label}_{spec_preset}.log"
    proc = b21.start_llama_server(
        bin_dir=BIN_DIR,
        model_path=MODEL,
        port=18080,
        ctx=98304,
        np_slots=1,
        spec_args=b21.SPEC_PRESETS[spec_preset],
        reasoning_budget=4096,
        env_extra=env_extra,
        log_path=log_path,
    )
    mon = b21.VramMonitor(proc.pid)
    mon.start()
    try:
        b21.post_chat(18080, {
            "model": "mistral5-nano-max",
            "messages": [{"role": "user", "content": "Reply OK."}],
            "max_tokens": 4,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        c5 = b21.run_canon5(18080) if spec_preset == "none" else None
        ce = b21.run_code_edit_clean(18080) if spec_preset == "mod_nm12_m3" else None
    finally:
        b21.stop_llama_server(proc)
        tel = mon.stop()
        b21.wait_gpu_idle()
    out: dict[str, Any] = {"telemetry": tel}
    if c5 is not None:
        out["canon5"] = c5
        print(f"  [srv {label} none] g={c5['greedy']['mean_tg_tps']} agg={c5['greedy']['agg_tg_tps']} s={c5['sampled']['mean_tg_tps']} vram={tel['peak_vram_mib']}", flush=True)
    if ce is not None:
        out["code_edit_clean"] = ce
        print(f"  [srv {label} nm12_m3] ce={ce['mean_tg_tps']} agg={ce['agg_tg_tps']} acc={ce['acc_pct']}% vram={tel['peak_vram_mib']}", flush=True)
    return out


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    env_off = {"GGML_VK_DISABLE_FENCE_SPIN": "1"}
    env_on = {}  # default ON (15000 us)

    print("[21A] TBO MUL_MAT checks ...", flush=True)
    tbo_on = parse_tbo(run_cmd([str(BIN_DIR / "test-backend-ops"), "test", "-b", "Vulkan1", "-o", "MUL_MAT"], env_on))
    tbo_off = parse_tbo(run_cmd([str(BIN_DIR / "test-backend-ops"), "test", "-b", "Vulkan1", "-o", "MUL_MAT"], env_off))
    print(f"  TBO MUL_MAT ON={tbo_on} OFF={tbo_off}", flush=True)

    legs = [("A1_off", env_off), ("B1_on", env_on), ("B2_on", env_on), ("A2_off", env_off)]
    bench_rows: dict[str, dict[str, float]] = {}
    srv_none: dict[str, dict[str, Any]] = {}
    srv_spec: dict[str, dict[str, Any]] = {}

    for name, env in legs:
        bench_rows[name] = run_bench(name, env)
    for name, env in legs:
        srv_none[name] = run_server_leg(name, env, "none")
    for name, env in legs[:2]:
        srv_spec[name] = run_server_leg(name, env, "mod_nm12_m3")

    def mean2(d: dict[str, float], k1: str, k2: str) -> dict[str, float]:
        return {m: round((d[k1] if False else 0), 2) for m in []}

    off_bench = {k: round((bench_rows["A1_off"][k] + bench_rows["A2_off"][k]) / 2.0, 2) for k in ("d0_tg128", "d8192_tg128", "d0_pp1024")}
    on_bench = {k: round((bench_rows["B1_on"][k] + bench_rows["B2_on"][k]) / 2.0, 2) for k in ("d0_tg128", "d8192_tg128", "d0_pp1024")}
    bench_delta_pct = {k: round(100.0 * (on_bench[k] - off_bench[k]) / off_bench[k], 2) for k in off_bench}

    off_c5_g = round((srv_none["A1_off"]["canon5"]["greedy"]["mean_tg_tps"] + srv_none["A2_off"]["canon5"]["greedy"]["mean_tg_tps"]) / 2.0, 2)
    on_c5_g = round((srv_none["B1_on"]["canon5"]["greedy"]["mean_tg_tps"] + srv_none["B2_on"]["canon5"]["greedy"]["mean_tg_tps"]) / 2.0, 2)
    off_c5_s = round((srv_none["A1_off"]["canon5"]["sampled"]["mean_tg_tps"] + srv_none["A2_off"]["canon5"]["sampled"]["mean_tg_tps"]) / 2.0, 2)
    on_c5_s = round((srv_none["B1_on"]["canon5"]["sampled"]["mean_tg_tps"] + srv_none["B2_on"]["canon5"]["sampled"]["mean_tg_tps"]) / 2.0, 2)

    base_shas = srv_none["A1_off"]["canon5"]["greedy"]["shas"]
    sha_match_on = sum(1 for k, v in srv_none["B1_on"]["canon5"]["greedy"]["shas"].items() if base_shas.get(k) == v)
    ce_base = srv_spec["A1_off"]["code_edit_clean"]["shas"]
    ce_sha = sum(1 for k, v in srv_spec["B1_on"]["code_edit_clean"]["shas"].items() if ce_base.get(k) == v)

    summary = {
        "tbo_mul_mat_on": tbo_on,
        "tbo_mul_mat_off": tbo_off,
        "bench_legs": bench_rows,
        "bench_off_mean": off_bench,
        "bench_on_mean": on_bench,
        "bench_delta_pct": bench_delta_pct,
        "canon5_off_greedy_mean": off_c5_g,
        "canon5_on_greedy_mean": on_c5_g,
        "canon5_greedy_delta_pct": round(100.0 * (on_c5_g - off_c5_g) / off_c5_g, 2),
        "canon5_off_sampled_mean": off_c5_s,
        "canon5_on_sampled_mean": on_c5_s,
        "canon5_sampled_delta_pct": round(100.0 * (on_c5_s - off_c5_s) / off_c5_s, 2),
        "canon5_greedy_sha_match": f"{sha_match_on}/5",
        "code_edit_off_mean": srv_spec["A1_off"]["code_edit_clean"]["mean_tg_tps"],
        "code_edit_on_mean": srv_spec["B1_on"]["code_edit_clean"]["mean_tg_tps"],
        "code_edit_delta_pct": round(100.0 * (srv_spec["B1_on"]["code_edit_clean"]["mean_tg_tps"] - srv_spec["A1_off"]["code_edit_clean"]["mean_tg_tps"]) / srv_spec["A1_off"]["code_edit_clean"]["mean_tg_tps"], 2),
        "code_edit_sha_match": f"{ce_sha}/3",
        "srv_none": srv_none,
        "srv_spec": srv_spec,
    }
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[21A SUMMARY]", json.dumps({k: v for k, v in summary.items() if k not in ("srv_none", "srv_spec", "bench_legs")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
