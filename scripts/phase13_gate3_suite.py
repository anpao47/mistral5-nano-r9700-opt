#!/usr/bin/env python3
"""Track 13F Gate 3: certified perf & quality suite for mistral5-nano-opt12."""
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
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4
import phase0_qualify10 as q10_mod

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BENCH = str(REPO_ROOT / "build-vk/bin/llama-bench")
ITL_PY = "/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_concurrent_itl.py"
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
STEP1B = str(REPO_ROOT / "scripts/phase4_step1b_existing.py")
OUT_DIR = REPO_ROOT / "runs/phase13/gate3"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def bench_model(tag: str, mpath: str) -> dict:
    res = {}
    for d in (0, 8192):
        for flag_p, flag_n, key in [
            ("512", "0", f"d{d}_pp512"),
            ("1024", "0", f"d{d}_pp1124"),
            ("2048", "0", f"d{d}_pp2048"),
            ("0", "128", f"d{d}_tg128"),
        ]:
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


def srv_2x64_args(mpath: str, target_ms: int = 80, min_chunk: int = 32) -> list[str]:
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
        "--prefill-itl-target-ms", str(target_ms), "--prefill-itl-min-chunk", str(min_chunk),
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


def run_canon5(tag: str, mpath: str) -> dict:
    wait_idle()
    args = [
        "-m", mpath, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
    ]
    log_p = OUT_DIR / f"g3_c5_{tag}.log"
    srv = start_server("vk", args, log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=240)
    tgs = []
    tot_dn = 0
    tot_da = 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in PROMPTS:
            res = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=240)
            tim = res.get("timings", {})
            tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
            tot_dn += int(tim.get("draft_n", 0) or 0)
            tot_da += int(tim.get("draft_n_accepted", 0) or 0)
    finally:
        srv.stop()
        log_p.unlink(missing_ok=True)
    rec = {
        "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
        "per_prompt_tps": [round(x, 2) for x in tgs],
        "acc_rate": round(tot_da / tot_dn, 4) if tot_dn else None,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
    }
    print(f"  [canon5 {tag}] {rec}", flush=True)
    return rec


def main():
    print("=== [1/5] llama-bench r=5 (d=0, d=8192) ===", flush=True)
    lb_p = OUT_DIR / "gate3_llama_bench.json"
    if lb_p.exists():
        bench_out = json.loads(lb_p.read_text())
        print("  [reusing existing gate3_llama_bench.json]", flush=True)
    else:
        bench_out = {
            "stock_ud_iq2xxs": bench_model("stock", STOCK),
            "bf16_noiq1s": bench_model("promoted", PROMOTED),
        }
        lb_p.write_text(json.dumps(bench_out, indent=2) + "\n")

    print("=== [2/5] canon5 warm MTP (dmax=2, -np 1) ===", flush=True)
    c5_out = {
        "stock_ud_iq2xxs": run_canon5("stock", STOCK),
        "bf16_noiq1s": run_canon5("promoted", PROMOTED),
    }
    def run_canon5_sampled(tag, mpath):
        res = {}
        for dmax in (0, 2):
            wait_idle()
            args = [
                "-m", mpath, "--device", "Vulkan1", "-ngl", "999",
                "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
                "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
                "--backend-sampling",
            ]
            if dmax > 0:
                args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp",
                         "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
            lp = OUT_DIR / f"g3_c5s_{tag}_d{dmax}.log"
            srv = start_server("vk", args, lp, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
            try:
                srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
                tgs, dn, da = [], 0, 0
                for _, msgs in PROMPTS:
                    r = srv.chat(msgs, max_tokens=512, temperature=0.7, seed=42, timeout_s=240, extra={"top_p": 0.95, "top_k": 40})
                    tim = r.get("timings", {}) or {}
                    tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
                    dn += int(tim.get("draft_n", 0) or 0)
                    da += int(tim.get("draft_n_accepted", 0) or 0)
                res[f"d{dmax}"] = {
                    "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
                    "per_prompt_tps": [round(x, 2) for x in tgs],
                    "acc_rate": round(da / dn, 4) if dn else None,
                    "peak_vram_mib": round(srv.peak_vram_mib, 1),
                    "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
                }
            finally:
                srv.stop()
            print(f"  [canon5_sampled {tag} d{dmax}] {res[f'd{dmax}']}", flush=True)
        return res
    c5_out["stock_ud_iq2xxs_sampled"] = run_canon5_sampled("stock", STOCK)
    c5_out["bf16_noiq1s_sampled"] = run_canon5_sampled("promoted", PROMOTED)
    (OUT_DIR / "gate3_canon5.json").write_text(json.dumps(c5_out, indent=2) + "\n")

    print("=== [3/5] Stock 2x64K (t80/mc32: itl, ces, hermes, q10; t100/mc64: itl; t100/mc128: itl) ===", flush=True)
    wait_idle()
    log_p = OUT_DIR / "g3_stock_t80_mc32.log"
    srv = start_server("vk", srv_2x64_args(STOCK, 80, 32), log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
    try:
        for suite, fname in [("itl", "gate3_stock_t80_mc32_itl.json"), ("ces", "gate3_stock_ces.json"), ("hermes", "gate3_stock_hermes.json"), ("q10", "gate3_stock_q10.json")]:
            p = OUT_DIR / fname
            if suite == "itl":
                subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", "opt12_stock_t80_mc32", "--out-json", str(p)], check=True)
            else:
                subprocess.run([sys.executable, WRAPPER, "--suite", suite, "--port", "18080", "--label", "opt12_stock_t80_mc32", "--out-json", str(p)], check=True)
            stamp_telem(p, srv)
    finally:
        srv.stop()
        log_p.unlink(missing_ok=True)

    for tms, mc, fname in [(100, 64, "gate3_stock_mc64_itl.json"), (100, 128, "gate3_stock_mc128_itl.json")]:
        wait_idle()
        log_p = OUT_DIR / f"g3_stock_mc{mc}.log"
        srv = start_server("vk", srv_2x64_args(STOCK, tms, mc), log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
        try:
            p = OUT_DIR / fname
            subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", f"opt12_stock_t{tms}_mc{mc}", "--out-json", str(p)], check=True)
            stamp_telem(p, srv)
        finally:
            srv.stop()
            log_p.unlink(missing_ok=True)

    print("=== [4/5] Promoted BF16NoIQ1S 2x64K (t80/mc32: itl, ces, hermes, q10, step1b_16k, spb40; t100/mc64: itl; t100/mc128: itl) ===", flush=True)
    wait_idle()
    log_p = OUT_DIR / "g3_promoted_t80_mc32.log"
    srv = start_server("vk", srv_2x64_args(PROMOTED, 80, 32), log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
    try:
        for suite, fname in [("itl", "gate3_promoted_t80_mc32_itl.json"), ("ces", "gate3_promoted_ces.json"), ("hermes", "gate3_promoted_hermes.json"), ("q10", "gate3_promoted_qwen4_q10.json")]:
            p = OUT_DIR / fname
            if suite == "itl":
                subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", "opt12_promoted_t80_mc32", "--out-json", str(p)], check=True)
            else:
                subprocess.run([sys.executable, WRAPPER, "--suite", suite, "--port", "18080", "--label", "opt12_promoted_t80_mc32", "--out-json", str(p)], check=True)
            stamp_telem(p, srv)

        p_s1b = OUT_DIR / "gate3_promoted_step1b_16k.json"
        subprocess.run([sys.executable, STEP1B, "--port", "18080", "--label", "opt12_promoted_t80_mc32", "--max-tokens", "16384", "--out-json", str(p_s1b)], check=True)
        stamp_telem(p_s1b, srv)

        p_spb = OUT_DIR / "gate3_promoted_spb40.json"
        subprocess.run([sys.executable, WRAPPER, "--suite", "spb", "--port", "18080", "--label", "opt12_promoted_t80_mc32", "--reasoning-budget", "8192", "--max-tokens", "16384", "--concurrency", "2", "--out-json", str(p_spb)], check=True)
        stamp_telem(p_spb, srv)
    finally:
        srv.stop()
        log_p.unlink(missing_ok=True)

    for tms, mc, fname in [(100, 64, "gate3_promoted_mc64_itl.json"), (100, 128, "gate3_promoted_mc128_itl.json")]:
        wait_idle()
        log_p = OUT_DIR / f"g3_promoted_mc{mc}.log"
        srv = start_server("vk", srv_2x64_args(PROMOTED, tms, mc), log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
        try:
            p = OUT_DIR / fname
            subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", f"opt12_promoted_t{tms}_mc{mc}", "--out-json", str(p)], check=True)
            stamp_telem(p, srv)
        finally:
            srv.stop()
            log_p.unlink(missing_ok=True)

    print("=== [5/5] Promoted BF16NoIQ1S Qualify10 @ 1024 + @ 4096 diag (-np 1, rb8192) ===", flush=True)
    wait_idle()
    os.environ["LLAMA_MTP_DRAFT_VOCAB_MAP"] = DVM3
    q_args = [
        "-m", PROMOTED, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]
    q_log = OUT_DIR / "g3_promoted_qualify10.log"
    q_res = q10_mod.run_suite("opt12_promoted_q10", "vk", q_args, q_log)
    q_log.unlink(missing_ok=True)
    (OUT_DIR / "gate3_promoted_qualify10.json").write_text(json.dumps(q_res, indent=2) + "\n")

    failed_names = [t.get("id", t.get("task", t.get("name"))) for t in q_res.get("tasks", []) if not t.get("passed")]
    print(f"  [qualify10 @ 1024] {q_res.get('passed')}/{q_res.get('total')} failed={failed_names}", flush=True)
    if failed_names:
        wait_idle()
        d_log = OUT_DIR / "g3_promoted_q10_4096.log"
        srv = start_server("vk", q_args, d_log, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=240)
        diag = {"model": "BF16NoIQ1S", "max_tokens": 4096, "tasks": {}}
        try:
            tmap = {t["id"]: t for t in q10_mod.TASKS}
            for fname in failed_names:
                task = tmap[fname]
                r = srv.chat([{"role": "user", "content": task["prompt"]}], max_tokens=4096, temperature=0.0, seed=42, timeout_s=240)
                content = r["choices"][0]["message"].get("content") or ""
                fr = r["choices"][0].get("finish_reason")
                tim = r.get("timings", {})
                ok, err = False, None
                try:
                    ok = bool(task["check"](content))
                except Exception as e:
                    err = f"{type(e).__name__}: {e}" 
                diag["tasks"][fname] = {
                    "passed": bool(ok),
                    "error": err,
                    "pred_n": tim.get("predicted_n"),
                    "finish_reason": fr,
                    "tg_tps": round(float(tim.get("predicted_per_second", 0.0) or 0.0), 2),
                }
                print(f"    [q10@4096 {fname}] passed={ok} pred_n={tim.get('predicted_n')} err={err}", flush=True)
        finally:
            srv.stop()
            d_log.unlink(missing_ok=True)
        (OUT_DIR / "gate3_promoted_qualify10_4096_diag.json").write_text(json.dumps(diag, indent=2) + "\n")


    # Verify code_edit_spec 12/12 SHA-256 bit-exact parity vs Phase 9
    import hashlib
    def _ces_hashes(path):
        d = json.loads(Path(path).read_text())
        out = {}
        for k, v in (d.get("tasks") or d.get("cases") or {}).items() if isinstance(d.get("tasks") or d.get("cases"), dict) else enumerate(d.get("tasks") or d.get("cases") or []):
            if isinstance(v, dict):
                key = v.get("name") or v.get("id") or str(k)
                out[key] = v.get("sha256") or v.get("output_sha256") or hashlib.sha256(str(v.get("text", v.get("content", ""))).encode()).hexdigest()
        return out
    for kind in ("stock", "promoted"):
        p9_ces = REPO_ROOT / f"runs/phase12/gate3/gate3_{kind}_ces.json"
        p12_ces = OUT_DIR / f"gate3_{kind}_ces.json"
        if p9_ces.exists() and p12_ces.exists():
            h9, h10 = _ces_hashes(p9_ces), _ces_hashes(p12_ces)
            matches = sum(1 for k, v in h9.items() if h10.get(k) == v)
            print(f"  [ces parity {kind} vs P9] {matches}/{len(h9)}", flush=True)
            (OUT_DIR / f"gate3_{kind}_ces_parity_vs_p12.json").write_text(
                json.dumps({"matches": matches, "total": len(h9), "exact": matches == len(h9) and len(h9) > 0}, indent=2) + "\n"
            )
    print("GATE 3 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
