#!/usr/bin/env python3
"""Track 7A-2: Stage 1 screen (PPL, canon5, 2x64K VRAM) and Stage 2 qualification."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/harness")
sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4
import phase0_qualify10 as q10_mod

DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
PPL_BIN = str(REPO_ROOT / "build-vk/bin/llama-perplexity")
STEP1B = str(REPO_ROOT / "scripts/phase4_step1b_existing.py")
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
ITL_PY = "/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_concurrent_itl.py"
OUT_DIR = REPO_ROOT / "runs/phase7/track7a"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EVAL_TXT = Path("/tmp/phase6_6d_heldout_eval.txt")

CUSTOM_DIR = Path("/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus")
MODELS = {
    "anchor_bf16noiq1s": CUSTOM_DIR / "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf",
    "candI": CUSTOM_DIR / "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S-EdgeIQ3S1.gguf",
    "candJ": CUSTOM_DIR / "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S-EdgeIQ3S2.gguf",
    "candK": CUSTOM_DIR / "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S-MX8.gguf",
}


def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def ensure_eval_txt():
    if EVAL_TXT.exists() and EVAL_TXT.stat().st_size >= 140000:
        return
    parts = []
    total = 0
    for root in [REPO_ROOT / "llama.cpp/docs", REPO_ROOT / "llama.cpp/tools"]:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.md")):
            if p.stat().st_size < 1000 or p.stat().st_size > 40000:
                continue
            txt = p.read_text(errors="ignore").strip()
            if len(txt) < 500:
                continue
            parts.append(f"\n\n### {p.name}\n\n{txt}")
            total += len(parts[-1])
            if total >= 180000:
                break
        if total >= 180000:
            break
    if total < 120000:
        for p in sorted((REPO_ROOT / "llama.cpp").rglob("*.cpp")):
            txt = p.read_text(errors="ignore")
            if 2000 <= len(txt) <= 30000:
                parts.append(f"\n\n// {p.name}\n{txt}")
                total += len(parts[-1])
                if total >= 180000:
                    break
    EVAL_TXT.write_text("".join(parts)[:180000])
    print(f"Generated held-out eval corpus: {EVAL_TXT} ({EVAL_TXT.stat().st_size} bytes)", flush=True)


def srv_2x64_args(mpath: str) -> list[str]:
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


def stamp_telem(jpath: Path, srv):
    d = json.loads(jpath.read_text())
    d["server_telemetry"] = {
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_rss_gib": round(srv.peak_rss_gib, 2),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
    }
    jpath.write_text(json.dumps(d, indent=2) + "\n")


def cmd_stage1(tags: list[str]):
    ensure_eval_txt()
    out_json = OUT_DIR / "7a2_stage1_screen.json"
    results = json.loads(out_json.read_text()) if out_json.exists() else {}

    for tag in tags:
        mpath = MODELS[tag]
        if not mpath.exists():
            print(f"SKIP missing {tag}: {mpath}", flush=True)
            continue
        entry = results.get(tag, {"model_path": str(mpath), "size_gib": round(mpath.stat().st_size / 1024**3, 3)})

        if "ppl" not in entry:
            print(f"=== [{tag}] Held-out PPL (25x512) ===", flush=True)
            wait_idle()
            cmd = [PPL_BIN, "-m", str(mpath), "-ngl", "99", "-dev", "Vulkan1", "-fa", "on", "-c", "512", "--chunks", "25", "-f", str(EVAL_TXT)]
            p = subprocess.run(cmd, capture_output=True, text=True, check=True)
            txt = p.stdout + "\n" + p.stderr
            m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
            assert m, f"PPL parse failed for {tag}: {txt[-600:]}"
            entry["ppl"] = float(m.group(1))
            entry["ppl_se"] = float(m.group(2))
            print(f"  PPL = {entry['ppl']:.4f} +/- {entry['ppl_se']:.4f}", flush=True)

        if "canon5" not in entry:
            print(f"=== [{tag}] Warm canon5 MTP (dmax=2, -np 1) ===", flush=True)
            wait_idle()
            log_p = OUT_DIR / f"7a2_s1_c5_{tag}.log"
            args = [
                "-m", str(mpath), "--device", "Vulkan1", "-ngl", "999",
                "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
                "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
                "-md", MTP_MXFP4, "-ngld", "999",
                "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
                "--backend-sampling",
            ]
            srv = start_server("vk", args, log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=240)
            tgs = []; tot_dn = tot_da = 0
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
            entry["canon5"] = {
                "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
                "per_prompt_tps": [round(x, 2) for x in tgs],
                "acc_rate": round(tot_da / tot_dn, 4) if tot_dn else None,
                "peak_vram_mib": round(srv.peak_vram_mib, 1),
                "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
            }
            c5=entry['canon5']; print(f"  canon5={c5['mean_tg_tps']} t/s acc={c5['acc_rate']} vram={c5['peak_vram_mib']}", flush=True)

        if "vram_2x64k" not in entry:
            print(f"=== [{tag}] 2x64K -b 1024 mc=64 VRAM check ===", flush=True)
            wait_idle()
            log_p = OUT_DIR / f"7a2_s1_2x64k_{tag}.log"
            srv = start_server("vk", srv_2x64_args(str(mpath)), log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
            try:
                srv.chat([{"role": "user", "content": "Say ok."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
                time.sleep(1.0)
            finally:
                srv.stop()
            log_p.unlink(missing_ok=True)
            entry["vram_2x64k"] = {
                "peak_vram_mib": round(srv.peak_vram_mib, 1),
                "peak_rss_gib": round(srv.peak_rss_gib, 2),
                "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
                "under_32000": srv.peak_vram_mib < 32000.0,
                "under_32300": srv.peak_vram_mib < 32300.0,
            }
            vr=entry['vram_2x64k']; print(f"  2x64K VRAM={vr['peak_vram_mib']} MiB swap_d={vr['peak_swap_delta_mib']} under_32000={vr['under_32000']}", flush=True)

        results[tag] = entry
        out_json.write_text(json.dumps(results, indent=2) + "\n")

    if "anchor_bf16noiq1s" in results:
        ap = results["anchor_bf16noiq1s"]["ppl"]
        at = results["anchor_bf16noiq1s"]["canon5"]["mean_tg_tps"]
        for tag, e in results.items():
            e["delta_ppl_vs_anchor"] = round(e["ppl"] - ap, 4)
            e["delta_canon5_pct_vs_anchor"] = round(100.0 * (e["canon5"]["mean_tg_tps"] - at) / at, 2)
        out_json.write_text(json.dumps(results, indent=2) + "\n")

    print("\n=== TRACK 7A-2 STAGE 1 SUMMARY ===", flush=True)
    for tag, e in results.items():
        c5 = e["canon5"]
        vr = e["vram_2x64k"]
        print(f"  {tag:18s} | sz={e['size_gib']:5.3f}G | PPL={e['ppl']:.4f} ({e.get('delta_ppl_vs_anchor',0):+.4f}) | c5={c5['mean_tg_tps']:6.2f} acc={c5['acc_rate']} | 2x64K={vr['peak_vram_mib']:7.1f} MiB (sw={vr['peak_swap_delta_mib']})", flush=True)


def cmd_s1b_spb(tag: str, run_spb_always: bool = False):
    mpath = str(MODELS[tag])
    print(f"=== [s1b+spb] {tag} ===", flush=True)
    wait_idle()
    log_p = OUT_DIR / f"7a2_s2_{tag}.log"
    srv = start_server("vk", srv_2x64_args(mpath), log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
    try:
        p_s1b = OUT_DIR / f"7a2_s2_{tag}_step1b_16k.json"
        subprocess.run([
            sys.executable, STEP1B, "--port", "18080", "--label", f"opt6_{tag}",
            "--max-tokens", "16384", "--out-json", str(p_s1b),
        ], check=True)
        stamp_telem(p_s1b, srv)
        d_s1b = json.loads(p_s1b.read_text())
        s1b_pass = d_s1b.get("summary", {}).get("passed", d_s1b.get("passed", 0))
        s1b_tot = d_s1b.get("summary", {}).get("total", d_s1b.get("total", 20))
        print(f"  [{tag}] Step 1B 16K: {s1b_pass}/{s1b_tot}", flush=True)

        if s1b_pass == s1b_tot or run_spb_always:
            p_spb = OUT_DIR / f"7a2_s2_{tag}_spb40.json"
            subprocess.run([
                sys.executable, WRAPPER, "--suite", "spb", "--port", "18080", "--label", f"opt6_{tag}",
                "--reasoning-budget", "8192", "--max-tokens", "16384", "--concurrency", "2", "--out-json", str(p_spb),
            ], check=True)
            stamp_telem(p_spb, srv)
    finally:
        srv.stop()
    log_p.unlink(missing_ok=True)


def cmd_full(tag: str):
    mpath = str(MODELS[tag])
    print(f"=== [full] {tag}: ITL + qwen4_q10 + spb40_confirm ===", flush=True)
    wait_idle()
    log_p = OUT_DIR / f"7a2_full_{tag}.log"
    srv = start_server("vk", srv_2x64_args(mpath), log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=300)
    try:
        p_itl = OUT_DIR / f"7a2_s2_{tag}_itl.json"
        subprocess.run([sys.executable, ITL_PY, "--existing-port", "18080", "--label", f"opt6_{tag}_2x64k", "--out-json", str(p_itl)], check=True)
        stamp_telem(p_itl, srv)

        p_q10 = OUT_DIR / f"7a2_s2_{tag}_qwen4_q10.json"
        subprocess.run([sys.executable, WRAPPER, "--suite", "q10", "--port", "18080", "--label", f"opt6_{tag}_2x64k", "--out-json", str(p_q10)], check=True)
        stamp_telem(p_q10, srv)

        p_spb2 = OUT_DIR / f"7a2_s2_{tag}_spb40_confirm.json"
        subprocess.run([
            sys.executable, WRAPPER, "--suite", "spb", "--port", "18080", "--label", f"opt6_{tag}_confirm",
            "--reasoning-budget", "8192", "--max-tokens", "16384", "--concurrency", "2", "--out-json", str(p_spb2),
        ], check=True)
        stamp_telem(p_spb2, srv)
    finally:
        srv.stop()
    log_p.unlink(missing_ok=True)

    print(f"=== [full] {tag}: Qualify10 (-np 1, rb8192) ===", flush=True)
    wait_idle()
    os.environ["LLAMA_MTP_DRAFT_VOCAB_MAP"] = DVM3
    q_args = [
        "-m", mpath, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]
    log_q = OUT_DIR / f"7a2_s2_{tag}_qualify10.log"
    q_res = q10_mod.run_suite(f"opt6_{tag}_q10", "vk", q_args, log_q)
    log_q.unlink(missing_ok=True)
    (OUT_DIR / f"7a2_s2_{tag}_qualify10.json").write_text(json.dumps(q_res, indent=2) + "\n")
    print(f"FULL QUALIFY DONE: {tag}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "stage1":
        cmd_stage1(sys.argv[2:])
    elif mode == "s1b_spb":
        cmd_s1b_spb(sys.argv[2], run_spb_always=("--always-spb" in sys.argv[3:]))
    elif mode == "full":
        cmd_full(sys.argv[2])
    else:
        raise SystemExit(f"Unknown mode {mode}")
