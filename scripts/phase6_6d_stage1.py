#!/usr/bin/env python3
"""Track 6D Stage 1 screen: held-out 25x512 PPL, canon5 warm MTP, Q2_K vs MXFP4 perf logger, and 2x64K VRAM."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
PPL_BIN = str(REPO_ROOT / "build-vk/bin/llama-perplexity")
BENCH_BIN = str(REPO_ROOT / "build-vk/bin/llama-bench")
OUT_DIR = REPO_ROOT / "runs/phase6/track6d"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EVAL_TXT = Path("/tmp/phase6_6d_heldout_eval.txt")

MODELS = [
    ("mxfp4_edge6_anchor", "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4Edge6.gguf"),
    ("candE_bf16_noiq1s",  "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"),
    ("candF_bf16_mxedge2", "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S-MXFP4Edge2.gguf"),
    ("candG_bf16_downplus","/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16DownPlus.gguf"),
]


def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v} bytes")


def ensure_eval_txt():
    if EVAL_TXT.exists() and EVAL_TXT.stat().st_size >= 140000:
        return
    # Build a clean ~180 KB disjoint eval corpus mixing technical docs and code from llama.cpp/docs + tools/READMEs
    # (not used in Phase 6 tuning or scripts/phase5_5d_graft).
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


def run_screen(models_list, out_json: Path):
    ensure_eval_txt()
    results = json.loads(out_json.read_text()) if out_json.exists() else {}

    for tag, mpath in models_list:
        if not Path(mpath).exists():
            print(f"SKIP missing {tag}: {mpath}", flush=True)
            continue
        entry = results.get(tag, {"model_path": mpath, "size_gib": round(Path(mpath).stat().st_size / 1024**3, 3)})

        if "ppl" not in entry:
            print(f"=== [{tag}] Held-out PPL (25x512) ===", flush=True)
            wait_idle()
            cmd = [PPL_BIN, "-m", mpath, "-ngl", "99", "-dev", "Vulkan1", "-fa", "on", "-c", "512", "--chunks", "25", "-f", str(EVAL_TXT)]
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
            args = [
                "-m", mpath, "--device", "Vulkan1", "-ngl", "999",
                "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
                "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
                "-md", MTP_MXFP4, "-ngld", "999",
                "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
                "--backend-sampling",
            ]
            srv = start_server("vk", args, OUT_DIR / f"s1_c5_{tag}.log", port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=240)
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
            entry["canon5"] = {
                "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
                "per_prompt_tps": [round(x, 2) for x in tgs],
                "acc_rate": round(tot_da / tot_dn, 4) if tot_dn else None,
                "peak_vram_mib": round(srv.peak_vram_mib, 1),
                "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
            }
            print(f"  canon5={entry['canon5']['mean_tg_tps']} t/s acc={entry['canon5']['acc_rate']} vram={entry['canon5']['peak_vram_mib']}", flush=True)

        if "vram_2x64k" not in entry:
            print(f"=== [{tag}] 2x64K -b 1024 VRAM check ===", flush=True)
            wait_idle()
            args = [
                "-m", mpath, "--device", "Vulkan1", "-ngl", "999",
                "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0",
                "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
                "-md", MTP_MXFP4, "-ngld", "999",
                "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
                "--prefill-itl-min-chunk", "64", "--prefill-itl-target-ms", "120",
                "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "28",
                "--backend-sampling",
            ]
            srv = start_server("vk", args, OUT_DIR / f"s1_2x64k_{tag}.log", port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=240)
            try:
                srv.chat([{"role": "user", "content": "Say ok."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
                time.sleep(1.0)
            finally:
                srv.stop()
            entry["vram_2x64k"] = {
                "peak_vram_mib": round(srv.peak_vram_mib, 1),
                "peak_rss_gib": round(srv.peak_rss_gib, 2),
                "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
                "under_32300": srv.peak_vram_mib < 32300.0,
            }
            print(f"  2x64K VRAM={entry['vram_2x64k']['peak_vram_mib']} MiB swap_d={entry['vram_2x64k']['peak_swap_delta_mib']} under_32300={entry['vram_2x64k']['under_32300']}", flush=True)

        if "moe_down_prof_n2" not in entry:
            print(f"=== [{tag}] GGML_VK_PERF_LOGGER MOE_DOWN_SUM n=2 ===", flush=True)
            wait_idle()
            cmd = [BENCH_BIN, "-m", mpath, "-ngl", "99", "-fa", "1", "-b", "1024", "-ub", "1024", "--device", "Vulkan1", "-p", "2", "-n", "0", "-r", "1"]
            p = subprocess.run(cmd, env={**__import__("os").environ, "GGML_VK_PERF_LOGGER": "1"}, capture_output=True, text=True)
            last = (p.stdout + "\n" + p.stderr).split("Vulkan Timings:")[-1]
            moe_lines = [ln.strip() for ln in last.splitlines() if "MOE_DOWN_SUM" in ln or "Total time:" in ln]
            entry["moe_down_prof_n2"] = moe_lines
            for ln in moe_lines:
                print("  " + ln, flush=True)

        results[tag] = entry
        out_json.write_text(json.dumps(results, indent=2) + "\n")

    if "mxfp4_edge6_anchor" in results:
        ap = results["mxfp4_edge6_anchor"]["ppl"]
        at = results["mxfp4_edge6_anchor"]["canon5"]["mean_tg_tps"]
        for tag, e in results.items():
            e["delta_ppl_vs_anchor"] = round(e["ppl"] - ap, 4)
            e["delta_canon5_pct_vs_anchor"] = round(100.0 * (e["canon5"]["mean_tg_tps"] - at) / at, 2)
        out_json.write_text(json.dumps(results, indent=2) + "\n")

    print("\n=== STAGE 1 SUMMARY ===", flush=True)
    for tag, e in results.items():
        print(f"  {tag:22s} | sz={e['size_gib']:5.3f}G | PPL={e['ppl']:.4f} ({e.get('delta_ppl_vs_anchor',0):+.4f}) | c5={e['canon5']['mean_tg_tps']:6.2f} ({e.get('delta_canon5_pct_vs_anchor',0):+.2f}%) | 2x64K={e['vram_2x64k']['peak_vram_mib']:7.1f} MiB (sw={e['vram_2x64k']['peak_swap_delta_mib']})", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "candH":
        run_screen([("candH_bf16_mx2_iq3s", "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16DownPlus-MXFP4Edge2.gguf")], OUT_DIR / "stage1_screen.json")
    else:
        run_screen(MODELS, OUT_DIR / "stage1_screen.json")
