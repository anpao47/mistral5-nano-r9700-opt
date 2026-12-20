#!/usr/bin/env python3
import json, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
PPL_BIN = str(REPO_ROOT / "build-vk/bin/llama-perplexity")
OUT_DIR = REPO_ROOT / "runs/phase5/track5d"

BASE_PPL = json.loads((OUT_DIR / "5d_ppl_compare.json").read_text())["stock_ud_iq2xxs"]
BASE_C5  = json.loads((OUT_DIR / "5d_canon5_compare.json").read_text())["stock_ud_iq2xxs"]

MODELS = [
    ("candC_mxfp4_edge5", "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4Edge5.gguf"),
    ("candD_mxfp4_edge6", "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4Edge6.gguf"),
]

def wait_idle():
    for _ in range(40):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")

ppl_res = {"stock_ud_iq2xxs": BASE_PPL}
for tag, mpath in MODELS:
    wait_idle()
    p = subprocess.run([PPL_BIN, "-m", mpath, "-ngl", "99", "-dev", "Vulkan1", "-fa", "on", "-c", "512", "--chunks", "25", "-f", "/tmp/phase5d_heldout_eval.txt"],
                       capture_output=True, text=True, check=True)
    txt = p.stdout + "\n" + p.stderr
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    assert m, f"PPL parse failed for {tag}: {txt[-600:]}"
    ppl, se = float(m.group(1)), float(m.group(2))
    dp = round(ppl - BASE_PPL["ppl"], 4)
    dpct = round(100.0 * dp / BASE_PPL["ppl"], 2)
    sz = round(Path(mpath).stat().st_size / 1024**3, 3)
    ppl_res[tag] = {"ppl": ppl, "se": se, "size_gib": sz, "delta_ppl": dp, "delta_pct": dpct}
    print(f"  [{tag}] PPL = {ppl:.4f} +/- {se:.4f}  (Δ={dp:+.4f}, {dpct:+.2f}%)  size={sz} GiB", flush=True)
(OUT_DIR / "5d_mxfp4_ppl_compare.json").write_text(json.dumps(ppl_res, indent=2) + "\n")

c5_res = {"stock_ud_iq2xxs": BASE_C5}
for tag, mpath in MODELS:
    wait_idle()
    args = [
        "-m", mpath, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "512", "-ub", "512",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
    ]
    srv = start_server("vk", args, OUT_DIR / f"5d_c5_{tag}.log", port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=240)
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
    mt = round(sum(tgs) / len(tgs), 2)
    ar = round(tot_da / tot_dn, 4) if tot_dn else None
    vr = round(srv.peak_vram_mib, 1)
    sd = round(srv.peak_swap_delta_mib, 1)
    dpct = round(100.0 * (mt - BASE_C5["mean_tg_tps"]) / BASE_C5["mean_tg_tps"], 2)
    c5_res[tag] = {
        "mean_tg_tps": mt, "acc_rate": ar, "delta_pct": dpct,
        "peak_vram_mib": vr, "peak_rss_gib": round(srv.peak_rss_gib, 2), "peak_swap_delta_mib": sd,
    }
    print(f"  [{tag}] canon5={mt:.2f} t/s ({dpct:+.2f}%)  acc={ar}  vram={vr} MiB  swap_d={sd}", flush=True)
(OUT_DIR / "5d_mxfp4_canon5_compare.json").write_text(json.dumps(c5_res, indent=2) + "\n")
