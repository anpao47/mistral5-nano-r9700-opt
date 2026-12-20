#!/usr/bin/env python3
import json, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
PPL_BIN = str(REPO_ROOT / "build-vk/bin/llama-perplexity")
OUT_DIR = REPO_ROOT / "runs/phase5/track5d"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("stock_ud_iq2xxs", "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"),
    ("candA_no_iq1s",   "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-NoIQ1S.gguf"),
    ("candB_down_plus", "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XS-DownPlus.gguf"),
]

def wait_idle():
    for _ in range(40):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")

print("=== [1/2] Held-out PPL (25 chunks) ===", flush=True)
ppl_res = {}
for tag, mpath in MODELS:
    wait_idle()
    cmd = [PPL_BIN, "-m", mpath, "-ngl", "99", "-dev", "Vulkan1", "-fa", "on", "-c", "512", "--chunks", "25", "-f", "/tmp/phase5d_heldout_eval.txt"]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    txt = p.stdout + "\n" + p.stderr
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    assert m, f"PPL parse failed for {tag}: {txt[-600:]}"
    ppl, se = float(m.group(1)), float(m.group(2))
    sz = round(Path(mpath).stat().st_size / 1024**3, 3)
    ppl_res[tag] = {"ppl": ppl, "se": se, "size_gib": sz}
    print(f"  [{tag}] PPL = {ppl:.4f} +/- {se:.4f}  size={sz} GiB", flush=True)
base_ppl = ppl_res["stock_ud_iq2xxs"]["ppl"]
for tag in ppl_res:
    ppl_res[tag]["delta_ppl"] = round(ppl_res[tag]["ppl"] - base_ppl, 4)
    ppl_res[tag]["delta_pct"] = round(100.0 * (ppl_res[tag]["ppl"] - base_ppl) / base_ppl, 2)
(OUT_DIR / "5d_ppl_compare.json").write_text(json.dumps(ppl_res, indent=2) + "\n")

print("\n=== [2/2] Warm canon5 MTP (dmax=2, -np 1) ===", flush=True)
c5_res = {}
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
    c5_res[tag] = {
        "mean_tg_tps": mt, "acc_rate": ar,
        "peak_vram_mib": vr, "peak_rss_gib": round(srv.peak_rss_gib, 2), "peak_swap_delta_mib": sd,
    }
    print(f"  [{tag}] canon5={mt:.2f} t/s  acc={ar}  vram={vr} MiB  swap_d={sd}", flush=True)
base_tg = c5_res["stock_ud_iq2xxs"]["mean_tg_tps"]
for tag in c5_res:
    c5_res[tag]["delta_pct"] = round(100.0 * (c5_res[tag]["mean_tg_tps"] - base_tg) / base_tg, 2)
(OUT_DIR / "5d_canon5_compare.json").write_text(json.dumps(c5_res, indent=2) + "\n")
print("\nDONE PPL:", json.dumps(ppl_res), "\nDONE C5:", json.dumps(c5_res), flush=True)
