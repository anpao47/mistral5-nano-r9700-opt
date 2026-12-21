#!/usr/bin/env python3
"""Track 7E Gate 1: VRAM & swap ceiling (< 32,300 MiB, 0.0 MiB swap) for stock and BF16NoIQ1S."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
MTP = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OUT = REPO_ROOT / "runs/phase7/track7e/gate1_vram.json"
OUT.parent.mkdir(parents=True, exist_ok=True)


def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


CASES = [
    ("stock_1x64k",      STOCK,    65536,  1, 1024),
    ("stock_2x64k",      STOCK,    131072, 2, 1024),
    ("stock_1x256k",     STOCK,    262144, 1, 1024),
    ("promoted_1x64k",   PROMOTED, 65536,  1, 1024),
    ("promoted_2x64k",   PROMOTED, 131072, 2, 1024),
    ("promoted_1x256k",  PROMOTED, 262144, 1, 1024),
]

out = {}
for tag, mpath, ctx_sz, np_slots, bsz in CASES:
    wait_idle()
    args = [
        "-m", mpath, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", str(ctx_sz), "-np", str(np_slots), "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", str(bsz), "-ub", str(bsz),
        "--no-context-shift", "--cache-reuse", "0",
        "-md", MTP, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--spec-draft-longctx-pos", "24576", "--spec-draft-longctx-n", "2",
        "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "28",
        "--prefill-itl-target-ms", "100", "--prefill-itl-min-chunk", "64",
        "--backend-sampling",
    ]
    if np_slots > 1:
        args += ["--no-kv-unified", "--spec-draft-batch-slots", "1", "--spec-draft-batch-n", "2", "--slot-prompt-similarity", "0.50"]
    rec = {"ctx": ctx_sz, "np": np_slots, "batch": bsz, "model": mpath}
    log_p = OUT.parent / f"g1_{tag}.log"
    try:
        srv = start_server("vk", args, log_p, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=240)
        try:
            r = srv.chat([{"role": "user", "content": "Say OK."}], max_tokens=32, temperature=0.0, seed=42, timeout_s=120)
            rec["ok"] = True
            rec["pred_n"] = r.get("timings", {}).get("predicted_n")
        finally:
            srv.stop()
        rec["peak_vram_mib"] = round(srv.peak_vram_mib, 1)
        rec["peak_rss_gib"] = round(srv.peak_rss_gib, 2)
        rec["peak_swap_delta_mib"] = round(srv.peak_swap_delta_mib, 1)
        rec["fits_32300"] = srv.peak_vram_mib < 32300.0 and srv.peak_swap_delta_mib == 0.0
    except Exception as e:
        rec["ok"] = False
        rec["fits_32300"] = False
        rec["error"] = str(e)[:300]
    finally:
        log_p.unlink(missing_ok=True)
    time.sleep(1.5)
    rec["idle_vram_after_mib"] = round(int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) / 1048576.0, 1)
    out[tag] = rec
    print(f"  [{tag}] ok={rec.get('ok')} fits={rec.get('fits_32300')} vram={rec.get('peak_vram_mib')} MiB rss={rec.get('peak_rss_gib')} GiB swap_d={rec.get('peak_swap_delta_mib')} err={rec.get('error')}", flush=True)

OUT.write_text(json.dumps(out, indent=2) + "\n")
print("WROTE", OUT, flush=True)
