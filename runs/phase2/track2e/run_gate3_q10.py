#!/usr/bin/env python3
"""Run final Qualify10 on Vulkan1 opt1 (90c8609f0, dmax=2 + DVM3 + --backend-sampling)."""
import json
import os
import sys
from pathlib import Path

ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "scripts"))
import phase0_qualify10 as q10

os.environ["LLAMA_MTP_DRAFT_VOCAB_MAP"] = str(ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
MODEL = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
MTP = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"

args = [
    "-m", MODEL, "--device", "Vulkan1", "-ngl", "999",
    "-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0",
    "--load-mode", "none", "--jinja", "-fa", "on", "-b", "512", "-ub", "512",
    "-md", MTP, "-ngld", "999",
    "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
    "--backend-sampling",
]
log_path = ROOT / "runs/phase2/track2e/gate3_qualify10_final.log"
res = q10.run_suite("iq2xxs_vk_opt1_final_d2", "vk", args, log_path)
out_path = ROOT / "runs/phase2/track2e/gate3_qualify10_final.json"
out_path.write_text(json.dumps(res, indent=2))
print("Wrote", out_path, flush=True)
