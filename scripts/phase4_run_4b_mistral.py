#!/usr/bin/env python3
"""Track 4B runner: qualifies mistral5-nano 2x64K across Qwen4 opt19-rc1 reference suites."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server

MODEL = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
MTP = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
QWEN4_ITL = "/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_concurrent_itl.py"
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
OUT_DIR = REPO_ROOT / "runs/phase4/track4b"


def base_args(lookup_min: int | None = 12, lookup_max: int | None = 14,
              batch_n: int = 2, batch: int = 512, ubatch: int = 512,
              slot_sim: float | None = None) -> list[str]:
    args = [
        "-m", MODEL, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", str(batch), "-ub", str(ubatch),
        "--no-context-shift", "--cache-reuse", "0",
        "-md", MTP, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--spec-draft-longctx-pos", "24576", "--spec-draft-longctx-n", "2",
        "--spec-draft-batch-slots", "1", "--spec-draft-batch-n", str(batch_n),
        "--prefill-itl-target-ms", "100", "--prefill-itl-min-chunk", "256",
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]
    if lookup_min is not None and lookup_max is not None:
        args += ["--spec-mtp-lookup-min", str(lookup_min), "--spec-mtp-lookup-max", str(lookup_max)]
    if slot_sim is not None:
        args += ["--slot-prompt-similarity", str(slot_sim)]
    return args


def record_telem(json_path: Path, srv) -> None:
    d = json.loads(json_path.read_text())
    d["server_telemetry"] = {
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_rss_gib": round(srv.peak_rss_gib, 2),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
    }
    json_path.write_text(json.dumps(d, indent=2) + "\n")
    print(f"  [telem] {json_path.name}: vram={srv.peak_vram_mib:.1f} MiB  rss={srv.peak_rss_gib:.2f} GiB  swap_d={srv.peak_swap_delta_mib:.1f} MiB", flush=True)


def run_cmd(cmd: list[str]) -> None:
    print("  RUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode in ("all", "main", "rest"):
        print("\n=== [4B.1-4] Launching mistral5-nano 2x64K (default b512/ub512, bn=2, lookup=12..14, sim=0.50) ===", flush=True)
        log = OUT_DIR / "srv_mistral5_2x64k_main.log"
        srv = start_server("vk", base_args(12, 14, 2, 512, 512, slot_sim=0.50), log, port=18080, extra_env=env, wait_timeout=300)
        try:
            if mode != "rest":
                p_itl = OUT_DIR / "mistral5_concurrent_itl.json"
                run_cmd([sys.executable, QWEN4_ITL, "--existing-port", "18080", "--label", "mistral5_nano_2x64k", "--out-json", str(p_itl)])
                record_telem(p_itl, srv)

            p_q10 = OUT_DIR / "mistral5_qwen4_qualify10.json"
            run_cmd([sys.executable, WRAPPER, "--suite", "q10", "--port", "18080", "--label", "mistral5_2x64k", "--out-json", str(p_q10)])
            record_telem(p_q10, srv)

            p_hc = OUT_DIR / "mistral5_hermes_cache.json"
            run_cmd([sys.executable, WRAPPER, "--suite", "hermes", "--port", "18080", "--label", "mistral5_2x64k", "--out-json", str(p_hc)])
            record_telem(p_hc, srv)

            p_ces14 = OUT_DIR / "mistral5_code_edit_spec_max14.json"
            run_cmd([sys.executable, WRAPPER, "--suite", "ces", "--port", "18080", "--label", "mistral5_max14", "--out-json", str(p_ces14)])
            record_telem(p_ces14, srv)

            p_spb = OUT_DIR / "mistral5_structured_planning_bugfix_40.json"
            run_cmd([sys.executable, WRAPPER, "--suite", "spb", "--port", "18080", "--label", "mistral5_2x64k",
                     "--reasoning-budget", "8192", "--max-tokens", "16384", "--concurrency", "2", "--out-json", str(p_spb)])
            record_telem(p_spb, srv)
        finally:
            srv.stop()

    if mode in ("all", "ces"):
        for tag, lmin, lmax in [("off", None, None), ("max22", 12, 22)]:
            print(f"\n=== [4B.ces] code_edit_spec ({tag}) ===", flush=True)
            log = OUT_DIR / f"srv_mistral5_ces_{tag}.log"
            srv = start_server("vk", base_args(lmin, lmax, 2, 512, 512, slot_sim=0.50), log, port=18080, extra_env=env, wait_timeout=300)
            try:
                p_out = OUT_DIR / f"mistral5_code_edit_spec_{tag}.json"
                run_cmd([sys.executable, WRAPPER, "--suite", "ces", "--port", "18080", "--label", f"mistral5_{tag}", "--out-json", str(p_out)])
                record_telem(p_out, srv)
            finally:
                srv.stop()

        # Check SHA-256 bit-exactness across OFF, max14, max22
        off_d = json.loads((OUT_DIR / "mistral5_code_edit_spec_off.json").read_text())
        m14_d = json.loads((OUT_DIR / "mistral5_code_edit_spec_max14.json").read_text())
        m22_d = json.loads((OUT_DIR / "mistral5_code_edit_spec_max22.json").read_text())
        exact_14 = {k: (off_d["cases"][k]["sha256"] == m14_d["cases"][k]["sha256"]) for k in off_d["cases"]}
        exact_22 = {k: (off_d["cases"][k]["sha256"] == m22_d["cases"][k]["sha256"]) for k in off_d["cases"]}
        comp = {"off_vs_max14_exact": exact_14, "off_vs_max22_exact": exact_22,
                "off_mean": off_d["edit_mean_tok_s"], "max14_mean": m14_d["edit_mean_tok_s"], "max22_mean": m22_d["edit_mean_tok_s"]}
        (OUT_DIR / "mistral5_code_edit_spec_parity.json").write_text(json.dumps(comp, indent=2) + "\n")
        print("  CES PARITY:", json.dumps(comp), flush=True)

    if mode in ("all", "itl_ablation"):
        abl = {}
        for tag, bn, b, ub in [("b512_bn1", 1, 512, 512), ("b1024_bn2", 2, 1024, 1024)]:
            print(f"\n=== [4B.abl] ITL ablation {tag} ===", flush=True)
            log = OUT_DIR / f"srv_mistral5_itl_{tag}.log"
            srv = start_server("vk", base_args(12, 14, bn, b, ub, slot_sim=0.50), log, port=18080, extra_env=env, wait_timeout=300)
            try:
                p_out = OUT_DIR / f"mistral5_concurrent_itl_{tag}.json"
                run_cmd([sys.executable, QWEN4_ITL, "--existing-port", "18080", "--label", f"mistral5_{tag}", "--out-json", str(p_out)])
                record_telem(p_out, srv)
                abl[tag] = json.loads(p_out.read_text())
            finally:
                srv.stop()
        (OUT_DIR / "mistral5_concurrent_itl_ablation.json").write_text(json.dumps(abl, indent=2) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
