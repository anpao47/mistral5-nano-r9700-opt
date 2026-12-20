#!/usr/bin/env python3
"""Track 5A verification: align128/min-chunk 128, lookup-max 22, enable_thinking=false fix."""
from __future__ import annotations

import argparse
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
OUT_DIR = REPO_ROOT / "runs/phase5/track5a"


def base_args(
    lookup_min: int | None = 12,
    lookup_max: int | None = 22,
    batch_n: int = 2,
    batch: int = 1024,
    ubatch: int = 1024,
    min_chunk: int = 128,
    slot_sim: float = 0.50,
) -> list[str]:
    args = [
        "-m", MODEL, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "131072", "-np", "2", "-ctk", "q8_0", "-ctv", "q8_0", "--no-kv-unified",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", str(batch), "-ub", str(ubatch),
        "--no-context-shift", "--cache-reuse", "0",
        "-md", MTP, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--spec-draft-longctx-pos", "24576", "--spec-draft-longctx-n", "2",
        "--spec-draft-batch-slots", "1", "--spec-draft-batch-n", str(batch_n),
        "--prefill-itl-target-ms", "100", "--prefill-itl-min-chunk", str(min_chunk),
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
        "--slot-prompt-similarity", str(slot_sim),
    ]
    if lookup_min is not None and lookup_max is not None:
        args += ["--spec-mtp-lookup-min", str(lookup_min), "--spec-mtp-lookup-max", str(lookup_max)]
    return args


def record_telem(json_path: Path, srv) -> None:
    d = json.loads(json_path.read_text())
    d["server_telemetry"] = {
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_rss_gib": round(srv.peak_rss_gib, 2),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
    }
    json_path.write_text(json.dumps(d, indent=2) + "\n")
    print(
        f"  [telem] {json_path.name}: vram={srv.peak_vram_mib:.1f} MiB  "
        f"rss={srv.peak_rss_gib:.2f} GiB  swap_d={srv.peak_swap_delta_mib:.1f} MiB",
        flush=True,
    )


def run_cmd(cmd: list[str]) -> None:
    print("  RUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "itl_only", "ces_only"], default="all")
    ap.add_argument("--min-chunk", type=int, default=128)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}

    if args.mode in ("all", "itl_only"):
        tag = f"min{args.min_chunk}_lmax22"
        print(f"\n=== [5A] ITL + CES(max22) + Hermes on 2x64K b1024 ({tag}) ===", flush=True)
        log = OUT_DIR / f"srv_{tag}.log"
        srv = start_server(
            "vk",
            base_args(12, 22, 2, 1024, 1024, min_chunk=args.min_chunk),
            log,
            port=18080,
            extra_env=env,
            wait_timeout=300,
        )
        try:
            p_itl = OUT_DIR / f"itl_{tag}.json"
            run_cmd([
                sys.executable, QWEN4_ITL,
                "--existing-port", "18080",
                "--label", f"mistral5_5a_{tag}",
                "--out-json", str(p_itl),
            ])
            record_telem(p_itl, srv)

            if args.mode == "all":
                p_ces22 = OUT_DIR / "ces_max22.json"
                run_cmd([
                    sys.executable, WRAPPER,
                    "--suite", "ces", "--port", "18080",
                    "--label", "mistral5_5a_max22",
                    "--out-json", str(p_ces22),
                ])
                record_telem(p_ces22, srv)

                p_hc = OUT_DIR / "hermes_5a.json"
                run_cmd([
                    sys.executable, WRAPPER,
                    "--suite", "hermes", "--port", "18080",
                    "--label", "mistral5_5a",
                    "--out-json", str(p_hc),
                ])
                record_telem(p_hc, srv)
        finally:
            srv.stop()

    if args.mode in ("all", "ces_only"):
        for tag, lmin, lmax in [("off", None, None), ("max14", 12, 14)]:
            print(f"\n=== [5A] CES ({tag}) ===", flush=True)
            log = OUT_DIR / f"srv_ces_{tag}.log"
            srv = start_server(
                "vk",
                base_args(lmin, lmax, 2, 1024, 1024, min_chunk=args.min_chunk),
                log,
                port=18080,
                extra_env=env,
                wait_timeout=300,
            )
            try:
                p_out = OUT_DIR / f"ces_{tag}.json"
                run_cmd([
                    sys.executable, WRAPPER,
                    "--suite", "ces", "--port", "18080",
                    "--label", f"mistral5_5a_{tag}",
                    "--out-json", str(p_out),
                ])
                record_telem(p_out, srv)
            finally:
                srv.stop()

        off_d = json.loads((OUT_DIR / "ces_off.json").read_text())
        m14_d = json.loads((OUT_DIR / "ces_max14.json").read_text())
        m22_d = json.loads((OUT_DIR / "ces_max22.json").read_text())
        empty_sha = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        non_empty = {
            lbl: {k: (v["sha256"] != empty_sha and v.get("content_len", 1) > 0) for k, v in d["cases"].items()}
            for lbl, d in [("off", off_d), ("max14", m14_d), ("max22", m22_d)]
        }
        exact_14 = {k: (off_d["cases"][k]["sha256"] == m14_d["cases"][k]["sha256"]) for k in off_d["cases"]}
        exact_22 = {k: (off_d["cases"][k]["sha256"] == m22_d["cases"][k]["sha256"]) for k in off_d["cases"]}
        comp = {
            "non_empty": non_empty,
            "off_vs_max14_exact": exact_14,
            "off_vs_max22_exact": exact_22,
            "off_mean": off_d["edit_mean_tok_s"],
            "max14_mean": m14_d["edit_mean_tok_s"],
            "max22_mean": m22_d["edit_mean_tok_s"],
        }
        (OUT_DIR / "ces_parity.json").write_text(json.dumps(comp, indent=2) + "\n")
        print("  CES PARITY:", json.dumps(comp, indent=2), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
