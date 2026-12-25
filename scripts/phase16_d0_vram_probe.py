#!/usr/bin/env python3
"""Phase 16 Gate-1-compatible d=0 (no MTP) 1x64K / 2x64K VRAM overhead probe.

DO NOT run while DISIRI's R9700 GPU is busy.
Run once the GPU is idle (< 500 MiB on card1) to lock in exact --fit off d=0 VRAM budgets
at -b/-ub 1024 and -b/-ub 512 (and optionally compare against d=2 MTP via --with-mtp).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from phase0_common import REPO_ROOT, start_server
from phase16_gsq_rco_graft import parse_gguf_raw

DEFAULT_MODELS = [
    "stock=/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf",
    "promoted=/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf",
]
DEFAULT_MTP = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DEFAULT_DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
DEFAULT_OUT = REPO_ROOT / "runs/phase16/d0_vram_probe.json"
CARD1_VRAM_USED = Path("/sys/class/drm/card1/device/mem_info_vram_used")


def wait_idle(max_bytes: int = 524288000, polls: int = 60, sleep_s: float = 0.5) -> None:
    v = 0
    for _ in range(polls):
        v = int(CARD1_VRAM_USED.read_text().strip())
        if v < max_bytes:
            return
        time.sleep(sleep_s)
    raise AssertionError(f"GPU busy: {v / 1048576.0:.1f} MiB used on card1")


def read_gguf_weight_summary(path: Path) -> Dict[str, Optional[float]]:
    if not path.exists():
        return {"file_mib": None, "total_tensor_mib": None, "excl_embd_mib": None, "embd_mib": None}
    try:
        _, tensors, _, _ = parse_gguf_raw(path)
        total_b = sum(t["n_bytes"] for t in tensors)
        embd_b = sum(t["n_bytes"] for t in tensors if t["name"] == "token_embd.weight")
        return {
            "file_mib": round(path.stat().st_size / 1048576.0, 1),
            "total_tensor_mib": round(total_b / 1048576.0, 1),
            "excl_embd_mib": round((total_b - embd_b) / 1048576.0, 1),
            "embd_mib": round(embd_b / 1048576.0, 1),
        }
    except Exception:
        return {"file_mib": round(path.stat().st_size / 1048576.0, 1), "total_tensor_mib": None, "excl_embd_mib": None, "embd_mib": None}


def parse_models(items: List[str]) -> List[Tuple[str, str]]:
    out = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --models entry {item!r}; expected tag=/path/to/model.gguf")
        tag, path = item.split("=", 1)
        out.append((tag.strip(), path.strip()))
    return out


def parse_slots(spec: str) -> List[Tuple[int, int]]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Invalid --slots entry {part!r}; expected ctx:np (e.g. 131072:2)")
        ctx_s, np_s = part.split(":", 1)
        out.append((int(ctx_s), int(np_s)))
    return out


def slot_label(ctx_sz: int, np_slots: int) -> str:
    per_slot_k = (ctx_sz // np_slots) // 1024
    return f"{np_slots}x{per_slot_k}k"


def run_cell(
    tag: str,
    model_path: str,
    weights: Dict[str, Optional[float]],
    ctx_sz: int,
    np_slots: int,
    bsz: int,
    mode: str,
    mtp_path: str,
    dvm3_path: str,
    port: int,
) -> dict:
    wait_idle()
    args = [
        "-m", model_path, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", str(ctx_sz), "-np", str(np_slots), "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", str(bsz), "-ub", str(bsz),
        "--no-context-shift", "--cache-reuse", "0",
        "--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32",
        "--backend-sampling",
    ]
    if np_slots > 1:
        args += ["--no-kv-unified", "--slot-prompt-similarity", "0.50"]

    extra_env: Optional[Dict[str, str]] = None
    if mode == "d2":
        args += [
            "-md", mtp_path, "-ngld", "999",
            "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
            "--spec-draft-longctx-pos", "24576", "--spec-draft-longctx-n", "2",
            "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "28",
        ]
        if np_slots > 1:
            args += ["--spec-draft-batch-slots", "1", "--spec-draft-batch-n", "2"]
        extra_env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": dvm3_path}

    rec: dict = {
        "tag": tag,
        "mode": mode,
        "model": model_path,
        "ctx": ctx_sz,
        "np": np_slots,
        "batch": bsz,
        "weights": weights,
    }
    log_p = Path(f"/tmp/p16_vram_{tag}.log")
    try:
        srv = start_server("vk", args, log_p, port=port, extra_env=extra_env, wait_timeout=240)
        try:
            r = srv.chat([{"role": "user", "content": "Say OK."}], max_tokens=32, temperature=0.0, seed=42, timeout_s=120)
            rec["ok"] = True
            timings = r.get("timings", {})
            rec["pred_n"] = timings.get("predicted_n")
            rec["pred_tps"] = round(timings.get("predicted_per_second", 0.0), 2)
        finally:
            srv.stop()
        rec["peak_vram_mib"] = round(srv.peak_vram_mib, 1)
        rec["peak_rss_gib"] = round(srv.peak_rss_gib, 2)
        rec["peak_swap_delta_mib"] = round(srv.peak_swap_delta_mib, 1)
        rec["fits_32300"] = srv.peak_vram_mib < 32300.0 and srv.peak_swap_delta_mib == 0.0
        if weights.get("excl_embd_mib") is not None:
            rec["overhead_vs_excl_embd_mib"] = round(srv.peak_vram_mib - weights["excl_embd_mib"], 1)
        if weights.get("file_mib") is not None:
            rec["overhead_vs_file_mib"] = round(srv.peak_vram_mib - weights["file_mib"], 1)
    except Exception as e:
        rec["ok"] = False
        rec["fits_32300"] = False
        rec["error"] = str(e)[:300]
    finally:
        log_p.unlink(missing_ok=True)
    time.sleep(1.5)
    rec["idle_vram_after_mib"] = round(int(CARD1_VRAM_USED.read_text().strip()) / 1048576.0, 1)
    print(
        f"  [{tag}] ok={rec.get('ok')} fits={rec.get('fits_32300')} "
        f"vram={rec.get('peak_vram_mib')} MiB oh_excl_embd={rec.get('overhead_vs_excl_embd_mib')} MiB "
        f"oh_file={rec.get('overhead_vs_file_mib')} MiB rss={rec.get('peak_rss_gib')} GiB "
        f"swap_d={rec.get('peak_swap_delta_mib')} idle={rec['idle_vram_after_mib']} MiB "
        f"err={rec.get('error')}",
        flush=True,
    )
    return rec


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 16 --fit off d=0 (no MTP) 1x64K / 2x64K VRAM probe")
    p.add_argument("--models", action="append", default=None, help="Repeatable tag=/path/to/model.gguf")
    p.add_argument("--batches", default="1024,512", help="Comma-separated -b/-ub batch sizes")
    p.add_argument("--slots", default="65536:1,131072:2", help="Comma-separated ctx:np specs")
    p.add_argument("--with-mtp", action="store_true", help="Also run matching d=2 MTP cell for direct delta")
    p.add_argument("--mtp-path", default=DEFAULT_MTP)
    p.add_argument("--dvm3-path", default=DEFAULT_DVM3)
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--out", default=str(DEFAULT_OUT))
    args = p.parse_args()

    models = parse_models(args.models if args.models else DEFAULT_MODELS)
    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
    slots = parse_slots(args.slots)
    modes = ["d0", "d2"] if args.with_mtp else ["d0"]

    print(
        f"=== Phase 16 VRAM Probe | models={[t for t, _ in models]} "
        f"slots={slots} batches={batches} modes={modes} ===",
        flush=True,
    )
    out: dict = {
        "batches": batches,
        "slots": [{"ctx": c, "np": n, "label": slot_label(c, n)} for c, n in slots],
        "modes": modes,
        "cases": {},
        "d2_minus_d0_delta_mib": {},
    }

    for mtag, mpath in models:
        weights = read_gguf_weight_summary(Path(mpath))
        print(f"\nModel {mtag}: {mpath} | weights={weights}", flush=True)
        for ctx_sz, np_slots in slots:
            slabel = slot_label(ctx_sz, np_slots)
            for bsz in batches:
                pair_vram: Dict[str, float] = {}
                for mode in modes:
                    ctag = f"{mtag}_{slabel}_b{bsz}_{mode}"
                    rec = run_cell(
                        tag=ctag,
                        model_path=mpath,
                        weights=weights,
                        ctx_sz=ctx_sz,
                        np_slots=np_slots,
                        bsz=bsz,
                        mode=mode,
                        mtp_path=args.mtp_path,
                        dvm3_path=args.dvm3_path,
                        port=args.port,
                    )
                    out["cases"][ctag] = rec
                    if rec.get("ok") and rec.get("peak_vram_mib") is not None:
                        pair_vram[mode] = rec["peak_vram_mib"]
                if "d0" in pair_vram and "d2" in pair_vram:
                    key = f"{mtag}_{slabel}_b{bsz}"
                    delta = round(pair_vram["d2"] - pair_vram["d0"], 1)
                    out["d2_minus_d0_delta_mib"][key] = delta
                    print(f"  => MTP delta ({key}): d2 - d0 = {delta:+.1f} MiB", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWROTE {out_path}", flush=True)


if __name__ == "__main__":
    main()
