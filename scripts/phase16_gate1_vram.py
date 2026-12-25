#!/usr/bin/env python3
"""Track 16E Gate 1: VRAM & per-process VmSwap certification (< 32,300 MiB, 0.0 MiB VmSwap) for opt15."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
IQ2S_R1 = "/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"
MMPROJ = "/home/<user>/Models/mistral5-nano/mmproj/mmproj-F16.gguf"
MTP = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OUT = REPO_ROOT / "runs/phase16/gate1/gate1_vram.json"
OUT.parent.mkdir(parents=True, exist_ok=True)


def wait_idle() -> None:
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def read_proc_vmswap_mib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


CASES = [
    ("iq2s_trim_r1_2x64k_d0", IQ2S_R1,  131072, 2, 1024, "d0", None),
    ("promoted_2x64k_d2",     PROMOTED, 131072, 2, 1024, "d2", None),
    ("stock_2x64k_d2",        STOCK,    131072, 2, 1024, "d2", None),
    ("stock_1x256k_d2",       STOCK,    262144, 1, 1024, "d2", None),
    ("vision_1x64k_d0",       STOCK,     65536, 1, 1024, "d0", MMPROJ),
]


def main() -> None:
    print("=== Gate 1 VRAM & VmSwap Ceiling (mistral5-nano-opt15) ===", flush=True)
    out = {"cases": {}}
    for tag, mpath, ctx_sz, np_slots, bsz, mode, mmproj in CASES:
        wait_idle()
        args = [
            "-m", mpath, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
            "-c", str(ctx_sz), "-np", str(np_slots), "-ctk", "q8_0", "-ctv", "q8_0",
            "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on",
            "-b", str(bsz), "-ub", str(bsz),
            "--no-context-shift", "--cache-reuse", "0",
            "--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32",
            "--backend-sampling",
        ]
        if np_slots > 1:
            args += ["--no-kv-unified", "--slot-prompt-similarity", "0.50"]
        if mmproj:
            args += ["--mmproj", mmproj]
        extra_env = None
        if mode == "d2":
            args += [
                "-md", MTP, "-ngld", "999",
                "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
                "--spec-draft-longctx-pos", "24576", "--spec-draft-longctx-n", "2",
                "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "28",
            ]
            if np_slots > 1:
                args += ["--spec-draft-batch-slots", "1", "--spec-draft-batch-n", "2"]
            extra_env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}

        rec = {"ctx": ctx_sz, "np": np_slots, "batch": bsz, "mode": mode, "model": mpath, "mmproj": mmproj}
        log_p = Path(f"/tmp/p16_g1_{tag}.log")
        try:
            srv = start_server("vk", args, log_p, port=18080, extra_env=extra_env, wait_timeout=300)
            max_vmswap = [0.0]
            stop_sw = threading.Event()

            def sw_mon() -> None:
                while not stop_sw.is_set():
                    s = read_proc_vmswap_mib(srv.proc.pid)
                    if s > max_vmswap[0]:
                        max_vmswap[0] = s
                    time.sleep(0.25)

            th = threading.Thread(target=sw_mon, daemon=True)
            th.start()
            try:
                r = srv.chat([{"role": "user", "content": "Say OK."}], max_tokens=32, temperature=0.0, seed=42, timeout_s=120)
                rec["pred_n"] = r.get("timings", {}).get("predicted_n")
                if tag == "iq2s_trim_r1_2x64k_d0":
                    r2 = srv.chat(
                        [{"role": "user", "content": "Name two primary colors."}],
                        max_tokens=24, temperature=0.7, seed=42,
                        extra={"top_p": 0.95, "top_k": 40}, timeout_s=120,
                    )
                    rec["sampled_pred_n"] = r2.get("timings", {}).get("predicted_n")
                rec["ok"] = True
            finally:
                stop_sw.set()
                th.join(timeout=2)
                srv.stop()
            rec["peak_vram_mib"] = round(srv.peak_vram_mib, 1)
            rec["peak_rss_gib"] = round(srv.peak_rss_gib, 2)
            rec["proc_vmswap_mib"] = round(max_vmswap[0], 1)
            rec["peak_swap_delta_mib"] = round(srv.peak_swap_delta_mib, 1)
            rec["fits_32300"] = srv.peak_vram_mib < 32300.0 and max_vmswap[0] == 0.0
        except Exception as e:
            rec["ok"] = False
            rec["fits_32300"] = False
            rec["error"] = str(e)[:300]
        finally:
            log_p.unlink(missing_ok=True)
        time.sleep(1.5)
        rec["idle_vram_after_mib"] = round(int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) / 1048576.0, 1)
        out["cases"][tag] = rec
        print(
            f"  [{tag:22s}] ok={rec.get('ok')} fits={rec.get('fits_32300')} "
            f"vram={rec.get('peak_vram_mib')} MiB rss={rec.get('peak_rss_gib')} GiB "
            f"proc_vmswap={rec.get('proc_vmswap_mib')} sys_swap_d={rec.get('peak_swap_delta_mib')} "
            f"idle={rec['idle_vram_after_mib']} MiB err={rec.get('error')}",
            flush=True,
        )

    out["all_passed"] = all(
        c.get("ok") and c.get("fits_32300") and c.get("idle_vram_after_mib", 9999) < 500.0
        for c in out["cases"].values()
    )
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {OUT} | all_passed={out['all_passed']}", flush=True)
    if not out["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
