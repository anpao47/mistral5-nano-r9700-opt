#!/usr/bin/env python3
"""Track 20E Gate 1: VRAM & per-process VmSwap certification (< 32,300 MiB, 0.0 MiB VmSwap) for opt18-rc1."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

sys.dont_write_bytecode = True
sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server  # noqa: E402

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
IQ2S_R1 = "/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf"
MMPROJ = "/home/<user>/Models/mistral5-nano/mmproj/mmproj-F16.gguf"
OUT = REPO_ROOT / "runs/phase20/gate1/gate1_vram.json"
OUT.parent.mkdir(parents=True, exist_ok=True)


def wait_idle() -> None:
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError("GPU busy: %d" % v)


def read_proc_vmswap_mib(pid: int) -> float:
    try:
        for line in Path("/proc/%d/status" % pid).read_text().splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


NM16_M12 = ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "12", "--spec-ngram-mod-n-match", "16"]
NM12_M3 = ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "2", "--spec-ngram-mod-n-max", "3", "--spec-ngram-mod-n-match", "12"]

CASES = [
    ("iq2s_trim_r1_2x64k_d0",          IQ2S_R1, 131072, 2, 1024, None,   ["--spec-type", "none"]),
    ("vision_1x64k_d0",                STOCK,    65536, 1, 1024, MMPROJ, ["--spec-type", "none"]),
    ("iq2s_trim_r1_2x64k_spec_nm16_m12", IQ2S_R1, 131072, 2, 1024, None, NM16_M12),
    ("iq2s_trim_r1_2x64k_spec_nm12_m3",  IQ2S_R1, 131072, 2, 1024, None, NM12_M3),
]


def main() -> None:
    print("=== Gate 1 VRAM & VmSwap Ceiling (mistral5-nano-opt18-rc1) ===", flush=True)
    out = {"cases": {}}
    for tag, mpath, ctx_sz, np_slots, bsz, mmproj, spec_args in CASES:
        wait_idle()
        args: List[str] = [
            "-m", mpath, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
            "-c", str(ctx_sz), "-np", str(np_slots), "-ctk", "q8_0", "-ctv", "q8_0",
            "--load-mode", "none", "--cache-ram", "0", "--jinja", "-fa", "on",
            "-b", str(bsz), "-ub", str(bsz),
            "--no-context-shift", "--cache-reuse", "0",
            "--prefill-itl-target-ms", "80", "--prefill-itl-min-chunk", "32",
            "--backend-sampling",
        ] + spec_args
        if np_slots > 1:
            args += ["--no-kv-unified", "--slot-prompt-similarity", "0.50"]
        if mmproj:
            args += ["--mmproj", mmproj]
        else:
            args += [
                "--reasoning-budget", "8192",
                "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
            ]

        rec = {"ctx": ctx_sz, "np": np_slots, "batch": bsz, "model": mpath, "mmproj": mmproj, "spec_args": spec_args}
        log_p = Path("/tmp/p20_g1_%s.log" % tag)
        try:
            srv = start_server("vk", args, log_p, port=18080, wait_timeout=300)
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
                rec["pred_n"] = (r.get("timings") or {}).get("predicted_n")
                if not mmproj:
                    r2 = srv.chat(
                        [{"role": "user", "content": "Name two primary colors."}],
                        max_tokens=24, temperature=0.7, seed=42,
                        extra={"top_p": 0.95, "top_k": 40}, timeout_s=120,
                    )
                    rec["sampled_pred_n"] = (r2.get("timings") or {}).get("predicted_n")
                rec["ok"] = True
            finally:
                stop_sw.set()
                th.join(timeout=2)
                srv.stop()
            rec["peak_vram_mib"] = round(srv.peak_vram_mib, 1)
            rec["peak_rss_gib"] = round(srv.peak_rss_gib, 2)
            rec["proc_vmswap_mib"] = round(max_vmswap[0], 1)
            rec["peak_swap_delta_mib"] = round(srv.peak_swap_delta_mib, 1)
            rec["fits_32300"] = srv.peak_vram_mib < 32300.0 and max_vmswap[0] == 0.0 and srv.peak_swap_delta_mib == 0.0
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
            "  [%s] ok=%s fits=%s vram=%s MiB rss=%s GiB proc_vmswap=%s sys_swap_d=%s idle=%s MiB err=%s" % (
                tag.ljust(33), rec.get("ok"), rec.get("fits_32300"),
                rec.get("peak_vram_mib"), rec.get("peak_rss_gib"),
                rec.get("proc_vmswap_mib"), rec.get("peak_swap_delta_mib"),
                rec["idle_vram_after_mib"], rec.get("error"),
            ),
            flush=True,
        )

    out["all_passed"] = all(
        c.get("ok") and c.get("fits_32300") and c.get("idle_vram_after_mib", 9999) < 500.0
        for c in out["cases"].values()
    )
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE %s | all_passed=%s" % (OUT, out["all_passed"]), flush=True)
    if not out["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
