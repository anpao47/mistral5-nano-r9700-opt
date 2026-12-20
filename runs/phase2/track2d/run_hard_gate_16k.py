#!/usr/bin/env python3
"""Phase 2 Track 2D-4: Uncapped max_tokens=16384 Hard Quality Gate (n=20).

Compares:
  - mxfp4_hip_d2_16k:    MXFP4 ROCm0 HIP Dual-Band (-c 24576, dmax=2)
  - iq2xxs_vk_opt1_d2_16k: UD-IQ2_XXS Vulkan1 opt1 (-c 32768, dmax=2, DVM3, --backend-sampling)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
sys.path.insert(0, str(ROOT / "harness"))
import phase1_hard_quality_gate as hq  # read-only import
sys.path.insert(0, str(ROOT / "scripts"))
from phase0_common import build_env

DVM3 = str(ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
LOG_DIR = ROOT / "runs/phase2/track2d/logs_step1b"
OUT_JSON = ROOT / "runs/phase2/track2d/step1b_hard_quality_gate_16k.json"
PORT = 18080
URL = f"http://127.0.0.1:{PORT}"


def vram_mib() -> float:
    return int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) / (1024 * 1024)


def swap_used_mib() -> float:
    d = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        d[k] = int(v.strip().split()[0])
    return (d["SwapTotal"] - d["SwapFree"]) / 1024.0


def proc_rss_gib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / (1024 * 1024)
    except Exception:
        pass
    return 0.0


def wait_health(proc: subprocess.Popen, timeout: int = 360) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"server did not become healthy in {timeout}s")


def chat(prompt: str, max_tokens: int, timeout_s: int = 1200) -> Dict[str, Any]:
    body = {
        "model": "nemochonk",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
    }
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        data = json.loads(r.read().decode())
    data["_wall_s"] = round(time.time() - t0, 2)
    return data


def run_arm(name: str, bin_path: Path, env_extra: Dict[str, str], srv_args: List[str],
            probs: List[Dict[str, Any]], max_tokens: int) -> Dict[str, Any]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    v0 = vram_mib()
    if v0 >= 500.0:
        raise RuntimeError(f"card1 VRAM not idle before {name}: {v0:.1f} MiB")
    log_path = LOG_DIR / f"{name}.log"
    env = os.environ.copy()
    env.update(env_extra)
    sw0 = swap_used_mib()
    peak_vram = v0
    peak_rss = 0.0
    peak_swap_d = 0.0
    cmd = [str(bin_path), "--host", "127.0.0.1", "--port", str(PORT), "-np", "1"] + srv_args
    print(f"\n=== 2D-4 Arm: {name} (n={len(probs)}, max_tokens={max_tokens}) ===", flush=True)
    print("  cmd:", " ".join(cmd), flush=True)
    results = []
    counts = {s: {"passed": 0, "total": 0, "completed": 0, "completed_passed": 0, "truncated": 0}
              for s in ("lcb_medium", "lcb_hard", "hefix")}
    tgs = []
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            wait_health(proc, timeout=360)
            peak_vram = max(peak_vram, vram_mib())
            peak_rss = max(peak_rss, proc_rss_gib(proc.pid))
            peak_swap_d = max(peak_swap_d, swap_used_mib() - sw0)
            print(f"  ready: vram={peak_vram:.1f} MiB rss={peak_rss:.2f} GiB swap_d={peak_swap_d:.1f} MiB", flush=True)
            for idx, p in enumerate(probs):
                try:
                    res = chat(p["prompt"], max_tokens=max_tokens, timeout_s=1200)
                    msg = res["choices"][0]["message"]
                    txt = msg.get("content") or ""
                    fr = res["choices"][0].get("finish_reason")
                    tim = res.get("timings", {})
                    pred_n = tim.get("predicted_n", 0) or 0
                    tg = tim.get("predicted_per_second", 0.0) or 0.0
                    dn = tim.get("draft_n", 0) or 0
                    da = tim.get("draft_n_accepted", 0) or 0
                    wall_s = res.get("_wall_s", 0.0)
                    truncated = (fr == "length" or pred_n >= max_tokens)
                    code = hq.extract_python_code(txt)
                    if p["suite"].startswith("lcb_"):
                        ok, detail = hq.grade_lcb_problem(p["raw"], code)
                    else:
                        ok, detail = hq.grade_hefix_problem(p["raw"], code)
                except Exception as e:
                    fr = "error"
                    pred_n, tg, dn, da, wall_s = 0, 0.0, 0, 0, 0.0
                    truncated = True
                    ok, detail = False, f"ERR:{e}"
                peak_vram = max(peak_vram, vram_mib())
                peak_rss = max(peak_rss, proc_rss_gib(proc.pid))
                peak_swap_d = max(peak_swap_d, swap_used_mib() - sw0)
                sc = counts[p["suite"]]
                sc["total"] += 1
                if ok:
                    sc["passed"] += 1
                if truncated:
                    sc["truncated"] += 1
                else:
                    sc["completed"] += 1
                    if ok:
                        sc["completed_passed"] += 1
                if tg > 0:
                    tgs.append(tg)
                results.append({
                    "id": p["id"],
                    "suite": p["suite"],
                    "passed": ok,
                    "detail": detail,
                    "finish_reason": fr,
                    "truncated": truncated,
                    "pred_n": pred_n,
                    "tg_tps": round(tg, 2),
                    "draft_n": dn,
                    "draft_accepted": da,
                    "wall_s": wall_s,
                })
                st = "PASS" if ok else f"FAIL({detail[:36]})"
                print(f"  [{idx+1:02d}/{len(probs)}] {p['id'].ljust(26)} {st.ljust(44)} tok={str(pred_n).rjust(5)} fr={str(fr).ljust(6)} tg={tg:5.1f} w={wall_s:5.1f}s", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            time.sleep(3)

    tot_pass = sum(v["passed"] for v in counts.values())
    tot_n = sum(v["total"] for v in counts.values())
    tot_comp = sum(v["completed"] for v in counts.values())
    tot_comp_pass = sum(v["completed_passed"] for v in counts.values())
    tot_trunc = sum(v["truncated"] for v in counts.values())
    summary = {
        "name": name,
        "bin": str(bin_path),
        "args": srv_args,
        "env_extra": env_extra,
        "max_tokens": max_tokens,
        "total_passed": tot_pass,
        "total_n": tot_n,
        "total_completed": tot_comp,
        "total_completed_passed": tot_comp_pass,
        "total_completed_pct": round(100.0 * tot_comp_pass / max(1, tot_comp), 1),
        "truncated_count": tot_trunc,
        "by_suite": counts,
        "mean_tg_tps": round(sum(tgs) / max(len(tgs), 1), 2),
        "peak_vram_mib": round(peak_vram, 1),
        "peak_rss_gib": round(peak_rss, 2),
        "peak_swap_delta_mib": round(peak_swap_d, 1),
        "problems": results,
    }
    med = counts["lcb_medium"]
    hrd = counts["lcb_hard"]
    hfx = counts["hefix"]
    print(f"  TOTAL: {tot_pass}/{tot_n} (completed {tot_comp_pass}/{tot_comp}={summary['total_completed_pct']}%, trunc={tot_trunc}) "
          f"med={med['passed']}/{med['total']} "
          f"hard={hrd['passed']}/{hrd['total']}(comp {hrd['completed_passed']}/{hrd['completed']}) "
          f"hefix={hfx['passed']}/{hfx['total']} "
          f"mean_tg={summary['mean_tg_tps']} vram={summary['peak_vram_mib']} rss={summary['peak_rss_gib']} swap_d={summary['peak_swap_delta_mib']}", flush=True)
    return summary


def main():
    probs = hq.select_problems()
    hip_args = [
        "-m", hq.MODEL_MXFP4, "-md", hq.MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "-c", "24576", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-t", "16",
        "-ngl", "999", "-ncmoe", "999", "--moe-cache-mib", "16384", "--moe-cache-cpu-share", "0.95",
        "-fa", "on", "-b", "512", "-ub", "512",
    ]
    vk_args = [
        "-m", hq.MODEL_IQ2, "--device", "Vulkan1", "-ngl", "999",
        "-c", "32768", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja",
        "-fa", "on", "-b", "512", "-ub", "512",
        "-md", hq.MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
    ]
    vk_env = {
        "LD_LIBRARY_PATH": str(ROOT / "build-vk/bin"),
        "LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3,
    }
    hip_env = build_env("hip")

    out = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    only = sys.argv[1] if len(sys.argv) > 1 else "both"
    if only in ("both", "vk"):
        out["iq2xxs_vk_opt1_d2_16k"] = run_arm(
            "iq2xxs_vk_opt1_d2_16k", ROOT / "build-vk/bin/llama-server", vk_env, vk_args, probs, 16384
        )
        OUT_JSON.write_text(json.dumps(out, indent=2))
    if only in ("both", "hip"):
        out["mxfp4_hip_d2_16k"] = run_arm(
            "mxfp4_hip_d2_16k", ROOT / "build-hip/bin/llama-server", hip_env, hip_args, probs, 16384
        )
        OUT_JSON.write_text(json.dumps(out, indent=2))

    if "mxfp4_hip_d2_16k" in out and "iq2xxs_vk_opt1_d2_16k" in out:
        hip_h = out["mxfp4_hip_d2_16k"]["by_suite"]["lcb_hard"]
        vk_h = out["iq2xxs_vk_opt1_d2_16k"]["by_suite"]["lcb_hard"]
        gap_hard = hip_h["completed_passed"] - vk_h["completed_passed"]
        gap_tot = out["mxfp4_hip_d2_16k"]["total_passed"] - out["iq2xxs_vk_opt1_d2_16k"]["total_passed"]
        print("\n=== COMPARISON ===", flush=True)
        print(f"  MXFP4 HIP:   {out['mxfp4_hip_d2_16k']['total_passed']}/20 (Hard {hip_h['passed']}/6, comp {hip_h['completed_passed']}/{hip_h['completed']}, mean_tg={out['mxfp4_hip_d2_16k']['mean_tg_tps']})", flush=True)
        print(f"  IQ2_XXS VK:  {out['iq2xxs_vk_opt1_d2_16k']['total_passed']}/20 (Hard {vk_h['passed']}/6, comp {vk_h['completed_passed']}/{vk_h['completed']}, mean_tg={out['iq2xxs_vk_opt1_d2_16k']['mean_tg_tps']})", flush=True)
        print(f"  Hard comp gap (HIP - VK): {gap_hard}  |  Total gap: {gap_tot}  |  Fallback trigger (>=3 Hard): {gap_hard >= 3}", flush=True)
    print("\nWrote", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
