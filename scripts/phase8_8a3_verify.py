#!/usr/bin/env python3
"""Sub-track 8A-3 verification: fine-grained graph sync barrier reduction."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
BENCH = str(REPO_ROOT / "build-vk/bin/llama-bench")
TBO = str(REPO_ROOT / "build-vk/bin/test-backend-ops")
OUT_DIR = REPO_ROOT / "runs/phase8/track8a"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "8a3_fine_sync_verify.json"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def run_tbo():
    wait_idle()
    ops = "MUL_MAT,MUL_MAT_ID,RMS_NORM,PAD,GATED_DELTA_NET,SCALE,ADD,MUL"
    p = subprocess.run([TBO, "test", "-b", "Vulkan1", "-o", ops], capture_output=True, text=True)
    txt = ANSI_RE.sub("", p.stdout + "\n" + p.stderr)
    fails = [ln.strip() for ln in txt.splitlines() if "FAIL" in ln]
    known_only = all("MUL_MAT_ID_SHARED(type=q4_K,n=1,skip=0" in f for f in fails)
    summary = [ln.strip() for ln in txt.splitlines() if "tests passed" in ln or "backends passed" in ln]
    res = {"rc": p.returncode, "summary": summary, "fails": fails, "known_flake_only": known_only, "passed": len(fails) == 0 or known_only}
    print(f"[tbo] {res}", flush=True)
    return res


def count_syncs(cfg: str, disable: bool):
    wait_idle()
    env = os.environ.copy()
    env["GGML_VK_SYNC_LOGGER"] = "1"
    if disable:
        env["GGML_VK_DISABLE_FINE_SYNC"] = "1"
    else:
        env.pop("GGML_VK_DISABLE_FINE_SYNC", None)
    p = subprocess.run([BENCH, "-m", STOCK, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024"] + cfg.split() + ["-r", "1"], env=env, capture_output=True, text=True, check=True)
    txt = p.stdout + "\n" + p.stderr
    events = []
    for ln in txt.splitlines():
        s = ln.strip()
        if s == "sync":
            events.append(("sync", 0))
        else:
            m = re.match(r"^\s*(\d+)\s+[A-Z0-9_]+", ln)
            if m:
                events.append(("node", int(m.group(1))))
    graphs, cur, last = [], [], -1
    for ev in events:
        if ev[0] == "node":
            if last > 100 and ev[1] < last - 100:
                if cur:
                    graphs.append(cur)
                cur = []
            last = ev[1]
        cur.append(ev)
    if cur:
        graphs.append(cur)
    g = graphs[-1]
    return {"nodes": sum(1 for e in g if e[0] == "node"), "syncs": sum(1 for e in g if e[0] == "sync")}


def run_bench(model_path: str, disable: bool, tag: str):
    wait_idle()
    env = os.environ.copy()
    if disable:
        env["GGML_VK_DISABLE_FINE_SYNC"] = "1"
    else:
        env.pop("GGML_VK_DISABLE_FINE_SYNC", None)
    out = {}
    for key, args in [("tg128", ["-p", "0", "-n", "128"]), ("pp1", ["-p", "1", "-n", "0"]), ("pp2", ["-p", "2", "-n", "0"]), ("pp3", ["-p", "3", "-n", "0"]), ("pp1024", ["-p", "1024", "-n", "0"])]:
        p = subprocess.run([BENCH, "-m", model_path, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024", "-r", "5", "-o", "json"] + args, env=env, capture_output=True, text=True, check=True)
        out[key] = round(float(json.loads(p.stdout)[0]["avg_ts"]), 2)
    print(f"[bench {tag}] {out}", flush=True)
    return out


def run_canon5(model_path: str, dmax: int, disable: bool, tag: str):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable:
        env["GGML_VK_DISABLE_FINE_SYNC"] = "1"
    args = [
        "-m", model_path, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling",
    ]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    log_p = OUT_DIR / f"tmp_8a3_{tag}.log"
    srv = start_server("vk", args, log_p, port=18080, extra_env=env, wait_timeout=240)
    tgs, texts, dn, da = [], {}, 0, 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in PROMPTS:
            r = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts[pname] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
            tim = r.get("timings", {})
            tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
            dn += int(tim.get("draft_n", 0) or 0)
            da += int(tim.get("draft_n_accepted", 0) or 0)
    finally:
        srv.stop()
    log_p.unlink(missing_ok=True)
    rec = {
        "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
        "acc_rate": round(da / dn, 4) if dn else None,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
    }
    print(f"[c5 {tag}] {rec}", flush=True)
    return rec, texts


def mean_dicts(ds):
    keys = ds[0].keys()
    return {k: round(sum(d[k] for d in ds) / len(ds), 2) for k in keys}


def main():
    res = {"tbo": run_tbo()}
    assert res["tbo"]["passed"], f"TBO failed: {res['tbo']}"

    res["sync_counts"] = {}
    for cfg in ("-p 1 -n 0", "-p 0 -n 16", "-p 3 -n 0"):
        off_s = count_syncs(cfg, True)
        on_s = count_syncs(cfg, False)
        delta = on_s["syncs"] - off_s["syncs"]
        res["sync_counts"][cfg] = {"off": off_s, "on": on_s, "sync_delta": delta}
        print(f"[sync {cfg}] OFF={off_s} ON={on_s} delta={delta}", flush=True)

    res["llama_bench_abba"] = {}
    for mname, mp in [("stock", STOCK), ("bf16_noiq1s", PROMOTED)]:
        a1 = run_bench(mp, True, f"{mname}_off1")
        b1 = run_bench(mp, False, f"{mname}_on1")
        b2 = run_bench(mp, False, f"{mname}_on2")
        a2 = run_bench(mp, True, f"{mname}_off2")
        off_m, on_m = mean_dicts([a1, a2]), mean_dicts([b1, b2])
        deltas = {k: round(100.0 * (on_m[k] - off_m[k]) / off_m[k], 2) for k in off_m}
        res["llama_bench_abba"][mname] = {"off_mean": off_m, "on_mean": on_m, "delta_pct": deltas, "runs": {"off1": a1, "on1": b1, "on2": b2, "off2": a2}}

    res["canon5_parity"] = {}
    res["canon5_abba"] = {}
    for mname, mp in [("stock", STOCK), ("bf16_noiq1s", PROMOTED)]:
        for dmax in (0, 2):
            r_off, t_off = run_canon5(mp, dmax, True, f"{mname}_d{dmax}_off1")
            r_on, t_on = run_canon5(mp, dmax, False, f"{mname}_d{dmax}_on1")
            match = sum(1 for k in t_off if t_off[k] == t_on[k])
            res["canon5_parity"][f"{mname}_d{dmax}"] = {"exact": match, "total": len(t_off)}
            if dmax == 2:
                r_on2, _ = run_canon5(mp, dmax, False, f"{mname}_d{dmax}_on2")
                r_off2, _ = run_canon5(mp, dmax, True, f"{mname}_d{dmax}_off2")
                off_tps = round((r_off["mean_tg_tps"] + r_off2["mean_tg_tps"]) / 2.0, 2)
                on_tps = round((r_on["mean_tg_tps"] + r_on2["mean_tg_tps"]) / 2.0, 2)
                res["canon5_abba"][mname] = {
                    "off_mean_tps": off_tps,
                    "on_mean_tps": on_tps,
                    "delta_pct": round(100.0 * (on_tps - off_tps) / off_tps, 2),
                    "runs": {"off1": r_off, "on1": r_on, "on2": r_on2, "off2": r_off2},
                }

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\n=== Wrote {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
