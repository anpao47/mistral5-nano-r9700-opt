#!/usr/bin/env python3
"""Reusable Phase 9 verification harness: TBO (ON/OFF), warm ABBA llama-bench, 5/5 greedy parity & canon5 ABBA."""
import argparse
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
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def run_tbo(ops, env_var, disable):
    wait_idle()
    env = os.environ.copy()
    if disable:
        env[env_var] = "1"
    else:
        env.pop(env_var, None)
    out = {}
    for op in ops:
        p = subprocess.run([TBO, "test", "-b", "Vulkan1", "-o", op], env=env, capture_output=True, text=True)
        txt = ANSI_RE.sub("", p.stdout + "\n" + p.stderr)
        fails = [ln.strip() for ln in txt.splitlines() if "FAIL" in ln]
        summary = [ln.strip() for ln in txt.splitlines() if "tests passed" in ln or "backends passed" in ln]
        out[op] = {"rc": p.returncode, "summary": summary, "fails": fails[:20], "passed": (p.returncode == 0 and len(fails) == 0)}
        print(f"[tbo {op} {'OFF' if disable else 'ON'}] rc={p.returncode} passed={out[op]['passed']} {summary}", flush=True)
    return out


def bench_args(key):
    if key.startswith("tg"):
        return ["-p", "0", "-n", key[2:]]
    if key.startswith("pp"):
        return ["-p", key[2:], "-n", "0"]
    raise ValueError(f"unknown bench key {key}")


def run_bench(model_path, keys, env_var, disable, tag, reps=5):
    wait_idle()
    env = os.environ.copy()
    if disable:
        env[env_var] = "1"
    else:
        env.pop(env_var, None)
    out = {}
    for k in keys:
        p = subprocess.run(
            [BENCH, "-m", model_path, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024", "-r", str(reps), "-o", "json"] + bench_args(k),
            env=env, capture_output=True, text=True, check=True,
        )
        out[k] = round(float(json.loads(p.stdout)[0]["avg_ts"]), 2)
    print(f"[bench {tag}] {out}", flush=True)
    return out


def run_canon5(model_path, dmax, env_var, disable, tag):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable:
        env[env_var] = "1"
    args = [
        "-m", model_path, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling",
    ]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    log_p = Path(f"/tmp/phase9_verify_{tag}.log")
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
    return {k: round(sum(d[k] for d in ds) / len(ds), 2) for k in ds[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kill-switch", required=True)
    ap.add_argument("--ops", required=True, help="comma-separated TBO ops")
    ap.add_argument("--bench", default="tg128,pp1,pp2,pp3")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--skip-canon5", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ops = [x.strip() for x in args.ops.split(",") if x.strip()]
    bkeys = [x.strip() for x in args.bench.split(",") if x.strip()]
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    res = {
        "kill_switch": args.kill_switch,
        "commit": subprocess.check_output(["git", "-C", str(REPO_ROOT / "llama.cpp"), "rev-parse", "HEAD"], text=True).strip(),
        "tbo_on": run_tbo(ops, args.kill_switch, False),
        "tbo_off": run_tbo(ops, args.kill_switch, True),
    }
    all_tbo_ok = all(v["passed"] for v in res["tbo_on"].values()) and all(v["passed"] for v in res["tbo_off"].values())
    if not all_tbo_ok:
        out_p.write_text(json.dumps(res, indent=2))
        raise SystemExit("TBO FAILED")

    res["llama_bench_abba"] = {}
    for mname, mp in [("stock", STOCK), ("bf16_noiq1s", PROMOTED)]:
        a1 = run_bench(mp, bkeys, args.kill_switch, True, f"{mname}_off1", args.reps)
        b1 = run_bench(mp, bkeys, args.kill_switch, False, f"{mname}_on1", args.reps)
        b2 = run_bench(mp, bkeys, args.kill_switch, False, f"{mname}_on2", args.reps)
        a2 = run_bench(mp, bkeys, args.kill_switch, True, f"{mname}_off2", args.reps)
        off_m, on_m = mean_dicts([a1, a2]), mean_dicts([b1, b2])
        deltas = {k: round(100.0 * (on_m[k] - off_m[k]) / off_m[k], 2) for k in off_m}
        res["llama_bench_abba"][mname] = {"off_mean": off_m, "on_mean": on_m, "delta_pct": deltas, "runs": {"off1": a1, "on1": b1, "on2": b2, "off2": a2}}
        print(f"[ABBA {mname}] OFF={off_m} ON={on_m} DELTA%={deltas}", flush=True)

    if not args.skip_canon5:
        res["canon5_parity"] = {}
        res["canon5_abba"] = {}
        for mname, mp in [("stock", STOCK), ("bf16_noiq1s", PROMOTED)]:
            for dmax in (0, 2):
                r_off, t_off = run_canon5(mp, dmax, args.kill_switch, True, f"{mname}_d{dmax}_off1")
                r_on, t_on = run_canon5(mp, dmax, args.kill_switch, False, f"{mname}_d{dmax}_on1")
                match = sum(1 for k in t_off if t_off[k] == t_on[k])
                res["canon5_parity"][f"{mname}_d{dmax}"] = {"exact": match, "total": len(t_off)}
                print(f"[parity {mname} d{dmax}] {match}/{len(t_off)}", flush=True)
                if dmax == 2:
                    r_on2, _ = run_canon5(mp, dmax, args.kill_switch, False, f"{mname}_d{dmax}_on2")
                    r_off2, _ = run_canon5(mp, dmax, args.kill_switch, True, f"{mname}_d{dmax}_off2")
                    off_tps = round((r_off["mean_tg_tps"] + r_off2["mean_tg_tps"]) / 2.0, 2)
                    on_tps = round((r_on["mean_tg_tps"] + r_on2["mean_tg_tps"]) / 2.0, 2)
                    res["canon5_abba"][mname] = {
                        "off_mean_tps": off_tps,
                        "on_mean_tps": on_tps,
                        "delta_pct": round(100.0 * (on_tps - off_tps) / off_tps, 2),
                        "runs": {"off1": r_off, "on1": r_on, "on2": r_on2, "off2": r_off2},
                    }
                    print(f"[c5 ABBA {mname}] OFF={off_tps} ON={on_tps} DELTA%={res['canon5_abba'][mname]['delta_pct']}", flush=True)

    out_p.write_text(json.dumps(res, indent=2))
    print(f"=== Wrote {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
