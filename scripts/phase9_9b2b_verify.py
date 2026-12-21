#!/usr/bin/env python3
"""Track 9B-2b verification: HC_WRITE_MIX s+u lifetime pin (GGML_VK_DISABLE_HC_PREFILL_CHAIN=1)."""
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
OUT_JSON = REPO_ROOT / "runs/phase9/track9b/9b2b_hc_chain_verify.json"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
FLAG = "GGML_VK_DISABLE_HC_PREFILL_CHAIN"


def wait_idle():
    for _ in range(60):
        if int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) < 524288000:
            return
        time.sleep(0.5)
    raise AssertionError("GPU busy")


def run_tbo(disable):
    wait_idle()
    env = os.environ.copy()
    if disable: env[FLAG] = "1"
    else: env.pop(FLAG, None)
    p = subprocess.run([TBO, "test", "-b", "Vulkan1", "-o", "MUL_MAT"], env=env, capture_output=True, text=True)
    txt = ANSI_RE.sub("", p.stdout + "\n" + p.stderr)
    fails = [ln.strip() for ln in txt.splitlines() if "FAIL" in ln]
    summ = [ln.strip() for ln in txt.splitlines() if "tests passed" in ln or "backends passed" in ln]
    out = {"rc": p.returncode, "passed": (p.returncode == 0 and not fails), "summary": summ}
    print(f"[tbo MUL_MAT {'OFF' if disable else 'ON'}] {out}", flush=True)
    return out


def run_bench(mp, disable, tag):
    wait_idle()
    env = os.environ.copy()
    if disable: env[FLAG] = "1"
    else: env.pop(FLAG, None)
    out = {}
    for k, args in [
        ("tg128",  ["-p", "0", "-n", "128"]),
        ("pp3",    ["-p", "3", "-n", "0"]),
        ("pp32",   ["-p", "32", "-n", "0"]),
        ("pp512",  ["-p", "512", "-n", "0"]),
        ("pp1024", ["-p", "1024", "-n", "0"]),
        ("pp2048", ["-p", "2048", "-n", "0"]),
    ]:
        p = subprocess.run([BENCH, "-m", mp, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024", "-r", "5", "-o", "json"] + args,
                           env=env, capture_output=True, text=True, check=True)
        out[k] = round(float(json.loads(p.stdout)[0]["avg_ts"]), 2)
    print(f"[bench {tag}] {out}", flush=True)
    return out


def run_canon5(mp, dmax, disable, tag):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable: env[FLAG] = "1"
    args = ["-m", mp, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024", "--backend-sampling"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/phase9_9b2b_{tag}.log")
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=240)
    texts = {}
    tot_tok, tot_ms = 0, 0.0
    tot_acc, tot_n = 0, 0
    try:
        for pname, msgs in PROMPTS:
            r = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=240)
            m = r["choices"][0]["message"]
            texts[pname] = (m.get("reasoning_content") or "") + "\n<<C>>\n" + (m.get("content") or "")
            t = r.get("timings", {})
            tot_tok += int(t.get("predicted_n", 0))
            tot_ms += float(t.get("predicted_ms", 0.0))
            tot_acc += int(t.get("draft_n_accepted", 0))
            tot_n += int(t.get("draft_n", 0))
    finally:
        srv.stop()
        lp.unlink(missing_ok=True)
    tps = round(1000.0 * tot_tok / tot_ms, 2) if tot_ms > 0 else 0.0
    acc = round(tot_acc / tot_n, 4) if tot_n > 0 else 0.0
    print(f"[canon5 {tag}] tps={tps} acc={acc} vram={srv.peak_vram_mib:.1f} swap={srv.peak_swap_delta_mib:.1f}", flush=True)
    return texts, {"tps": tps, "acc": acc, "peak_vram_mib": round(srv.peak_vram_mib, 1), "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1)}


def mean_d(ds):
    return {k: round(sum(d[k] for d in ds) / len(ds), 2) for k in ds[0]}


def main():
    res = {"tbo_on": run_tbo(False), "tbo_off": run_tbo(True)}
    assert res["tbo_on"]["passed"] and res["tbo_off"]["passed"]

    res["llama_bench_abba"] = {}
    for mname, mp in [("stock", STOCK), ("bf16_noiq1s", PROMOTED)]:
        a1 = run_bench(mp, True,  f"{mname}_off1")
        b1 = run_bench(mp, False, f"{mname}_on1")
        b2 = run_bench(mp, False, f"{mname}_on2")
        a2 = run_bench(mp, True,  f"{mname}_off2")
        off_m, on_m = mean_d([a1, a2]), mean_d([b1, b2])
        dlt = {k: round(100.0 * (on_m[k] - off_m[k]) / off_m[k], 2) for k in off_m}
        res["llama_bench_abba"][mname] = {"off_mean": off_m, "on_mean": on_m, "delta_pct": dlt}
        print(f"[ABBA {mname}] OFF={off_m} ON={on_m} DELTA%={dlt}", flush=True)

    res["parity"] = {}
    res["canon5_abba"] = {}
    for mname, mp in [("stock", STOCK), ("bf16_noiq1s", PROMOTED)]:
        t_off0, m_off0 = run_canon5(mp, 0, True,  f"{mname}_d0_off")
        t_on0,  m_on0  = run_canon5(mp, 0, False, f"{mname}_d0_on")
        ex0 = sum(1 for k in t_off0 if t_off0[k] == t_on0[k])
        res["parity"][f"{mname}_d0"] = f"{ex0}/{len(t_off0)}"
        print(f"[parity {mname} d0] {ex0}/{len(t_off0)}", flush=True)

        t_off1, m_off1 = run_canon5(mp, 2, True,  f"{mname}_d2_off1")
        t_on1,  m_on1  = run_canon5(mp, 2, False, f"{mname}_d2_on1")
        _,      m_on2  = run_canon5(mp, 2, False, f"{mname}_d2_on2")
        _,      m_off2 = run_canon5(mp, 2, True,  f"{mname}_d2_off2")
        ex2 = sum(1 for k in t_off1 if t_off1[k] == t_on1[k])
        res["parity"][f"{mname}_d2"] = f"{ex2}/{len(t_off1)}"
        off_t = round((m_off1["tps"] + m_off2["tps"]) / 2, 2)
        on_t  = round((m_on1["tps"] + m_on2["tps"]) / 2, 2)
        res["canon5_abba"][mname] = {
            "d0_off": m_off0, "d0_on": m_on0,
            "d2_off_tps": off_t, "d2_on_tps": on_t,
            "d2_delta_pct": round(100.0 * (on_t - off_t) / off_t, 2),
            "d2_off_acc": m_off1["acc"], "d2_on_acc": m_on1["acc"],
            "d2_off_vram": m_off1["peak_vram_mib"], "d2_on_vram": m_on1["peak_vram_mib"],
        }
        print(f"[parity {mname} d2] {ex2}/{len(t_off1)} | canon5 ABBA {off_t} -> {on_t} ({res['canon5_abba'][mname]['d2_delta_pct']:+.2f}%)", flush=True)

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"=== Wrote {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
