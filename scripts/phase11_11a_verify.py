#!/usr/bin/env python3
"""Track 11A verification: TBO ON/OFF, auto-bypass, MTP 262K/64K profile, warm ABBA."""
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
TBO = str(REPO_ROOT / "build-vk/bin/test-backend-ops")
OUT_JSON = REPO_ROOT / "runs/phase11/track11a/11a_verify.json"
KILL = "GGML_VK_DISABLE_LMHEAD_SCREEN_SAMPLED"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return v
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def run_tbo(ops, disable):
    wait_idle()
    env = os.environ.copy()
    if disable:
        env[KILL] = "1"
    else:
        env.pop(KILL, None)
    out = {}
    for op in ops:
        p = subprocess.run([TBO, "test", "-b", "Vulkan1", "-o", op], env=env, capture_output=True, text=True)
        txt = ANSI_RE.sub("", p.stdout + "\n" + p.stderr)
        fails = [ln.strip() for ln in txt.splitlines() if "FAIL" in ln]
        summary = [ln.strip() for ln in txt.splitlines() if "tests passed" in ln or "backends passed" in ln]
        out[op] = {"rc": p.returncode, "summary": summary, "fails": fails[:20], "passed": (p.returncode == 0 and len(fails) == 0)}
        lbl = "OFF" if disable else "ON"
        print(f"[tbo {op} {lbl}] rc={p.returncode} passed={out[op]['passed']} {summary}", flush=True)
    return out


def server_args(model_path, dmax, extra=None):
    args = [
        "-m", model_path, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling",
    ]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp",
                 "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    if extra:
        args += extra
    return args


def run_canon5(model_path, dmax, disable, tag, req_kwargs, extra_args=None, extra_env=None, max_tokens=512, prompts=None):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable:
        env[KILL] = "1"
    if extra_env:
        env.update(extra_env)
    log_p = Path(f"/tmp/p11_11a_{tag}.log")
    log_p.unlink(missing_ok=True)
    srv = start_server("vk", server_args(model_path, dmax, extra_args), log_p, port=18080, extra_env=env, wait_timeout=240)
    tgs, texts, dn, da = [], {}, 0, 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        temp = req_kwargs.get("temperature", 0.0)
        seed = req_kwargs.get("seed", 42)
        extra = {k: v for k, v in req_kwargs.items() if k not in ("temperature", "seed")}
        for pname, msgs in (prompts if prompts is not None else PROMPTS):
            r = srv.chat(msgs, max_tokens=max_tokens, temperature=temp, seed=seed, extra=extra or None, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts[pname] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
            tim = r.get("timings", {}) or {}
            tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
            dn += int(tim.get("draft_n", 0) or 0)
            da += int(tim.get("draft_n_accepted", 0) or 0)
    finally:
        srv.stop()
    log_txt = log_p.read_text(errors="replace") if log_p.exists() else ""
    log_p.unlink(missing_ok=True)
    rec = {
        "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
        "per_prompt_tps": [round(x, 2) for x in tgs],
        "acc_rate": round(da / dn, 4) if dn else None,
        "draft_n": dn,
        "draft_acc": da,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
        "idle_after_mib": round(wait_idle() / 1048576.0, 1),
    }
    print(f"[c5 {tag}] {rec}", flush=True)
    return rec, texts, log_txt


def parse_screen_stats(txt):
    tk_us, arg_us, full_us, m64_us = [], [], [], []
    for ln in txt.splitlines():
        if "LMHEAD_SCREEN_TOPK" in ln:
            m = re.search(r"=\s*([0-9.]+)\s*us", ln)
            if m: tk_us.append(float(m.group(1)))
        elif "LMHEAD_SCREEN_ARGMAX" in ln:
            m = re.search(r"=\s*([0-9.]+)\s*us", ln)
            if m: arg_us.append(float(m.group(1)))
        elif "MUL_MAT_VEC q5_K m=262144" in ln:
            m = re.search(r"=\s*([0-9.]+)\s*us", ln)
            if m: full_us.append(float(m.group(1)))
        elif "MUL_MAT_VEC q5_K m=65536" in ln:
            m = re.search(r"=\s*([0-9.]+)\s*us", ln)
            if m: m64_us.append(float(m.group(1)))
    def sm(arr):
        return {"count": len(arr), "mean_us": round(sum(arr)/len(arr), 2) if arr else None}
    return {
        "lmhead_screen_topk": sm(tk_us),
        "lmhead_screen_argmax": sm(arg_us),
        "full_q5k_262k": sm(full_us),
        "full_q5k_64k": sm(m64_us),
    }


def run_bypass_test(case_name, req_kwargs, extra_server_args=None, expected_screen=False):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3, "GGML_VK_PERF_LOGGER": "1"}
    log_p = Path(f"/tmp/p11_11a_bp_{case_name}.log")
    log_p.unlink(missing_ok=True)
    srv = start_server("vk", server_args(PROMOTED, 0, extra_server_args), log_p, port=18080, extra_env=env, wait_timeout=240)
    try:
        temp = req_kwargs.get("temperature", 0.0)
        seed = req_kwargs.get("seed", 42)
        extra = {k: v for k, v in req_kwargs.items() if k not in ("temperature", "seed")}
        srv.chat([{"role": "user", "content": "Output a short JSON object with keys a and b explaining quicksort."}], max_tokens=32, temperature=temp, seed=seed, extra=extra or None, timeout_s=120)
    finally:
        srv.stop()
    txt = log_p.read_text(errors="replace") if log_p.exists() else ""
    log_p.unlink(missing_ok=True)
    st = parse_screen_stats(txt)
    n_scr = st["lmhead_screen_topk"]["count"] + st["lmhead_screen_argmax"]["count"]
    ok = (n_scr > 0) if expected_screen else (n_scr == 0)
    print(f"[bypass {case_name}] ok={ok} screen_topk={st['lmhead_screen_topk']['count']} screen_arg={st['lmhead_screen_argmax']['count']} full262={st['full_q5k_262k']['count']}", flush=True)
    return {"passed": ok, "stats": st}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = {"commit": subprocess.check_output(["git", "-C", str(REPO_ROOT / "llama.cpp"), "rev-parse", "HEAD"], text=True).strip(), "kill_switch": KILL}

    if mode in ("all", "tbo"):
        ops = ["MUL_MAT", "TOP_K", "GET_ROWS", "ARGMAX", "PAD"]
        res["tbo_on"] = run_tbo(ops, False)
        res["tbo_off"] = run_tbo(ops, True)

    if mode in ("all", "perf"):
        res["perf"] = {}
        for label, dmax, dis, kw, prompt in [
            ("d0_sampled_on",   0, False, {"temperature": 0.7, "top_p": 0.95, "top_k": 40, "seed": 42}, PROMPTS[:1]),
            ("d0_sampled_off",  0, True,  {"temperature": 0.7, "top_p": 0.95, "top_k": 40, "seed": 42}, PROMPTS[:1]),
            ("d2_sampled_on",   2, False, {"temperature": 0.7, "top_p": 0.95, "top_k": 40, "seed": 42}, PROMPTS[:1]),
            ("d2_greedy_on",    2, False, {"temperature": 0.0, "seed": 42}, [PROMPTS[2]]),
            ("d2_greedy_off",   2, True,  {"temperature": 0.0, "seed": 42}, [PROMPTS[2]]),
            ("d2_greedy_p0_on", 2, False, {"temperature": 0.0, "seed": 42}, PROMPTS[:1]),
        ]:
            rec, _, txt = run_canon5(PROMOTED, dmax, dis, label, kw, extra_env={"GGML_VK_PERF_LOGGER": "1"}, max_tokens=64, prompts=prompt)
            st = parse_screen_stats(txt)
            res["perf"][label] = {"rec": rec, "stats": st}
            print(f"[perf {label}] {st}", flush=True)

        res["bypass"] = {
            "sampled_default_on": run_bypass_test("samp_on", {"temperature": 0.7, "top_p": 0.95, "top_k": 40, "seed": 42}, expected_screen=True),
            "top_k_64_on":        run_bypass_test("topk64_on", {"temperature": 0.7, "top_p": 0.95, "top_k": 64, "seed": 42}, expected_screen=True),
            "top_k_100_bypass":   run_bypass_test("topk100", {"temperature": 0.7, "top_p": 0.95, "top_k": 100, "seed": 42}, expected_screen=False),
            "repeat_penalty":     run_bypass_test("reppen", {"temperature": 0.7, "top_k": 40, "repeat_penalty": 1.15}, expected_screen=False),
            "logit_bias":         run_bypass_test("bias", {"temperature": 0.7, "top_k": 40, "logit_bias": [[100, -10.0]]}, expected_screen=False),
            "json_object":        run_bypass_test("json", {"temperature": 0.7, "top_k": 40, "response_format": {"type": "json_object"}}, expected_screen=False),
            "logprobs":           run_bypass_test("logprobs", {"temperature": 0.7, "top_k": 40, "logprobs": True, "top_logprobs": 2}, expected_screen=False),
            "reasoning_budget":   run_bypass_test("rbudget16", {"temperature": 0.7, "top_k": 40}, extra_server_args=["--reasoning-budget", "16", "--reasoning-budget-message", "Stop thinking."], expected_screen=False),
        }

    if mode in ("all", "abba"):
        abba = {}
        parity = {}
        topb = os.environ.get("GGML_VK_LMHEAD_SCREEN_SAMPLED_TOPB", "64")
        extra_env = {"GGML_VK_LMHEAD_SCREEN_SAMPLED_TOPB": topb}
        samp_kw = {"temperature": 0.7, "top_p": 0.95, "top_k": 40, "seed": 42}
        greedy_kw = {"temperature": 0.0, "seed": 42}
        for mname, mpath in [("stock", STOCK), ("promoted", PROMOTED)]:
            for dmax, lbl, kw in [
                (0, "d0_sampled", samp_kw),
                (2, "d2_sampled", samp_kw),
                (2, "d2_greedy",  greedy_kw),
            ]:
                key = f"{mname}_{lbl}"
                r_a1, t_a1, _ = run_canon5(mpath, dmax, True,  f"{key}_off1", kw, extra_env=extra_env)
                r_b1, t_b1, _ = run_canon5(mpath, dmax, False, f"{key}_on1",  kw, extra_env=extra_env)
                r_b2, t_b2, _ = run_canon5(mpath, dmax, False, f"{key}_on2",  kw, extra_env=extra_env)
                r_a2, t_a2, _ = run_canon5(mpath, dmax, True,  f"{key}_off2", kw, extra_env=extra_env)
                off_m = round((r_a1["mean_tg_tps"] + r_a2["mean_tg_tps"]) / 2.0, 2)
                on_m  = round((r_b1["mean_tg_tps"] + r_b2["mean_tg_tps"]) / 2.0, 2)
                pct = round((on_m / off_m - 1.0) * 100.0, 2) if off_m else 0.0
                ex = sum(1 for p, _ in PROMPTS if t_a1[p] == t_b1[p])
                parity[key] = f"{ex}/5"
                abba[key] = {
                    "topb": int(topb),
                    "off_mean": off_m, "on_mean": on_m, "delta_pct": pct,
                    "off_runs": [r_a1, r_a2], "on_runs": [r_b1, r_b2],
                    "vram_delta_mib": round(r_b1["peak_vram_mib"] - r_a1["peak_vram_mib"], 1),
                }
                print(f"[ABBA {key}] OFF={off_m} ON={on_m} ({pct:+.2f}%) parity={ex}/5 vram_d={abba[key]['vram_delta_mib']} MiB", flush=True)
        res["abba"] = abba
        res["parity"] = parity

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    if OUT_JSON.exists():
        old = json.loads(OUT_JSON.read_text())
        old.update(res)
        res = old
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(f"WROTE {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
