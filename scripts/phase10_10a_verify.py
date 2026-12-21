#!/usr/bin/env python3
"""Track 10A verification: TBO ON/OFF, perf logger & auto-bypass checks, 5/5 greedy parity, warm ABBA, llama-bench."""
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
OUT_JSON = REPO_ROOT / "runs/phase10/track10a/10a_verify.json"
KILL = "GGML_VK_DISABLE_LMHEAD_SCREEN"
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
        print(f"[tbo {op} {'OFF' if disable else 'ON'}] rc={p.returncode} passed={out[op]['passed']} {summary}", flush=True)
    return out


def server_args(model_path, dmax, extra=None):
    args = [
        "-m", model_path, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling",
    ]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    if extra:
        args += extra
    return args


def run_canon5(model_path, dmax, disable, tag, extra_args=None, extra_env=None, max_tokens=512, prompts=None):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable:
        env[KILL] = "1"
    if extra_env:
        env.update(extra_env)
    log_p = Path(f"/tmp/phase10_10a_{tag}.log")
    log_p.unlink(missing_ok=True)
    srv = start_server("vk", server_args(model_path, dmax, extra_args), log_p, port=18080, extra_env=env, wait_timeout=240)
    tgs, texts, dn, da = [], {}, 0, 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in (prompts if prompts is not None else PROMPTS):
            r = srv.chat(msgs, max_tokens=max_tokens, temperature=0.0, seed=42, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts[pname] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
            tim = r.get("timings", {})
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
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
        "idle_after_mib": round(wait_idle() / 1048576.0, 1),
    }
    print(f"[c5 {tag}] {rec}", flush=True)
    return rec, texts, log_txt


def parse_perf_log(txt):
    hits = {}
    for ln in txt.splitlines():
        if "LMHEAD_SCREEN_ARGMAX" in ln or ("MUL_MAT_VEC" in ln and "q5_K" in ln):
            hits.setdefault("lines", []).append(ln.strip())
    return hits


def run_bypass_test(case_name, model_path, dmax, req_kwargs, extra_server_args=None):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3, "GGML_VK_PERF_LOGGER": "1"}
    log_p = Path(f"/tmp/phase10_10a_bp_{case_name}.log")
    log_p.unlink(missing_ok=True)
    srv = start_server("vk", server_args(model_path, dmax, extra_server_args), log_p, port=18080, extra_env=env, wait_timeout=240)
    ok = False
    err = None
    content = ""
    try:
        import urllib.request
        payload = {
            "model": "test",
            "messages": [{"role": "user", "content": "Write a 1-sentence JSON object describing 2+2."}],
            "max_tokens": 48,
            "seed": 42,
        }
        payload.update(req_kwargs)
        req = urllib.request.Request(
            "http://127.0.0.1:18080/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            r = json.loads(resp.read().decode())
        msg = r["choices"][0]["message"]
        content = (msg.get("content") or msg.get("reasoning_content") or "")[:120]
        ok = resp.status == 200 and len(content) > 0
    except Exception as e:
        err = repr(e)
    finally:
        srv.stop()
    log_txt = log_p.read_text(errors="replace") if log_p.exists() else ""
    log_p.unlink(missing_ok=True)
    screen_lines = [ln.strip() for ln in log_txt.splitlines() if "LMHEAD_SCREEN_ARGMAX" in ln]
    q5k_lines = [ln.strip() for ln in log_txt.splitlines() if "q5_K" in ln and "262144" in ln]
    rec = {
        "ok": ok,
        "error": err,
        "screen_count_lines": len(screen_lines),
        "screen_sample": screen_lines[:5],
        "q5k_sample": q5k_lines[:5],
        "content_head": content,
    }
    print(f"[bypass {case_name}] ok={ok} screen_lines={len(screen_lines)} err={err}", flush=True)
    return rec


def run_bench(model_path, disable, tag):
    wait_idle()
    env = os.environ.copy()
    if disable:
        env[KILL] = "1"
    else:
        env.pop(KILL, None)
    out = {}
    for k, bargs in [("tg128", ["-p", "0", "-n", "128"]), ("pp512", ["-p", "512", "-n", "0"]), ("pp1024", ["-p", "1024", "-n", "0"])]:
        p = subprocess.run(
            [BENCH, "-m", model_path, "-ngl", "99", "-dev", "Vulkan1", "-fa", "1", "-b", "1024", "-ub", "1024", "-r", "3", "-o", "json"] + bargs,
            env=env, capture_output=True, text=True, check=True,
        )
        out[k] = round(float(json.loads(p.stdout)[0]["avg_ts"]), 2)
    print(f"[bench {tag}] {out}", flush=True)
    return out


def main():
    res = {
        "commit": subprocess.check_output(["git", "-C", str(REPO_ROOT / "llama.cpp"), "rev-parse", "HEAD"], text=True).strip(),
        "kill_switch": KILL,
    }
    # 1. TBO ON/OFF
    ops = ["MUL_MAT", "ARGMAX", "PAD"]
    res["tbo_on"] = run_tbo(ops, False)
    res["tbo_off"] = run_tbo(ops, True)

    # 2. Perf logger activation check (pure greedy d0 and d2)
    for dmax in [0, 2]:
        rec, _, log_txt = run_canon5(
            PROMOTED, dmax, False, f"perf_d{dmax}",
            extra_env={"GGML_VK_PERF_LOGGER": "1"},
            max_tokens=32, prompts=PROMPTS[:1],
        )
        screen_lines = [ln.strip() for ln in log_txt.splitlines() if "LMHEAD_SCREEN_ARGMAX" in ln]
        res[f"perf_on_d{dmax}"] = {"rec": rec, "screen_lines": screen_lines[:10], "count": len(screen_lines)}
        print(f"[perf ON d{dmax}] screen_lines={len(screen_lines)} {screen_lines[:2]}", flush=True)

        rec_off, _, log_off = run_canon5(
            PROMOTED, dmax, True, f"perf_off_d{dmax}",
            extra_env={"GGML_VK_PERF_LOGGER": "1"},
            max_tokens=32, prompts=PROMPTS[:1],
        )
        q5k_lines = [ln.strip() for ln in log_off.splitlines() if "MUL_MAT_VEC" in ln or ("MUL_MAT" in ln and "q5_K" in ln)]
        res[f"perf_off_d{dmax}"] = {"rec": rec_off, "sample_lines": q5k_lines[-10:]}

    # 3. Auto-bypass checks
    res["bypass"] = {
        "temp_0.7": run_bypass_test("temp07", PROMOTED, 0, {"temperature": 0.7}),
        "repeat_penalty": run_bypass_test("reppen", PROMOTED, 0, {"temperature": 0.0, "repeat_penalty": 1.15}),
        "logit_bias": run_bypass_test("bias", PROMOTED, 0, {"temperature": 0.0, "logit_bias": [[100, -10.0]]}),
        "json_object": run_bypass_test("json", PROMOTED, 0, {"temperature": 0.0, "response_format": {"type": "json_object"}}),
        "logprobs": run_bypass_test("logprobs", PROMOTED, 0, {"temperature": 0.0, "logprobs": True, "top_logprobs": 2}),
        "reasoning_budget_16": run_bypass_test(
            "rbudget16", PROMOTED, 0,
            {"temperature": 0.0},
            extra_server_args=["--reasoning-budget", "16", "--reasoning-budget-message", "Stop thinking and answer."],
        ),
    }

    # 4. Warm ABBA & 5/5 bit-exact greedy parity (stock & promoted, d0 & d2)
    parity = {}
    abba = {}
    for mname, mpath in [("stock", STOCK), ("promoted", PROMOTED)]:
        for dmax in [0, 2]:
            key = f"{mname}_d{dmax}"
            r_a1, t_a1, _ = run_canon5(mpath, dmax, True,  f"{key}_off1")
            r_b1, t_b1, _ = run_canon5(mpath, dmax, False, f"{key}_on1")
            r_b2, t_b2, _ = run_canon5(mpath, dmax, False, f"{key}_on2")
            r_a2, t_a2, _ = run_canon5(mpath, dmax, True,  f"{key}_off2")
            exact = sum(1 for pname, _ in PROMPTS if t_a1[pname] == t_b1[pname])
            mismatches = [pname for pname, _ in PROMPTS if t_a1[pname] != t_b1[pname]]
            self_b = sum(1 for pname, _ in PROMPTS if t_b1[pname] == t_b2[pname])
            self_a = sum(1 for pname, _ in PROMPTS if t_a1[pname] == t_a2[pname])
            parity[key] = {"exact_vs_off": f"{exact}/5", "mismatches": mismatches, "self_on": f"{self_b}/5", "self_off": f"{self_a}/5"}
            off_m = round((r_a1["mean_tg_tps"] + r_a2["mean_tg_tps"]) / 2.0, 2)
            on_m = round((r_b1["mean_tg_tps"] + r_b2["mean_tg_tps"]) / 2.0, 2)
            pct = round((on_m / off_m - 1.0) * 100.0, 2) if off_m else 0.0
            abba[key] = {
                "off_mean": off_m, "on_mean": on_m, "delta_pct": pct,
                "off_runs": [r_a1, r_a2], "on_runs": [r_b1, r_b2],
                "vram_delta_mib": round(r_b1["peak_vram_mib"] - r_a1["peak_vram_mib"], 1),
            }
            print(f"[SUMMARY {key}] OFF={off_m} ON={on_m} ({pct:+.2f}%) parity={exact}/5 vram_delta={abba[key]['vram_delta_mib']} MiB", flush=True)
    res["parity"] = parity
    res["abba"] = abba

    # 5. llama-bench auto-bypass sanity check
    res["bench_promoted_off"] = run_bench(PROMOTED, True, "promoted_off")
    res["bench_promoted_on"] = run_bench(PROMOTED, False, "promoted_on")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(f"WROTE {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
