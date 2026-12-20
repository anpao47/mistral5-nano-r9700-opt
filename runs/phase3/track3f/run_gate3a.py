#!/usr/bin/env python3
"""Phase 3 Track 3F Gate 3A: llama-bench r=5, canon5 MTP, features (lookup/GBNF/Hermes), Qualify10."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt")
BIN_DIR = ROOT / "build-vk/bin"
SRV_BIN = BIN_DIR / "llama-server"
BENCH_BIN = BIN_DIR / "llama-bench"
MODEL = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
MTP = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3 = ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin"
OUT_DIR = ROOT / "runs/phase3/track3f"
DEV = Path("/sys/class/drm/card1/device")
PORT = 18080
URL = f"http://127.0.0.1:{PORT}"

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "harness"))
from phase0_gate3_mtp import PROMPTS as CANON5_PROMPTS
import phase0_qualify10 as q10


def vram_mib() -> float:
    return int((DEV / "mem_info_vram_used").read_text().strip()) / (1024 * 1024)


def swap_mib() -> float:
    d = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        d[k] = int(v.strip().split()[0])
    return (d["SwapTotal"] - d["SwapFree"]) / 1024.0


def wait_idle(limit=500.0, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if vram_mib() < limit:
            return
        time.sleep(1.0)
    raise RuntimeError(f"VRAM not idle: {vram_mib():.1f}")


def wait_health(proc, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("health timeout")


def post(path: str, body: dict, timeout=300) -> dict:
    req = urllib.request.Request(
        f"{URL}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def run_llama_bench() -> dict:
    wait_idle()
    print("=== Gate 3A-1: llama-bench (r=5, d=0 and d=8192) ===", flush=True)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(BIN_DIR)
    results = {}
    for depth in (0, 8192):
        cmd = [
            str(BENCH_BIN), "-m", MODEL, "-dev", "Vulkan1", "-ngl", "999",
            "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "1", "-b", "512", "-ub", "512",
            "-p", "512,2048", "-n", "128", "-d", str(depth), "-r", "5", "-o", "json",
        ]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        rows = json.loads(p.stdout)
        rec = {}
        for r in rows:
            if r["n_prompt"] > 0 and r["n_gen"] == 0:
                key = f"pp{r['n_prompt']}"
            elif r["n_gen"] > 0 and r["n_prompt"] == 0:
                key = f"tg{r['n_gen']}"
            else:
                key = f"p{r['n_prompt']}_n{r['n_gen']}"
            rec[key] = {"avg_ts": round(r["avg_ts"], 2), "stddev_ts": round(r["stddev_ts"], 2), "samples_ts": [round(x, 2) for x in r.get("samples_ts", [])]}
        results[f"d{depth}"] = rec
        print(f"  d={depth}: {rec}", flush=True)
    (OUT_DIR / "gate3_llama_bench.json").write_text(json.dumps(results, indent=2))
    return results


def start_srv(log_name: str, extra_args: list, extra_env: dict | None = None):
    wait_idle()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(BIN_DIR)
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = str(DVM3)
    if extra_env:
        env.update(extra_env)
    cmd = [
        str(SRV_BIN), "-m", MODEL, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "512", "-ub", "512",
        "-md", MTP, "-ngld", "999", "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
        "--host", "127.0.0.1", "--port", str(PORT),
    ] + extra_args
    lf = open(OUT_DIR / log_name, "w")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    wait_health(proc)
    return proc, lf


def stop_srv(proc, lf):
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    lf.close()
    time.sleep(2.0)


def run_canon5_and_q10_and_gbnf():
    print("\n=== Gate 3A-2: Canonical 5-prompt MTP + Qualify10 + GBNF JSON ===", flush=True)
    sw0 = swap_mib()
    proc, lf = start_srv("gate3_canon5_q10.log", [])
    peak_vram = vram_mib()
    peak_swap_d = 0.0
    try:
        # Canon5
        c5_prompts = {}
        tgs, pps = [], []
        tot_dn = tot_da = tot_pn = 0
        for pname, msgs in CANON5_PROMPTS:
            d = post("/v1/chat/completions", {
                "model": "nemochonk", "messages": msgs,
                "max_tokens": 512, "temperature": 0.0, "seed": 42, "cache_prompt": False,
            })
            tim = d.get("timings", {})
            dn = tim.get("draft_n", 0) or 0
            da = tim.get("draft_n_accepted", 0) or 0
            pn = tim.get("predicted_n", 0) or 0
            tg = float(tim.get("predicted_per_second", 0.0) or 0.0)
            pp = float(tim.get("prompt_per_second", 0.0) or 0.0)
            tot_dn += dn; tot_da += da; tot_pn += pn
            tgs.append(tg); pps.append(pp)
            c5_prompts[pname] = {
                "prompt_n": tim.get("prompt_n"), "pp_tps": round(pp, 2),
                "pred_n": pn, "tg_tps": round(tg, 2),
                "draft_n": dn, "draft_accepted": da,
                "acc_rate": round(da / dn, 4) if dn else 0.0,
            }
            peak_vram = max(peak_vram, vram_mib())
            peak_swap_d = max(peak_swap_d, swap_mib() - sw0)
            print(f"  canon5 {pname.ljust(15)}: tg={tg:6.2f} pp={pp:7.1f} pred={pn} acc={da}/{dn}", flush=True)
        c5 = {
            "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
            "mean_pp_tps": round(sum(pps) / len(pps), 2),
            "total_pred_n": tot_pn, "total_draft_n": tot_dn, "total_draft_accepted": tot_da,
            "overall_acc_rate": round(tot_da / tot_dn, 4) if tot_dn else 0.0,
            "peak_vram_mib": round(peak_vram, 1),
            "peak_swap_delta_mib": round(peak_swap_d, 1),
            "prompts": c5_prompts,
        }
        print(f"  CANON5 MEAN: {c5['mean_tg_tps']} t/s (acc={c5['overall_acc_rate']:.3f}, vram={c5['peak_vram_mib']} MiB)", flush=True)
        (OUT_DIR / "gate3_canon5_mtp.json").write_text(json.dumps(c5, indent=2))

        # Qualify10
        print("\n=== Gate 3A-3: Qualify10 ===", flush=True)
        q_res = []
        q_tgs = []
        for task in q10.TASKS:
            d = post("/v1/chat/completions", {
                "model": "nemochonk",
                "messages": task["messages"],
                "max_tokens": task.get("max_tokens", 1536),
                "temperature": 0.0, "seed": 42, "cache_prompt": False,
            })
            msg = d["choices"][0]["message"]
            content = msg.get("content") or ""
            tim = d.get("timings", {})
            tg = float(tim.get("predicted_per_second", 0.0) or 0.0)
            try:
                ok, detail = task["check"](content)
            except Exception as e:
                ok, detail = False, f"checker_exc:{type(e).__name__}:{e}"
            q_tgs.append(tg)
            peak_vram = max(peak_vram, vram_mib())
            peak_swap_d = max(peak_swap_d, swap_mib() - sw0)
            q_res.append({
                "id": task["id"], "ok": bool(ok), "detail": str(detail),
                "pred_n": tim.get("predicted_n", 0), "tg_tps": round(tg, 2),
                "finish_reason": d["choices"][0].get("finish_reason"),
            })
            print(f"  q10 {task['id'].ljust(22)} {'PASS' if ok else 'FAIL'} tg={tg:6.2f} pred={tim.get('predicted_n', 0)} detail={str(detail)[:40]}", flush=True)
        q_out = {
            "passed": sum(1 for r in q_res if r["ok"]),
            "total": len(q_res),
            "mean_tg_tps": round(sum(q_tgs) / len(q_tgs), 2),
            "peak_tg_tps": round(max(q_tgs), 2),
            "peak_vram_mib": round(peak_vram, 1),
            "peak_swap_delta_mib": round(peak_swap_d, 1),
            "tasks": q_res,
        }
        print(f"  Q10 SUMMARY: {q_out['passed']}/{q_out['total']} mean={q_out['mean_tg_tps']} peak={q_out['peak_tg_tps']} t/s", flush=True)
        (OUT_DIR / "gate3_qualify10.json").write_text(json.dumps(q_out, indent=2))

        # GBNF JSON (exact from verify_2d2.py)
        GBNF = r"""
root   ::= "{" ws "\"items\":" ws "[" ws item ("," ws item)* ws "]" ws "," ws "\"summary\":" ws string ws "}" ws
item   ::= "{" ws "\"id\":" ws number "," ws "\"name\":" ws string "," ws "\"category\":" ws category "," ws "\"latency_ms\":" ws number "," ws "\"healthy\":" ws boolean "," ws "\"notes\":" ws string ws "}"
category ::= "\"compute\"" | "\"memory\"" | "\"storage\"" | "\"network\""
boolean ::= "true" | "false"
string ::= "\"" ([^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4}))* "\""
number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)?
ws ::= | " " | "\n" [ \t]{0,20}
"""
        SCHEMA = {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array", "minItems": 5, "maxItems": 5,
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "integer"}, "name": {"type": "string"},
                            "category": {"type": "string", "enum": ["compute", "memory", "storage", "network"]},
                            "latency_ms": {"type": "number"}, "healthy": {"type": "boolean"},
                            "notes": {"type": "string"},
                        },
                        "required": ["id", "name", "category", "latency_ms", "healthy", "notes"],
                        "additionalProperties": False,
                    },
                },
                "summary": {"type": "string"},
            },
            "required": ["items", "summary"], "additionalProperties": False,
        }
        gbnf_res = {}
        for gname, temp in (("gbnf_greedy", 0.0), ("gbnf_prob", 0.7)):
            body = {
                "prompt": "Return a JSON telemetry report with exactly 8 distinct GPU cluster nodes covering compute, memory, storage, and network categories, realistic latency_ms, healthy booleans, short notes, and a summary:\n",
                "grammar": GBNF, "n_predict": 1024, "temperature": temp, "seed": 42, "cache_prompt": False,
            }
            if temp > 0:
                body.update({"top_p": 0.95, "top_k": 40, "min_p": 0.005})
            d = post("/completion", body)
            txt = d.get("content", "")
            tim = d.get("timings", {})
            try:
                obj = json.loads(txt)
                ok = isinstance(obj.get("items"), list) and len(obj["items"]) > 0 and "summary" in obj
            except Exception:
                ok = False
            gbnf_res[gname] = {"parsed_ok": ok, "pred_n": tim.get("predicted_n"), "tg_tps": round(tim.get("predicted_per_second", 0.0) or 0.0, 2)}
            print(f"  {gname}: ok={ok} tg={gbnf_res[gname]['tg_tps']} pred={gbnf_res[gname]['pred_n']}", flush=True)
        d_sc = post("/v1/chat/completions", {
            "model": "nemochonk",
            "messages": [{"role": "user", "content": "Output a concise JSON telemetry report with exactly 5 distinct GPU cluster nodes covering compute, memory, storage, and network categories with realistic latency_ms and very short notes."}],
            "temperature": 0.0, "seed": 42, "max_tokens": 2048,
            "response_format": {"type": "json_schema", "json_schema": {"name": "telemetry_report", "strict": True, "schema": SCHEMA}},
        })
        sc_txt = d_sc["choices"][0]["message"].get("content") or ""
        sc_tim = d_sc.get("timings", {})
        try:
            obj = json.loads(sc_txt)
            sc_ok = isinstance(obj.get("items"), list) and len(obj["items"]) == 5 and "summary" in obj
        except Exception:
            sc_ok = False
        gbnf_res["chat_schema_greedy"] = {"parsed_ok": sc_ok, "pred_n": sc_tim.get("predicted_n"), "tg_tps": round(sc_tim.get("predicted_per_second", 0.0) or 0.0, 2)}
        print(f"  chat_schema_greedy: ok={sc_ok} tg={gbnf_res['chat_schema_greedy']['tg_tps']} pred={gbnf_res['chat_schema_greedy']['pred_n']}", flush=True)
    finally:
        stop_srv(proc, lf)
    return gbnf_res


def run_prompt_lookup() -> dict:
    print("\n=== Gate 3A-4: Prompt-lookup LedgerAccount code edit ===", flush=True)
    # Use the exact 40-line LedgerAccount snippet from verify_2d1 or run_soak_60m
    ns = {}
    src = (ROOT / "runs/phase2/track2d/verify_2d1.py").read_text() if (ROOT / "runs/phase2/track2d/verify_2d1.py").exists() else ""
    code_prompt = None
    if src and "CODE" in src:
        # Grab literal block via simple exec-free check or invoke verify script logic
        pass
    # Fallback: read the exact code_edit prompt from track2e if present
    proc, lf = start_srv("gate3_lookup.log", ["--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "14"])
    try:
        CODE_BASE = """class LedgerAccount:
    def __init__(self, account_id: str, owner: str, balance_cents: int = 0, currency: str = "USD"):
        self.account_id = account_id
        self.owner = owner
        self.balance_cents = balance_cents
        self.currency = currency
        self.entries = []
        self.frozen = False

    def deposit(self, amount_cents: int, memo: str = "") -> int:
        if self.frozen:
            raise RuntimeError("account is frozen")
        if amount_cents <= 0:
            raise ValueError("amount_cents must be positive")
        self.balance_cents += amount_cents
        self.entries.append(("deposit", amount_cents, memo))
        return self.balance_cents

    def withdraw(self, amount_cents: int, memo: str = "") -> int:
        if self.frozen:
            raise RuntimeError("account is frozen")
        if amount_cents <= 0:
            raise ValueError("amount_cents must be positive")
        if amount_cents > self.balance_cents:
            raise ValueError("insufficient funds")
        self.balance_cents -= amount_cents
        self.entries.append(("withdraw", -amount_cents, memo))
        return self.balance_cents

    def transfer_to(self, other: "LedgerAccount", amount_cents: int, memo: str = "") -> tuple[int, int]:
        if self.currency != other.currency:
            raise ValueError("currency mismatch")
        self.withdraw(amount_cents, memo=memo)
        other.deposit(amount_cents, memo=memo)
        return self.balance_cents, other.balance_cents

    def statement(self) -> dict:
        return {
            "account_id": self.account_id,
            "owner": self.owner,
            "balance_cents": self.balance_cents,
            "currency": self.currency,
            "entries": list(self.entries),
            "frozen": self.frozen,
        }
"""
        d = post("/v1/chat/completions", {
            "model": "nemochonk",
            "messages": [{"role": "user", "content": f"Reproduce this exact Python class verbatim, only adding a `freeze(self) -> None` method that sets `self.frozen = True` at the end. Output only a python code block.\n```python\n{CODE_BASE}```"}],
            "max_tokens": 1024, "temperature": 0.0, "seed": 42, "cache_prompt": False,
        })
        tim = d.get("timings", {})
        txt = d["choices"][0]["message"].get("content") or ""
        prefix_exact = CODE_BASE.strip() in txt
        res = {
            "prefix_exact_in_output": prefix_exact,
            "has_freeze": "def freeze(self)" in txt,
            "pred_n": tim.get("predicted_n"),
            "tg_tps": round(tim.get("predicted_per_second", 0.0) or 0.0, 2),
            "draft_n": tim.get("draft_n"),
            "draft_accepted": tim.get("draft_n_accepted"),
            "vram_mib": round(vram_mib(), 1),
        }
        print(f"  lookup: exact={prefix_exact} has_freeze={res['has_freeze']} tg={res['tg_tps']} acc={res['draft_accepted']}/{res['draft_n']}", flush=True)
        return res
    finally:
        stop_srv(proc, lf)


def run_hermes_anchor() -> dict:
    print("\n=== Gate 3A-5: Hermes >=4K prefix anchor ===", flush=True)
    # Extract STATIC_PREFIX, TAIL_A, TAIL_B from verify_2d3.py
    src = (ROOT / "runs/phase2/track2d/verify_2d3.py").read_text()
    # Grab everything before "def wait_health"
    head = src.split("def wait_health")[0]
    ns = {}
    exec(head, ns)
    STATIC_PREFIX, TAIL_A, TAIL_B = ns["STATIC_PREFIX"], ns["TAIL_A"], ns["TAIL_B"]

    def chat(messages, max_tokens=96):
        d = post("/v1/chat/completions", {
            "model": "nemochonk", "messages": messages,
            "temperature": 0.0, "seed": 42, "max_tokens": max_tokens, "cache_prompt": True,
        })
        tim = d.get("timings", {})
        return {
            "cache_n": tim.get("cache_n", 0), "prompt_n": tim.get("prompt_n", 0),
            "prompt_ms": round(tim.get("prompt_ms", 0.0), 1),
            "prompt_tps": round(tim.get("prompt_per_second", 0.0), 1),
            "pred_n": tim.get("predicted_n", 0),
            "tg_tps": round(tim.get("predicted_per_second", 0.0), 2),
        }

    out = {}
    for arm, val in (("anchor_off", "0"), ("anchor_on", "1")):
        proc, lf = start_srv(f"gate3_hermes_{arm}.log", ["--cache-reuse", "0"], {"LLAMA_SERVER_FAST_CHECKPOINT": val})
        try:
            t1 = chat([{"role": "system", "content": STATIC_PREFIX + TAIL_A}, {"role": "user", "content": "Acknowledge readiness in one short sentence mentioning Hermes."}])
            t2 = chat([{"role": "system", "content": STATIC_PREFIX + TAIL_B}, {"role": "user", "content": "List the tool name for index 07 in one short sentence."}])
            t3 = chat([{"role": "system", "content": STATIC_PREFIX + TAIL_B}, {"role": "user", "content": "List the tool name for index 07 in one short sentence."}, {"role": "assistant", "content": "The tool name for index 07 is sys_tool_07."}, {"role": "user", "content": "And what is the default timeout_s? Reply concisely."}])
            out[arm] = {"turn1_cold": t1, "turn2_tail_mutated": t2, "turn3_followup": t3}
            print(f"  {arm}: t1_pm={t1['prompt_ms']}ms t2_cache={t2['cache_n']}/{t2['cache_n']+t2['prompt_n']} t2_pm={t2['prompt_ms']}ms t3_pm={t3['prompt_ms']}ms", flush=True)
        finally:
            stop_srv(proc, lf)
    return out


def main():
    run_llama_bench()
    gbnf = run_canon5_and_q10_and_gbnf()
    lookup = run_prompt_lookup()
    hermes = run_hermes_anchor()
    feats = {"gbnf_gpu_grammar": gbnf, "prompt_lookup_code_edit": lookup, "hermes_4k_anchor": hermes}
    (OUT_DIR / "gate3_features.json").write_text(json.dumps(feats, indent=2))
    print("\nGate 3A COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
