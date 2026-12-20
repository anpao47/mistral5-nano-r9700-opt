import json, os, subprocess, time, urllib.request

ROOT = "/home/<user>/Projects/mistral5-nano-r9700-opt"
BIN = f"{ROOT}/build-vk/bin/llama-server"
MODEL = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
MTP = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3 = f"{ROOT}/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin"
PORT = 18080
URL = f"http://127.0.0.1:{PORT}"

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
            "type": "array",
            "minItems": 5,
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "name": {"type": "string"},
                    "category": {"type": "string", "enum": ["compute", "memory", "storage", "network"]},
                    "latency_ms": {"type": "number"},
                    "healthy": {"type": "boolean"},
                    "notes": {"type": "string"},
                },
                "required": ["id", "name", "category", "latency_ms", "healthy", "notes"],
                "additionalProperties": False,
            },
        },
        "summary": {"type": "string"},
    },
    "required": ["items", "summary"],
    "additionalProperties": False,
}

def wait_health(proc, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("server did not become healthy")

def post_json(path, body, timeout=300):
    req = urllib.request.Request(
        f"{URL}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    return data, round(time.time() - t0, 3)

def check_json(text, expected_items=None):
    try:
        obj = json.loads(text)
        items = obj.get("items", [])
        ok = isinstance(items, list) and "summary" in obj and len(items) > 0
        if expected_items is not None:
            ok = ok and len(items) == expected_items
        return ok, len(items)
    except Exception:
        return False, 0

def run_completion(name, prompt, temp=0.0, seed=42, max_tokens=1024):
    body = {
        "prompt": prompt,
        "grammar": GBNF,
        "n_predict": max_tokens,
        "temperature": temp,
        "seed": seed,
        "cache_prompt": False,
    }
    if temp > 0:
        body.update({"top_p": 0.95, "top_k": 40, "min_p": 0.005})
    data, dt = post_json("/completion", body)
    content = data.get("content", "")
    tim = data.get("timings", {})
    ok, n_items = check_json(content)
    return {
        "case": name,
        "endpoint": "/completion",
        "content": content,
        "reasoning_content": "",
        "parsed_ok": ok,
        "n_items": n_items,
        "finish_reason": "stop" if data.get("stopped_eos") or data.get("stop_type") == "eos" else str(data.get("stop_type")),
        "predicted_n": tim.get("predicted_n"),
        "predicted_per_second": tim.get("predicted_per_second"),
        "draft_n": tim.get("draft_n"),
        "draft_n_accepted": tim.get("draft_n_accepted"),
        "wall_s": dt,
    }

def run_chat(name, prompt, temp=0.0, seed=42, max_tokens=2048):
    body = {
        "model": "nemochonk",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "seed": seed,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "telemetry_report", "strict": True, "schema": SCHEMA},
        },
    }
    if temp > 0:
        body.update({"top_p": 0.95, "top_k": 40})
    data, dt = post_json("/v1/chat/completions", body)
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    tim = data.get("timings", {})
    ok, n_items = check_json(content, expected_items=5)
    return {
        "case": name,
        "endpoint": "/v1/chat/completions",
        "content": content,
        "reasoning_content": reasoning,
        "parsed_ok": ok,
        "n_items": n_items,
        "finish_reason": data["choices"][0].get("finish_reason"),
        "predicted_n": tim.get("predicted_n"),
        "predicted_per_second": tim.get("predicted_per_second"),
        "draft_n": tim.get("draft_n"),
        "draft_n_accepted": tim.get("draft_n_accepted"),
        "wall_s": dt,
    }

def vram_mib():
    with open("/sys/class/drm/card1/device/mem_info_vram_used") as f:
        return round(int(f.read().strip()) / (1024 * 1024), 1)

def swap_used_mib():
    with open("/proc/meminfo") as f:
        d = {}
        for line in f:
            k, v = line.split(":", 1)
            d[k] = int(v.strip().split()[0])
    return round((d["SwapTotal"] - d["SwapFree"]) / 1024, 1)

def run_arm(name, extra_args):
    assert vram_mib() < 500, f"VRAM not idle: {vram_mib()}"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{ROOT}/build-vk/bin"
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = DVM3
    log_path = f"{ROOT}/runs/phase2/track2d/2d2_{name}.log"
    cmd = [
        BIN, "-m", MODEL,
        "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "512", "-ub", "512",
        "-md", MTP, "-ngld", "999", "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--host", "127.0.0.1", "--port", str(PORT),
        "-np", "1",
    ] + extra_args
    sw0 = swap_used_mib()
    with open(log_path, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            wait_health(p)
            peak_vram = vram_mib()
            results = [
                run_completion("gbnf_greedy", "Return a JSON telemetry report with exactly 8 distinct GPU cluster nodes covering compute, memory, storage, and network categories, realistic latency_ms, healthy booleans, short notes, and a summary:\n", temp=0.0, seed=42, max_tokens=1024),
                run_completion("gbnf_prob", "Return a JSON telemetry report with exactly 8 distinct GPU cluster nodes covering compute, memory, storage, and network categories, realistic latency_ms, healthy booleans, short notes, and a summary:\n", temp=0.7, seed=42, max_tokens=1024),
                run_chat("chat_schema_greedy", "Output a concise JSON telemetry report with exactly 5 distinct GPU cluster nodes covering compute, memory, storage, and network categories with realistic latency_ms and very short notes.", temp=0.0, seed=42, max_tokens=2048),
            ]
            peak_vram = max(peak_vram, vram_mib())
            return {
                "arm": name,
                "extra_args": extra_args,
                "peak_vram_mib": peak_vram,
                "swap_delta_mib": round(swap_used_mib() - sw0, 1),
                "results": results,
            }
        finally:
            p.terminate()
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            time.sleep(2)

off = run_arm("bs_off", [])
on = run_arm("bs_on", ["--backend-sampling"])

comparisons = []
for a, b in zip(off["results"], on["results"]):
    exact_c = (a["content"] == b["content"])
    exact_r = (a["reasoning_content"] == b["reasoning_content"])
    tp_a = a["predicted_per_second"] or 0
    tp_b = b["predicted_per_second"] or 0
    delta_pct = round((tp_b - tp_a) / tp_a * 100.0, 2) if tp_a else 0.0
    comparisons.append({
        "case": a["case"],
        "endpoint": a["endpoint"],
        "exact_content": exact_c,
        "exact_reasoning": exact_r,
        "finish_off": a["finish_reason"],
        "finish_on": b["finish_reason"],
        "valid_json_off": a["parsed_ok"],
        "valid_json_on": b["parsed_ok"],
        "n_items_off": a["n_items"],
        "n_items_on": b["n_items"],
        "tps_off": round(tp_a, 2),
        "tps_on": round(tp_b, 2),
        "delta_pct": delta_pct,
        "n_off": a["predicted_n"],
        "n_on": b["predicted_n"],
        "acc_off": round((a["draft_n_accepted"] or 0) / max(1, a["draft_n"] or 0), 4),
        "acc_on": round((b["draft_n_accepted"] or 0) / max(1, b["draft_n"] or 0), 4),
    })

out = {"off": off, "on": on, "comparisons": comparisons}
out_path = f"{ROOT}/runs/phase2/track2d/2d2_grammar_sampling.json"
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(comparisons, indent=2))
print("VRAM off=", off["peak_vram_mib"], "MiB, on=", on["peak_vram_mib"], "MiB")
print("swap_d off=", off["swap_delta_mib"], "on=", on["swap_delta_mib"])
