import json, os, subprocess, time, urllib.request

ROOT = "/home/<user>/Projects/mistral5-nano-r9700-opt"
BIN = f"{ROOT}/build-vk/bin/llama-server"
MODEL = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
MTP = "/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DVM3 = f"{ROOT}/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin"
PORT = 18080
URL = f"http://127.0.0.1:{PORT}"

def make_static_prefix():
    blocks = []
    blocks.append("You are Hermes, an autonomous systems engineering assistant. Follow every tool schema and operational invariant strictly.\n")
    for i in range(80):
        blocks.append(
            f"Tool spec {i:02d} (`sys_tool_{i:02d}`): Execute deterministic inspection task #{i} on cluster node group {i % 8}. "
            f"Parameters: target (string, required), timeout_s (integer, default 30), dry_run (boolean, default true). "
            f"Returns structured JSON containing status, elapsed_ms, checksum, and diagnostics array.\n"
        )
    return "".join(blocks)

STATIC_PREFIX = make_static_prefix()
TAIL_A = "\n[RUNTIME_CONTEXT] session_id=sess-001 timestamp=2026-12-19T20:00:00Z active_node=disiri mem_note=initial-boot load_avg=0.42"
TAIL_B = "\n[RUNTIME_CONTEXT] session_id=sess-001 timestamp=2026-12-19T20:04:17Z active_node=disiri mem_note=mutated-after-tool-call load_avg=1.18"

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

def chat(messages, max_tokens=128):
    body = {
        "model": "nemochonk",
        "messages": messages,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "cache_prompt": True,
    }
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode())
    dt = time.time() - t0
    tim = data.get("timings", {})
    msg = data["choices"][0]["message"]
    return {
        "cache_n": tim.get("cache_n", 0),
        "prompt_n": tim.get("prompt_n", 0),
        "prompt_ms": round(tim.get("prompt_ms", 0.0), 1),
        "prompt_tps": round(tim.get("prompt_per_second", 0.0), 1),
        "predicted_n": tim.get("predicted_n", 0),
        "predicted_tps": round(tim.get("predicted_per_second", 0.0), 2),
        "wall_s": round(dt, 3),
        "content_head": (msg.get("content") or msg.get("reasoning_content") or "")[:120],
        "finish_reason": data["choices"][0].get("finish_reason"),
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

def run_arm(name, fast_ckpt_env):
    assert vram_mib() < 500, f"VRAM not idle: {vram_mib()}"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{ROOT}/build-vk/bin"
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = DVM3
    env["LLAMA_SERVER_FAST_CHECKPOINT"] = fast_ckpt_env
    log_path = f"{ROOT}/runs/phase2/track2d/2d3_{name}.log"
    cmd = [
        BIN, "-m", MODEL,
        "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "512", "-ub", "512",
        "-md", MTP, "-ngld", "999", "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling", "--cache-reuse", "0",
        "--host", "127.0.0.1", "--port", str(PORT),
        "-np", "1",
    ]
    sw0 = swap_used_mib()
    with open(log_path, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            wait_health(p)
            peak_vram = vram_mib()
            t1 = chat([
                {"role": "system", "content": STATIC_PREFIX + TAIL_A},
                {"role": "user", "content": "Acknowledge readiness in one short sentence mentioning Hermes."},
            ], max_tokens=96)
            peak_vram = max(peak_vram, vram_mib())
            # Turn 2: SAME ~4.5K static prefix + MUTATED tail in system prompt
            t2 = chat([
                {"role": "system", "content": STATIC_PREFIX + TAIL_B},
                {"role": "user", "content": "List the tool name for index 07 in one short sentence."},
            ], max_tokens=96)
            peak_vram = max(peak_vram, vram_mib())
            # Turn 3: follow-up on same mutated prefix
            t3 = chat([
                {"role": "system", "content": STATIC_PREFIX + TAIL_B},
                {"role": "user", "content": "List the tool name for index 07 in one short sentence."},
                {"role": "assistant", "content": "The tool name for index 07 is sys_tool_07."},
                {"role": "user", "content": "And what is the default timeout_s? Reply concisely."},
            ], max_tokens=96)
            peak_vram = max(peak_vram, vram_mib())
            return {
                "arm": name,
                "fast_ckpt_env": fast_ckpt_env,
                "peak_vram_mib": peak_vram,
                "swap_delta_mib": round(swap_used_mib() - sw0, 1),
                "turn1_cold": t1,
                "turn2_tail_mutated": t2,
                "turn3_followup": t3,
            }
        finally:
            p.terminate()
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            time.sleep(2)

# Run OFF (baseline) vs ON (0038 Hermes >=4K anchor)
off = run_arm("anchor_off", "0")
on = run_arm("anchor_on", "1")
out = {"static_prefix_chars": len(STATIC_PREFIX), "off": off, "on": on}
out_path = f"{ROOT}/runs/phase2/track2d/2d3_hermes_anchor.json"
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
