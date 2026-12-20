#!/usr/bin/env python3
"""Track 4C: upstream origin/master ARGMAX(K=262144) kernel & live pure-greedy ABBA."""
import json, os, signal, subprocess, time, urllib.request
from pathlib import Path

BIN_DIR = "/tmp/upstream_pr_verify/build-vk/bin"
EXE = f"{BIN_DIR}/llama-server"
MODEL = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
OUT = Path("/home/<user>/Projects/mistral5-nano-r9700-opt/runs/phase4/track4c")
OUT.mkdir(parents=True, exist_ok=True)
PROMPT = [{"role": "user", "content": "Write a detailed Python class implementing an LRU cache with O(1) get and put using a doubly linked list and dictionary, plus unit tests."}]

def run_srv(tag, disable=False, perf_log=False, max_tokens=256):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = BIN_DIR
    if disable:
        env["GGML_VK_DISABLE_ARGMAX_MP"] = "1"
    if perf_log:
        env["GGML_VK_PERF_LOGGER"] = "1"
    log_p = OUT / f"up_greedy_{tag}.log"
    cmd = [
        EXE, "-m", MODEL, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999",
        "-c", "4096", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "-fa", "on", "-b", "512", "-ub", "512",
        "--backend-sampling", "--top-k", "0", "--top-p", "1.0", "--min-p", "0.0",
        "--temp", "0.0", "--jinja", "--host", "127.0.0.1", "--port", "18080",
    ]
    lf = open(log_p, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 180:
            if proc.poll() is not None:
                raise RuntimeError(f"exited rc={proc.returncode}:\n{log_p.read_text()[-1500:]}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(0.5)
        def chat(msgs, mt):
            body = {
                "messages": msgs, "max_tokens": mt, "temperature": 0.0,
                "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "stream": False,
                "samplers": ["greedy"],
            }
            req = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=240) as r:
                return json.loads(r.read().decode())
        chat([{"role": "user", "content": "Say OK."}], 16)
        res = chat(PROMPT, max_tokens)
        tim = res.get("timings", {})
        txt = (res["choices"][0]["message"].get("reasoning_content") or "") + (res["choices"][0]["message"].get("content") or "")
        rec = {
            "tag": tag, "disable": disable,
            "pred_n": tim.get("predicted_n"),
            "tg_tps": round(float(tim.get("predicted_per_second", 0.0)), 2),
            "pp_tps": round(float(tim.get("prompt_per_second", 0.0)), 2),
            "text_len": len(txt),
        }
        return rec, txt, log_p.read_text(errors="replace")
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        lf.close()
        time.sleep(1.5)

print("=== Upstream-master pure-greedy ARGMAX(K=262144) kernel timing ===", flush=True)
kern = {}
for tag, dis in [("perf_OFF", True), ("perf_ON", False)]:
    rec, txt, ltxt = run_srv(tag, disable=dis, perf_log=True, max_tokens=24)
    matches = [ln.strip() for ln in ltxt.splitlines() if "ARGMAX" in ln]
    tg_v = rec["tg_tps"]
    print(f"  [{tag}] tg={tg_v} ARGMAX lines (last 6):", matches[-6:], flush=True)
    kern[tag] = matches[-6:]

print("=== Upstream-master uninstrumented ABBA (pure greedy, --backend-sampling) ===", flush=True)
abba = {}
texts = {}
for tag, dis in [("A1_OFF", True), ("B1_ON", False), ("B2_ON", False), ("A2_OFF", True)]:
    rec, txt, _ = run_srv(tag, disable=dis, perf_log=False, max_tokens=256)
    abba[tag] = rec
    texts[tag] = txt
    tg_v = rec["tg_tps"]; pp_v = rec["pp_tps"]; pn_v = rec["pred_n"]; tl_v = rec["text_len"]
    print(f"  [{tag}] pred_n={pn_v} tg={tg_v:.2f} t/s pp={pp_v:.2f} len={tl_v}", flush=True)

off_m = round((abba["A1_OFF"]["tg_tps"] + abba["A2_OFF"]["tg_tps"]) / 2.0, 2)
on_m  = round((abba["B1_ON"]["tg_tps"]  + abba["B2_ON"]["tg_tps"])  / 2.0, 2)
exact = (texts["A1_OFF"] == texts["B1_ON"] and texts["A1_OFF"] == texts["B2_ON"] and texts["A1_OFF"] == texts["A2_OFF"])
summary = {
    "upstream_master_sha": "18e1bd7e513971330432b4d0f5b217cf5237dbc1",
    "pr_commit_sha": "0324c59a2",
    "model": "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS (262K vocab, pure greedy K=262144)",
    "kernel_argmax_lines": kern,
    "abba_off_mean_tg_tps": off_m,
    "abba_on_mean_tg_tps": on_m,
    "abba_delta_tps": round(on_m - off_m, 2),
    "abba_delta_pct": round(100.0 * (on_m - off_m) / off_m, 2) if off_m else 0.0,
    "greedy_parity_exact": exact,
    "runs": abba,
}
(OUT / "upstream_master_abba.json").write_text(json.dumps(summary, indent=2) + "\n")
print("SUMMARY:", json.dumps(summary, indent=2), flush=True)
