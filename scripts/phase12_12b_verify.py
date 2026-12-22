#!/usr/bin/env python3
"""Verify Track 12B: KL/recall match, TBO ON/OFF, TOPK_SEL perf probe, warm ABBA."""
import json, os, re, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
TBO = str(REPO_ROOT / "build-vk/bin/test-backend-ops")
OUT_JSON = REPO_ROOT / "runs/phase12/track12b/12b_verify.json"
OP_RE = re.compile(r"^(.+?):\s+(\d+)\s+x\s+([\d.]+)\s+us\s+=\s+([\d.]+)\s+us(?:\s+\((.+)\))?\s*$")

def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000: return v
        time.sleep(0.5)
    raise AssertionError("GPU busy")

def run_kl():
    subprocess.run([
        "g++", "-O2", "-std=c++17", str(REPO_ROOT / "scripts/phase11_11a_kl_probe.cpp"),
        "-o", "/tmp/kl_probe_12b", f"-I{REPO_ROOT}/llama.cpp/include", f"-I{REPO_ROOT}/llama.cpp/ggml/include",
        f"-L{REPO_ROOT}/build-vk/bin", "-lllama", "-lggml", "-lggml-base", f"-Wl,-rpath,{REPO_ROOT}/build-vk/bin"
    ], check=True)
    wait_idle()
    subprocess.run(["/tmp/kl_probe_12b", PROMOTED, "49", "ref", "/tmp/kl12b_ref.bin", "/tmp/kl12b_toks.bin"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for lbl, extra in [("OPT_ON", {}), ("OPT_OFF", {"GGML_VK_DISABLE_LMHEAD_SCREEN_TOPK_OPT": "1"})]:
        env = os.environ.copy(); env.pop("GGML_VK_DISABLE_LMHEAD_SCREEN_TOPK_OPT", None); env.update(extra)
        subprocess.run(["/tmp/kl_probe_12b", PROMOTED, "49", "screen", f"/tmp/kl12b_{lbl}.bin", "/tmp/kl12b_toks.bin"],
                       env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p = subprocess.run(["python3", str(REPO_ROOT / "scripts/phase11_11a_kl_eval.py"), "/tmp/kl12b_ref.bin",
                        "OPT_ON", "/tmp/kl12b_OPT_ON.bin", "OPT_OFF", "/tmp/kl12b_OPT_OFF.bin"],
                       check=True, capture_output=True, text=True)
    b_on = Path("/tmp/kl12b_OPT_ON.bin").read_bytes()
    b_off = Path("/tmp/kl12b_OPT_OFF.bin").read_bytes()
    exact_bytes = (b_on == b_off)
    res = json.loads(p.stdout)
    res["opt_on_vs_off_byte_exact"] = exact_bytes
    for f in ["/tmp/kl_probe_12b", "/tmp/kl12b_ref.bin", "/tmp/kl12b_toks.bin", "/tmp/kl12b_OPT_ON.bin", "/tmp/kl12b_OPT_OFF.bin"]:
        Path(f).unlink(missing_ok=True)
    print(f"[KL] exact_bytes={exact_bytes} OPT_ON={res['OPT_ON']['top64_recall_pct']}% kl06={res['OPT_ON']['kl_mean_t06_k64']} kl07={res['OPT_ON']['kl_mean_t07_k64']}", flush=True)
    return res

def run_tbo():
    res = {}
    for lbl, extra in [("ON", {}), ("TOPK_OPT_OFF", {"GGML_VK_DISABLE_LMHEAD_SCREEN_TOPK_OPT": "1"})]:
        res[lbl] = {}
        env = os.environ.copy(); env.pop("GGML_VK_DISABLE_LMHEAD_SCREEN_TOPK_OPT", None); env.update(extra)
        for op in ("TOP_K", "ARGMAX"):
            wait_idle()
            p = subprocess.run([TBO, "test", "-b", "Vulkan1", "-o", op], env=env, capture_output=True, text=True, timeout=300)
            m = re.search(r"(\d+)/(\d+)\s+tests passed", p.stdout + "\n" + p.stderr)
            ok = (p.returncode == 0) and bool(m) and (m.group(1) == m.group(2))
            res[lbl][op] = {"ok": ok, "summary": m.group(0) if m else "no_match"}
            print(f"[TBO {lbl} {op}] {res[lbl][op]}", flush=True)
            assert ok
    return res

def parse_lmhead(log_txt):
    out = defaultdict(list)
    for raw in log_txt.splitlines():
        m = OP_RE.match(raw.strip())
        if m:
            op = m.group(1).strip()
            if "LMHEAD_SCREEN_TOPK" in op:
                out[op.split(" ", 1)[0]].append((int(m.group(2)), float(m.group(3)), float(m.group(4))))
    summary = {}
    for k, arr in out.items():
        # exclude first 2 warmup occurrences
        s = sorted(x[1] for x in (arr[2:] if len(arr) > 4 else arr))
        if s:
            summary[k] = {"n": len(s), "med_us": round(s[len(s)//2], 2), "min_us": round(s[0], 2), "max_us": round(s[-1], 2)}
    return summary

def run_srv(tag, model, dmax, extra_env, temp=0.0, perf_log=False, prompts=PROMPTS, max_tok=256):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}; env.update(extra_env)
    if perf_log: env["GGML_VK_PERF_LOGGER"] = "1"
    args = ["-m", model, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p12b_{tag}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    texts, tgs, dn, da = {}, [], 0, 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pn, msgs in prompts:
            r = srv.chat(msgs, max_tokens=max_tok, temperature=temp, seed=42, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts[pn] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
            tim = r.get("timings", {}) or {}
            tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
            dn += int(tim.get("draft_n", 0) or 0); da += int(tim.get("draft_n_accepted", 0) or 0)
    finally:
        srv.stop()
    log_txt = lp.read_text(errors="replace") if lp.exists() else ""
    perf = parse_lmhead(log_txt) if perf_log else None
    lp.unlink(missing_ok=True)
    rec = {"mean_tg_tps": round(sum(tgs)/len(tgs), 2), "acc_rate": round(da/dn, 4) if dn else None,
           "peak_vram_mib": round(srv.peak_vram_mib, 1), "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1)}
    if perf: rec["lmhead_perf"] = perf
    print(f"[{tag}] tg={rec['mean_tg_tps']} acc={rec['acc_rate']} vram={rec['peak_vram_mib']} {perf or ''}", flush=True)
    return rec, texts

def main():
    out = {"kl": run_kl(), "tbo": run_tbo()}
    out["perf_probe"] = {}
    for lbl, dmax, temp, env in [
        ("d0_sampled_off", 0, 0.6, {"GGML_VK_DISABLE_LMHEAD_SCREEN_TOPK_OPT": "1"}),
        ("d0_sampled_on",  0, 0.6, {}),
        ("d2_greedy_off",  2, 0.0, {"GGML_VK_LMHEAD_SCREEN_DRAFT_ROWS": "8192", "GGML_VK_DISABLE_LMHEAD_SCREEN_TOPK_OPT": "1"}),
        ("d2_greedy_on1024", 2, 0.0, {"GGML_VK_LMHEAD_SCREEN_DRAFT_ROWS": "1024"}),
    ]:
        out["perf_probe"][lbl], _ = run_srv(lbl, PROMOTED, dmax, env, temp=temp, perf_log=True, prompts=PROMPTS[:1], max_tok=96)

    out["abba"] = {}
    off_env = {"GGML_VK_LMHEAD_SCREEN_DRAFT_ROWS": "8192", "GGML_VK_DISABLE_LMHEAD_SCREEN_TOPK_OPT": "1"}
    on_env  = {"GGML_VK_LMHEAD_SCREEN_DRAFT_ROWS": "1024"}
    for mname, mpath in [("promoted", PROMOTED), ("stock", STOCK)]:
        for dmax, temp, lbl in [(0, 0.6, "d0_sampled"), (2, 0.0, "d2_greedy"), (2, 0.6, "d2_sampled")]:
            key = f"{mname}_{lbl}"
            r_off1, t_off1 = run_srv(f"{key}_off1", mpath, dmax, off_env, temp=temp)
            r_on1,  t_on1  = run_srv(f"{key}_on1",  mpath, dmax, on_env,  temp=temp)
            r_on2,  t_on2  = run_srv(f"{key}_on2",  mpath, dmax, on_env,  temp=temp)
            r_off2, t_off2 = run_srv(f"{key}_off2", mpath, dmax, off_env, temp=temp)
            off_m = 0.5 * (r_off1["mean_tg_tps"] + r_off2["mean_tg_tps"])
            on_m  = 0.5 * (r_on1["mean_tg_tps"] + r_on2["mean_tg_tps"])
            dp = round(100.0 * (on_m - off_m) / off_m, 2)
            par = sum(1 for p, _ in PROMPTS if t_on1[p] == t_off1[p])
            out["abba"][key] = {"off_mean": round(off_m, 2), "on_mean": round(on_m, 2), "delta_pct": dp,
                                "parity": f"{par}/5", "runs": {"off1": r_off1, "on1": r_on1, "on2": r_on2, "off2": r_off2}}
            print(f"=== {key}: OFF={off_m:.2f} ON={on_m:.2f} ({dp:+.2f}%) parity={par}/5 acc={r_off1['acc_rate']}->{r_on1['acc_rate']} ===", flush=True)

    # Compare M_draft=1024 vs 2048 on promoted d2_greedy & d2_sampled
    out["draft_m_compare"] = {}
    for m in (1024, 2048):
        for temp, lbl in [(0.0, "greedy"), (0.6, "sampled")]:
            r, _ = run_srv(f"cmp_m{m}_{lbl}", PROMOTED, 2, {"GGML_VK_LMHEAD_SCREEN_DRAFT_ROWS": str(m)}, temp=temp)
            out["draft_m_compare"][f"M{m}_{lbl}"] = r

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
