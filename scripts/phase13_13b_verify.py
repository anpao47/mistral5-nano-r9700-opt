#!/usr/bin/env python3
"""Verify Track 13B: Fused FP32 MoE Router + TOPK_MOE_SIGMOID_NORM_BIAS."""
import json, os, re, subprocess, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
TBO = str(REPO_ROOT / "build-vk/bin/test-backend-ops")
OUT_JSON = REPO_ROOT / "runs/phase13/track13b/13b_verify.json"
OP_RE = re.compile(r"^(.+?):\s+(\d+)\s+x\s+([\d.]+)\s+us\s+=\s+([\d.]+)\s+us(?:\s+\((.+)\))?\s*$")

def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000: return v
        time.sleep(0.5)
    raise AssertionError("GPU busy")

def swap_used_mib():
    tot = free = 0
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("SwapTotal:"): tot = int(ln.split()[1])
        elif ln.startswith("SwapFree:"): free = int(ln.split()[1])
    return round((tot - free) / 1024.0, 1)

def run_tbo():
    res = {}
    for lbl, extra in [("ON", {}), ("OFF", {"GGML_VK_DISABLE_ROUTER_TOPK_FUSE": "1"})]:
        env = os.environ.copy()
        env.pop("GGML_VK_DISABLE_ROUTER_TOPK_FUSE", None)
        env.update(extra)
        res[lbl] = {}
        for op in ("MUL_MAT", "SIGMOID", "ARGSORT", "TOP_K"):
            wait_idle()
            p = subprocess.run([TBO, "test", "-b", "Vulkan1", "-o", op], env=env, capture_output=True, text=True, timeout=600)
            m = re.search(r"(\d+)/(\d+)\s+tests passed", p.stdout + "\n" + p.stderr)
            ok = (p.returncode == 0) and bool(m) and (m.group(1) == m.group(2))
            res[lbl][op] = {"ok": ok, "summary": m.group(0) if m else "no_match", "rc": p.returncode}
            print(f"[TBO] {lbl} {op}: {res[lbl][op]}", flush=True)
    return res

def parse_blocks(log_text):
    blocks, cur = [], None
    for raw in log_text.splitlines():
        ln = raw.strip()
        if ln == "Vulkan Timings:":
            if cur is not None: blocks.append(cur)
            cur = {"ops": [], "total_us": 0.0}
            continue
        if cur is None: continue
        if ln.startswith("Total time:"):
            m = re.search(r"([\d.]+)\s*us", ln)
            if m: cur["total_us"] = float(m.group(1))
            blocks.append(cur); cur = None; continue
        m = OP_RE.match(ln)
        if m:
            cur["ops"].append((m.group(1).strip(), int(m.group(2)), float(m.group(3)), float(m.group(4))))
    if cur is not None and cur["ops"]: blocks.append(cur)
    return blocks

def profile_router(label, dmax, extra_env):
    wait_idle()
    env = {"GGML_VK_PERF_LOGGER": "1", "LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    env.update(extra_env)
    args = ["-m", PROMOTED, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p13_13b_prof_{label}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        srv.chat(PROMPTS[0][1], max_tokens=128, temperature=0.0, seed=42, timeout_s=240)
    finally:
        srv.stop()
    txt = lp.read_text(errors="replace"); lp.unlink(missing_ok=True)
    blocks = parse_blocks(txt)
    if dmax == 0:
        steady = [b for b in blocks if sum(c for n, c, _, _ in b["ops"] if "GDN_PAD_FUSED" in n or "GATED_DELTA_NET" in n) >= 20 and b["total_us"] < 30000]
    else:
        steady = [b for b in blocks if any("n=3" in n and "k=3072" in n for n, _, _, _ in b["ops"]) and sum(c for n, c, _, _ in b["ops"] if "GDN_PAD_FUSED" in n or "GATED_DELTA_NET" in n) >= 20 and b["total_us"] < 35000]
    n = len(steady)
    tot = sum(b["total_us"] for b in steady) / max(n, 1)
    r_ops = defaultdict(lambda: [0, 0.0])
    for b in steady:
        for nm, c, _, u in b["ops"]:
            if "ROUTER_TOPK_MOE" in nm or "TOPK_MOE_SIGMOID_NORM_BIAS" in nm or ("f32 m=512" in nm and "k=3072" in nm):
                r_ops[nm][0] += c; r_ops[nm][1] += u
    r_out = {k: {"cnt": round(c/max(n,1), 2), "us": round(u/max(n,1), 2)} for k, (c, u) in sorted(r_ops.items(), key=lambda kv: -kv[1][1])}
    out = {"n_blocks": n, "mean_step_us": round(tot, 2), "router_topk_total_us": round(sum(v["us"] for v in r_out.values()), 2), "ops": r_out}
    print(f"[PROF] {label}: n={n} step={out['mean_step_us']}us rt={out['router_topk_total_us']}us ops={list(r_out.items())}", flush=True)
    return out

def run_canon5(model_path, dmax, temp, extra_env, tag):
    wait_idle()
    sw0 = swap_used_mib()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    env.update(extra_env)
    args = ["-m", model_path, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p13_13b_{tag}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    texts, tps_list, n_acc, n_draft = [], [], 0, 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for name, msgs in PROMPTS:
            r = srv.chat(msgs, max_tokens=256, temperature=temp, seed=42, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts.append((msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or ""))
            tim = r.get("timings", {}) or {}
            tps_list.append(float(tim.get("predicted_per_second", 0.0)))
            n_acc += int(tim.get("draft_n_accepted", 0) or 0)
            n_draft += int(tim.get("draft_n", 0) or 0)
    finally:
        srv.stop()
        lp.unlink(missing_ok=True)
    sw_d = round(max(0.0, swap_used_mib() - sw0), 1)
    return {"mean_tps": round(sum(tps_list)/len(tps_list), 2), "acc": round(n_acc/n_draft, 4) if n_draft else None, "swap_delta_mib": sw_d, "texts": texts}

def run_np2_parity(extra_env, tag):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    env.update(extra_env)
    args = ["-m", PROMOTED, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "2",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling",
            "-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p13_13b_np2_{tag}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=8, temperature=0.0, seed=42, timeout_s=120)
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(srv.chat, PROMPTS[i][1], max_tokens=128, temperature=0.0, seed=42, timeout_s=240) for i in (0, 1)]
            outs = [f.result() for f in futs]
    finally:
        srv.stop(); lp.unlink(missing_ok=True)
    return [((r["choices"][0]["message"].get("reasoning_content") or "") + "\n---\n" + (r["choices"][0]["message"].get("content") or "")) for r in outs]

def abba_cell(cell, model_path, dmax, temp):
    runs = {}
    for leg, extra in [("A1", {"GGML_VK_DISABLE_ROUTER_TOPK_FUSE": "1"}), ("B1", {}), ("B2", {}), ("A2", {"GGML_VK_DISABLE_ROUTER_TOPK_FUSE": "1"})]:
        runs[leg] = run_canon5(model_path, dmax, temp, extra, f"{cell}_{leg}")
        print(f"[ABBA] {cell} {leg}: tps={runs[leg]['mean_tps']} acc={runs[leg]['acc']} swap={runs[leg]['swap_delta_mib']}", flush=True)
    off_tps = 0.5 * (runs["A1"]["mean_tps"] + runs["A2"]["mean_tps"])
    on_tps = 0.5 * (runs["B1"]["mean_tps"] + runs["B2"]["mean_tps"])
    delta_pct = round(100.0 * (on_tps - off_tps) / off_tps, 2)
    parity = sum(1 for a, b in zip(runs["A1"]["texts"], runs["B1"]["texts"]) if a == b)
    first_diff = None
    for i, (a, b) in enumerate(zip(runs["A1"]["texts"], runs["B1"]["texts"])):
        if a != b:
            pos = next((j for j, (ca, cb) in enumerate(zip(a, b)) if ca != cb), min(len(a), len(b)))
            first_diff = {"prompt": i, "pos": pos, "off": a[max(0,pos-20):pos+40], "on": b[max(0,pos-20):pos+40]}
            break
    out = {
        "off_tps": round(off_tps, 2), "on_tps": round(on_tps, 2), "delta_pct": delta_pct,
        "parity": f"{parity}/5", "acc_off": runs["A1"]["acc"], "acc_on": runs["B1"]["acc"],
        "swap_delta_mib": max(v["swap_delta_mib"] for v in runs.values()),
        "first_diff": first_diff,
        "legs": {k: {kk: vv for kk, vv in v.items() if kk != "texts"} for k, v in runs.items()},
    }
    print(f"[ABBA-SUM] {cell}: off={out['off_tps']} on={out['on_tps']} delta={delta_pct:+.2f}% parity={out['parity']} acc={out['acc_off']}->{out['acc_on']}", flush=True)
    return out

def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    data = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    if mode in ("all", "prof"):
        data["prof"] = {
            "d0_off": profile_router("d0_off", 0, {"GGML_VK_DISABLE_ROUTER_TOPK_FUSE": "1"}),
            "d0_on":  profile_router("d0_on",  0, {}),
            "d2_off": profile_router("d2_off", 2, {"GGML_VK_DISABLE_ROUTER_TOPK_FUSE": "1"}),
            "d2_on":  profile_router("d2_on",  2, {}),
        }
    if mode in ("all", "tbo"):
        data["tbo"] = run_tbo()
    if mode in ("all", "abba"):
        data["abba"] = {}
        for cell, mp, dmax, temp in [
            ("stock_d0_greedy", STOCK, 0, 0.0),
            ("stock_d2_greedy", STOCK, 2, 0.0),
            ("promoted_d0_greedy", PROMOTED, 0, 0.0),
            ("promoted_d2_greedy", PROMOTED, 2, 0.0),
        ]:
            data["abba"][cell] = abba_cell(cell, mp, dmax, temp)
        np2_off = run_np2_parity({"GGML_VK_DISABLE_ROUTER_TOPK_FUSE": "1"}, "off")
        np2_on  = run_np2_parity({}, "on")
        p_cnt = sum(1 for a, b in zip(np2_off, np2_on) if a == b)
        data["np2_parity"] = f"{p_cnt}/2"
        print(f"[NP2] parity={data['np2_parity']}", flush=True)
    OUT_JSON.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Wrote {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
