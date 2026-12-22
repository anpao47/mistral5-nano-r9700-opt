#!/usr/bin/env python3
"""Verify Track 12C-1: widen triple/dual QKV lookback 64->256 to restore d2 fusion."""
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
OUT_JSON = REPO_ROOT / "runs/phase12/track12c/12c1_triple_verify.json"
OP_RE = re.compile(r"^(.+?):\s+(\d+)\s+x\s+([\d.]+)\s+us\s+=\s+([\d.]+)\s+us(?:\s+\((.+)\))?\s*$")

def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return v
        time.sleep(0.5)
    raise AssertionError("GPU busy")

def swap_used_mib():
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("SwapTotal:"):
            tot = int(ln.split()[1])
        elif ln.startswith("SwapFree:"):
            free = int(ln.split()[1])
    return round((tot - free) / 1024.0, 1)

def run_tbo():
    res = {}
    for lbl, extra in [
        ("ON", {}),
        ("TRIPLE_OFF", {"GGML_VK_DISABLE_DECODE_QKV_TRIPLE": "1"}),
        ("MULTI_OFF", {"GGML_VK_DISABLE_DECODE_MULTI_PROJ": "1"}),
    ]:
        env = os.environ.copy()
        for k in ("GGML_VK_DISABLE_DECODE_QKV_TRIPLE", "GGML_VK_DISABLE_DECODE_MULTI_PROJ"):
            env.pop(k, None)
        env.update(extra)
        wait_idle()
        p = subprocess.run([TBO, "test", "-b", "Vulkan1", "-o", "MUL_MAT"], env=env, capture_output=True, text=True, timeout=600)
        m = re.search(r"(\d+)/(\d+)\s+tests passed", p.stdout + "\n" + p.stderr)
        ok = (p.returncode == 0) and bool(m) and (m.group(1) == m.group(2))
        res[lbl] = {"ok": ok, "summary": m.group(0) if m else "no_match", "rc": p.returncode}
        print(f"[TBO] {lbl}: {res[lbl]}", flush=True)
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

def run_perf_check():
    wait_idle()
    env = {"GGML_VK_PERF_LOGGER": "1", "LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    args = ["-m", PROMOTED, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling",
            "-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0"]
    lp = Path("/tmp/p12_12c1_perf.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        r = srv.chat(PROMPTS[0][1], max_tokens=128, temperature=0.0, seed=42, timeout_s=240)
        tim = r.get("timings", {}) or {}
    finally:
        srv.stop()
    txt = lp.read_text(errors="replace"); lp.unlink(missing_ok=True)
    blocks = parse_blocks(txt)
    tgt = [b for b in blocks if sum(c for n, c, _, _ in b["ops"] if "GDN_PAD_FUSED" in n or "GATED_DELTA_NET" in n) >= 20]
    tgt3 = [b for b in tgt if b["total_us"] < 25000 and any("GDN_PAD_FUSED" in n and c == 32 for n, c, _, _ in b["ops"])]
    if len(tgt3) > 5: tgt3 = tgt3[2:]
    n = len(tgt3)
    by_op = defaultdict(lambda: [0, 0.0])
    tot = 0.0
    for b in tgt3:
        tot += b["total_us"]
        for nm, c, avg, us in b["ops"]:
            op = nm.split(" ", 1)[0]
            by_op[op][0] += c; by_op[op][1] += us
    ops = {k: {"cnt": round(c/n, 2), "us": round(u/n, 2)} for k, (c, u) in by_op.items()} if n else {}
    res = {
        "n_blocks": n,
        "mean_step_us": round(tot/n, 2) if n else 0.0,
        "triple": ops.get("MUL_MAT_VEC_TRIPLE", {"cnt": 0, "us": 0}),
        "dual": ops.get("MUL_MAT_VEC_DUAL", {"cnt": 0, "us": 0}),
        "mul_mat_vec": ops.get("MUL_MAT_VEC", {"cnt": 0, "us": 0}),
        "gdp_qkv_conv": ops.get("GDP_QKV_CONV_SILU", {"cnt": 0, "us": 0}),
        "timings": tim,
    }
    print(f"[PERF] n={n} mean={res['mean_step_us']} us | TRIPLE={res['triple']} | MMV={res['mul_mat_vec']}", flush=True)
    return res

def run_canon5(model_path, dmax, temp, extra_env, np=1, label=""):
    wait_idle()
    sw0 = swap_used_mib()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    env.update(extra_env)
    args = ["-m", model_path, "--device", "Vulkan1", "-ngl", "999", "-c", str(16384 * np), "-np", str(np),
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p12_12c1_{label}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        outs = []
        tot_tok = tot_ms = tot_dn = tot_da = 0.0
        if np == 1:
            for pname, pmsg in PROMPTS[:5]:
                r = srv.chat(pmsg, max_tokens=256, temperature=temp, seed=42, timeout_s=240)
                t = r.get("timings", {}) or {}
                txt = (r.get("choices", [{}])[0].get("message", {}) or {}).get("content", "")
                outs.append((pname, txt))
                tot_tok += t.get("predicted_n", 0)
                tot_ms += t.get("predicted_ms", 0)
                tot_dn += t.get("draft_n", 0)
                tot_da += t.get("draft_n_accepted", 0)
        else:
            def call_one(item):
                pname, pmsg = item
                r = srv.chat(pmsg, max_tokens=192, temperature=temp, seed=42, timeout_s=240)
                return pname, r
            with ThreadPoolExecutor(max_workers=2) as ex:
                for pname, r in ex.map(call_one, PROMPTS[:4]):
                    t = r.get("timings", {}) or {}
                    txt = (r.get("choices", [{}])[0].get("message", {}) or {}).get("content", "")
                    outs.append((pname, txt))
                    tot_tok += t.get("predicted_n", 0)
                    tot_ms += t.get("predicted_ms", 0)
                    tot_dn += t.get("draft_n", 0)
                    tot_da += t.get("draft_n_accepted", 0)
    finally:
        srv.stop()
        lp.unlink(missing_ok=True)
    sw1 = swap_used_mib()
    tps = (tot_tok / (tot_ms / 1000.0)) if tot_ms > 0 else 0.0
    acc = (tot_da / tot_dn) if tot_dn > 0 else 0.0
    return {"tps": round(tps, 2), "acc": round(acc, 4), "tok": tot_tok, "dn": tot_dn, "da": tot_da,
            "swap_delta_mib": round(sw1 - sw0, 1), "outs": dict(outs)}

def run_abba(cells):
    out = {}
    for cname, mpath, dmax, temp, np in cells:
        seq = [("OFF_1", {"GGML_VK_DISABLE_DECODE_QKV_TRIPLE": "1"}), ("ON_1", {}),
               ("ON_2", {}), ("OFF_2", {"GGML_VK_DISABLE_DECODE_QKV_TRIPLE": "1"})]
        runs = {}
        for tag, extra in seq:
            runs[tag] = run_canon5(mpath, dmax, temp, extra, np=np, label=f"{cname}_{tag}")
            print(f"  [{cname}] {tag}: tps={runs[tag]['tps']} acc={runs[tag]['acc']} swap_d={runs[tag]['swap_delta_mib']}", flush=True)
        off_tps = 0.5 * (runs["OFF_1"]["tps"] + runs["OFF_2"]["tps"])
        on_tps  = 0.5 * (runs["ON_1"]["tps"] + runs["ON_2"]["tps"])
        delta_pct = (on_tps - off_tps) / off_tps * 100.0 if off_tps > 0 else 0.0
        exact = sum(1 for k in runs["OFF_1"]["outs"] if runs["OFF_1"]["outs"][k] == runs["ON_1"]["outs"][k])
        tot_p = len(runs["OFF_1"]["outs"])
        out[cname] = {
            "off_tps": round(off_tps, 2), "on_tps": round(on_tps, 2), "delta_pct": round(delta_pct, 2),
            "off_acc": runs["OFF_1"]["acc"], "on_acc": runs["ON_1"]["acc"],
            "parity": f"{exact}/{tot_p}", "exact": exact, "total": tot_p,
            "swap_max_delta": max(r["swap_delta_mib"] for r in runs.values()),
            "runs": {k: {rk: rv for rk, rv in v.items() if rk != "outs"} for k, v in runs.items()},
        }
        print(f"[ABBA] {cname}: {off_tps:.2f} -> {on_tps:.2f} ({delta_pct:+.2f}%) parity={exact}/{tot_p} acc={runs['OFF_1']['acc']}->{runs['ON_1']['acc']}", flush=True)
    return out

def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    res = {"tbo": run_tbo(), "perf": run_perf_check()}
    cells = [
        ("promoted_d0_greedy", PROMOTED, 0, 0.0, 1),
        ("promoted_d2_greedy", PROMOTED, 2, 0.0, 1),
        ("promoted_d2_sampled", PROMOTED, 2, 0.6, 1),
        ("stock_d2_greedy", STOCK, 2, 0.0, 1),
        ("stock_d2_sampled", STOCK, 2, 0.6, 1),
    ]
    res["abba"] = run_abba(cells)
    # -np 2 multi-slot parity check
    np2_off = run_canon5(PROMOTED, 2, 0.0, {"GGML_VK_DISABLE_DECODE_QKV_TRIPLE": "1"}, np=2, label="np2_off")
    np2_on  = run_canon5(PROMOTED, 2, 0.0, {}, np=2, label="np2_on")
    ex2 = sum(1 for k in np2_off["outs"] if np2_off["outs"][k] == np2_on["outs"][k])
    res["np2"] = {
        "off_tps": np2_off["tps"], "on_tps": np2_on["tps"],
        "off_acc": np2_off["acc"], "on_acc": np2_on["acc"],
        "parity": f"{ex2}/{len(np2_off['outs'])}",
        "swap_delta_max": max(np2_off["swap_delta_mib"], np2_on["swap_delta_mib"]),
    }
    print(f"[NP2] {np2_off['tps']} -> {np2_on['tps']} parity={res['np2']['parity']} acc={np2_off['acc']}->{np2_on['acc']} swap={res['np2']['swap_delta_max']}", flush=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(f"SAVED {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
