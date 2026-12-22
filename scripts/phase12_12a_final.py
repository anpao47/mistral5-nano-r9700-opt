#!/usr/bin/env python3
"""Full Track 12A verification: TBO 15/15, steady-state perf probe, warm ABBA, -np 2 parity."""
import concurrent.futures, json, os, re, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

STOCK = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
TBO = str(REPO_ROOT / "build-vk/bin/test-backend-ops")
OUT_JSON = REPO_ROOT / "runs/phase12/track12a/12a_verify.json"
KILL = "GGML_VK_DISABLE_GDN_REPLAY_FUSE"
PAD_KILL = "GGML_VK_DISABLE_GDN_PAD_FUSE"
OP_RE = re.compile(r"^(.+?):\s+(\d+)\s+x\s+([\d.]+)\s+us\s+=\s+([\d.]+)\s+us(?:\s+\((.+)\))?\s*$")

def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000: return v
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")

def run_tbo():
    res = {}
    for label, extra in [("ON", {}), ("REPLAY_OFF", {KILL: "1"}), ("PAD_OFF", {PAD_KILL: "1"})]:
        res[label] = {}
        env = os.environ.copy(); env.pop(KILL, None); env.pop(PAD_KILL, None); env.update(extra)
        for op in ("GATED_DELTA_NET", "CPY", "GET_ROWS", "PAD", "CONT"):
            wait_idle()
            p = subprocess.run([TBO, "test", "-b", "Vulkan1", "-o", op], env=env, capture_output=True, text=True, timeout=300)
            txt = p.stdout + "\n" + p.stderr
            m = re.search(r"(\d+)/(\d+)\s+tests passed", txt)
            ok = (p.returncode == 0) and bool(m) and (m.group(1) == m.group(2))
            res[label][op] = {"ok": ok, "summary": m.group(0) if m else "no_match"}
            print(f"[TBO {label} {op}] {res[label][op]}", flush=True)
            assert ok, f"TBO FAIL {label} {op}"
    return res

def parse_steady_target(log_text):
    blocks, cur = [], None
    for raw in log_text.splitlines():
        ln = raw.strip()
        if ln == "Vulkan Timings:":
            if cur is not None: blocks.append(cur)
            cur = {"ops": [], "total_us": 0.0}; continue
        if cur is None: continue
        if ln.startswith("Total time:"):
            m = re.search(r"([\d.]+)\s*us", ln)
            if m: cur["total_us"] = float(m.group(1))
            blocks.append(cur); cur = None; continue
        m = OP_RE.match(ln)
        if m: cur["ops"].append((m.group(1).strip(), int(m.group(2)), float(m.group(4))))
    if cur is not None and cur["ops"]: blocks.append(cur)
    tgt = [b for b in blocks if sum(c for n, c, _ in b["ops"] if "GDN_PAD_FUSED" in n or "GATED_DELTA_NET" in n) >= 20]
    if len(tgt) > 5: tgt = tgt[3:]
    if not tgt: return {"n_blocks": 0, "ops": {}}
    by_op = defaultdict(lambda: [0, 0.0]); tot = 0.0
    for b in tgt:
        tot += b["total_us"] or sum(u for _, _, u in b["ops"])
        for nm, c, u in b["ops"]:
            op = nm.split(" ", 1)[0]
            by_op[op][0] += c; by_op[op][1] += u
    n = len(tgt)
    return {"n_blocks": n, "mean_step_us": round(tot / n, 1),
            "ops": {k: {"cnt": round(c / n, 2), "us": round(u / n, 2)} for k, (c, u) in sorted(by_op.items(), key=lambda kv: -kv[1][1])[:35]}}

def run_srv(tag, model, dmax, disable, temp=0.0, perf_log=False, prompts=PROMPTS, max_tok=256, np_slots=1):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable: env[KILL] = "1"
    if perf_log: env["GGML_VK_PERF_LOGGER"] = "1"
    args = ["-m", model, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", str(np_slots),
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p12af_{tag}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    texts, tgs, dn, da = {}, [], 0, 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        if np_slots == 1:
            for pn, msgs in prompts:
                r = srv.chat(msgs, max_tokens=max_tok, temperature=temp, seed=42, timeout_s=240)
                msg = r["choices"][0]["message"]
                texts[pn] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
                tim = r.get("timings", {}) or {}
                tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
                dn += int(tim.get("draft_n", 0) or 0); da += int(tim.get("draft_n_accepted", 0) or 0)
        else:
            def call_one(item):
                pn, msgs = item
                r = srv.chat(msgs, max_tokens=max_tok, temperature=0.0, seed=42, timeout_s=240)
                msg = r["choices"][0]["message"]; tim = r.get("timings", {}) or {}
                return pn, (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or ""), float(tim.get("predicted_per_second", 0.0) or 0.0), int(tim.get("draft_n", 0) or 0), int(tim.get("draft_n_accepted", 0) or 0)
            with concurrent.futures.ThreadPoolExecutor(max_workers=np_slots) as ex:
                for pn, txt, tg, d_n, d_a in ex.map(call_one, prompts[:4]):
                    texts[pn] = txt; tgs.append(tg); dn += d_n; da += d_a
    finally:
        srv.stop()
    log_txt = lp.read_text(errors="replace") if lp.exists() else ""
    perf_info = parse_steady_target(log_txt) if perf_log else None
    lp.unlink(missing_ok=True)
    rec = {"mean_tg_tps": round(sum(tgs)/len(tgs), 2), "per_prompt_tps": [round(x, 2) for x in tgs],
           "acc_rate": round(da/dn, 4) if dn else None, "peak_vram_mib": round(srv.peak_vram_mib, 1),
           "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1), "idle_after_mib": round(wait_idle()/1048576.0, 1)}
    if perf_info: rec["perf"] = perf_info
    print(f"[{tag}] tg={rec['mean_tg_tps']} acc={rec['acc_rate']} vram={rec['peak_vram_mib']} swap={rec['peak_swap_delta_mib']}", flush=True)
    return rec, texts

def main():
    out = {"tbo": run_tbo()}
    r_pon, _ = run_srv("perf_on", PROMOTED, 2, False, perf_log=True, prompts=PROMPTS[:1], max_tok=96)
    r_poff, _ = run_srv("perf_off", PROMOTED, 2, True, perf_log=True, prompts=PROMPTS[:1], max_tok=96)
    for lbl, r in [("OFF", r_poff), ("ON", r_pon)]:
        p = r["perf"]
        print(f"  PERF {lbl}: n_blocks={p['n_blocks']} mean_step_us={p['mean_step_us']}", flush=True)
        for k in ["GET_ROWS", "CPY", "CONT", "PAD", "GDN_PAD_FUSED", "GDN_REPLAY_STORE", "GATED_DELTA_NET"]:
            print(f"    {k}: {p['ops'].get(k, {'cnt': 0, 'us': 0})}", flush=True)
    out["perf_probe"] = {"ON": r_pon, "OFF": r_poff}
    out["abba"] = {}
    for mname, mpath in [("stock", STOCK), ("promoted", PROMOTED)]:
        for dmax, temp, label in [(0, 0.0, "d0_greedy"), (2, 0.0, "d2_greedy"), (2, 0.6, "d2_sampled")]:
            key = f"{mname}_{label}"
            r_off1, t_off1 = run_srv(f"{key}_off1", mpath, dmax, True, temp=temp)
            r_on1,  t_on1  = run_srv(f"{key}_on1",  mpath, dmax, False, temp=temp)
            r_on2,  t_on2  = run_srv(f"{key}_on2",  mpath, dmax, False, temp=temp)
            r_off2, t_off2 = run_srv(f"{key}_off2", mpath, dmax, True, temp=temp)
            off_m = 0.5 * (r_off1["mean_tg_tps"] + r_off2["mean_tg_tps"])
            on_m  = 0.5 * (r_on1["mean_tg_tps"] + r_on2["mean_tg_tps"])
            parity = sum(1 for p, _ in PROMPTS if t_on1[p] == t_off1[p])
            dp = round(100.0 * (on_m - off_m) / off_m, 2)
            out["abba"][key] = {"off_mean": round(off_m, 2), "on_mean": round(on_m, 2), "delta_pct": dp,
                                "parity": f"{parity}/5", "runs": {"off1": r_off1, "on1": r_on1, "on2": r_on2, "off2": r_off2}}
            assert parity == 5, f"PARITY FAIL {key}: {parity}/5"
            print(f"=== {key}: OFF={off_m:.2f} ON={on_m:.2f} ({dp:+.2f}%) parity={parity}/5 acc={r_off1['acc_rate']}->{r_on1['acc_rate']} ===", flush=True)
    r_np_off, t_np_off = run_srv("np2_off", PROMOTED, 2, True, np_slots=2, max_tok=128)
    r_np_on,  t_np_on  = run_srv("np2_on",  PROMOTED, 2, False, np_slots=2, max_tok=128)
    np_par = sum(1 for p in t_np_off if t_np_on.get(p) == t_np_off[p])
    out["np2_parity"] = {"parity": f"{np_par}/{len(t_np_off)}", "off": r_np_off, "on": r_np_on}
    print(f"=== np2: OFF={r_np_off['mean_tg_tps']} ON={r_np_on['mean_tg_tps']} parity={np_par}/{len(t_np_off)} ===", flush=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
