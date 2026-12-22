#!/usr/bin/env python3
"""Verify Track 12A (GDN replay fusion): TBO ON/OFF/PAD_OFF, steady-state perf counts, warm ABBA, and -np 2 parity."""
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import time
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


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return v
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def run_tbo():
    res = {}
    for label, extra in [("ON", {}), ("REPLAY_OFF", {KILL: "1"}), ("PAD_OFF", {PAD_KILL: "1"})]:
        res[label] = {}
        env = os.environ.copy()
        env.pop(KILL, None)
        env.pop(PAD_KILL, None)
        env.update(extra)
        for op in ("GATED_DELTA_NET", "CPY", "GET_ROWS", "PAD", "CONT"):
            wait_idle()
            p = subprocess.run([TBO, "test", "-b", "Vulkan1", "-o", op], env=env,
                               capture_output=True, text=True, timeout=300)
            txt = p.stdout + "\n" + p.stderr
            m = re.search(r"(\d+)/(\d+)\s+tests passed", txt)
            ok = (p.returncode == 0) and bool(m) and (m.group(1) == m.group(2))
            res[label][op] = {"ok": ok, "summary": m.group(0) if m else "no_match", "rc": p.returncode}
            print(f"[TBO {label} {op}] {res[label][op]}", flush=True)
            assert ok, f"TBO failed: {label} {op}: {txt[-400:]}"
    return res


def parse_target_verify_steady(log_txt):
    # Split on graph execute blocks (lines with total time)
    blocks = []
    cur = {}
    cur_total = 0.0
    cur_n_gdn = 0
    cur_is_draft = False
    for line in log_txt.splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_+,\[\];\-]+)\s*:\s*(\d+)\s*=\s*([0-9.]+)\s*us", line)
        if m:
            op, cnt, us = m.group(1), int(m.group(2)), float(m.group(3))
            cur[op] = (cnt, us)
            cur_total += us
            if "GDN_PAD_FUSED" in op or "GATED_DELTA_NET" in op:
                cur_n_gdn += cnt
            if "LMHEAD_SCREEN_TOPK" in op and cnt == 1 and cur_n_gdn <= 1:
                cur_is_draft = True
        elif "Total:" in line or "total" in line.lower() and "us" in line:
            pass
        elif cur and (line.startswith("ggml_vk") or line.startswith("slot") or line.startswith("---") or "compute" in line.lower()):
            if cur_n_gdn >= 20 and not cur_is_draft:
                blocks.append((cur_total, cur))
            cur = {}; cur_total = 0.0; cur_n_gdn = 0; cur_is_draft = False
    if cur and cur_n_gdn >= 20 and not cur_is_draft:
        blocks.append((cur_total, cur))
    # Exclude first 3 target blocks (prefill/warmup)
    if len(blocks) > 5:
        blocks = blocks[3:]
    if not blocks:
        return {"n_blocks": 0, "ops": {}}
    totals = [b[0] for b in blocks]
    op_cnt = defaultdict(float)
    op_us = defaultdict(float)
    for _, ops in blocks:
        for k, (c, u) in ops.items():
            op_cnt[k] += c
            op_us[k] += u
    nb = len(blocks)
    summary = {k: {"cnt_per_step": round(op_cnt[k]/nb, 2), "us_per_step": round(op_us[k]/nb, 2)}
               for k in sorted(op_us.keys(), key=lambda x: -op_us[x])[:25]}
    return {"n_blocks": nb, "mean_step_us": round(sum(totals)/nb, 1), "ops": summary}


def parse_perf_blocks_v2(log_txt):
    # Match actual ggml-vulkan perf logger format: find "GDN_PAD_FUSED" or "GATED_DELTA_NET" lines
    blocks = []
    cur = []
    for line in log_txt.splitlines():
        if re.search(r"^\s*[\w+\[\];\-, ]+\s*:\s*.*us", line):
            cur.append(line)
        elif "total:" in line.lower() or (cur and not line.strip()):
            if cur:
                blocks.append(cur)
                cur = []
    if cur:
        blocks.append(cur)
    # Use raw regex for common ops in lines matching "<OP> ... <count> ... <us>"
    sample_lines = [l for l in log_txt.splitlines() if "GDN_" in l or "GET_ROWS" in l or "CPY" in l or "CONT" in l][:20]
    return {"n_raw_blocks": len(blocks), "sample_lines": sample_lines}


def run_srv(tag, model, dmax, disable, temp=0.0, perf_log=False, prompts=PROMPTS, max_tok=256, np_slots=1):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if disable:
        env[KILL] = "1"
    if perf_log:
        env["GGML_VK_PERF_LOGGER"] = "1"
    args = [
        "-m", model, "--device", "Vulkan1", "-ngl", "999",
        "-c", "16384", "-np", str(np_slots), "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling",
    ]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp",
                 "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p12a_{tag}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    texts = {}
    tgs, dn, da = [], 0, 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        if np_slots == 1:
            for pn, msgs in prompts:
                r = srv.chat(msgs, max_tokens=max_tok, temperature=temp, seed=42, timeout_s=240)
                msg = r["choices"][0]["message"]
                texts[pn] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
                tim = r.get("timings", {}) or {}
                tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
                dn += int(tim.get("draft_n", 0) or 0)
                da += int(tim.get("draft_n_accepted", 0) or 0)
        else:
            def call_one(item):
                pn, msgs = item
                r = srv.chat(msgs, max_tokens=max_tok, temperature=0.0, seed=42, timeout_s=240)
                msg = r["choices"][0]["message"]
                tim = r.get("timings", {}) or {}
                return pn, (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or ""), float(tim.get("predicted_per_second", 0.0) or 0.0), int(tim.get("draft_n", 0) or 0), int(tim.get("draft_n_accepted", 0) or 0)
            with concurrent.futures.ThreadPoolExecutor(max_workers=np_slots) as ex:
                for pn, txt, tg, d_n, d_a in ex.map(call_one, prompts[:4]):
                    texts[pn] = txt; tgs.append(tg); dn += d_n; da += d_a
    finally:
        srv.stop()
    log_txt = lp.read_text(errors="replace") if lp.exists() else ""
    perf_info = None
    if perf_log:
        perf_info = {"steady": parse_target_verify_steady(log_txt), "raw": parse_perf_blocks_v2(log_txt)}
        # Also save a small slice of the last target_verify block to file for inspection
        lines = log_txt.splitlines()
        Path(f"/tmp/p12a_{tag}_tail.txt").write_text("\n".join(lines[-220:]))
    lp.unlink(missing_ok=True)
    rec = {
        "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
        "per_prompt_tps": [round(x, 2) for x in tgs],
        "acc_rate": round(da / dn, 4) if dn else None,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "peak_swap_delta_mib": round(srv.peak_swap_delta_mib, 1),
        "idle_after_mib": round(wait_idle() / 1048576.0, 1),
    }
    if perf_info:
        rec["perf"] = perf_info
    print(f"[{tag}] tg={rec[mean_tg_tps]} acc={rec[acc_rate]} vram={rec[peak_vram_mib]} swap={rec[peak_swap_delta_mib]}", flush=True)
    return rec, texts


def main():
    out = {"tbo": run_tbo()}
    print("=== PERF PROBE d2_greedy ===", flush=True)
    r_pon, _ = run_srv("perf_on", PROMOTED, 2, False, perf_log=True, prompts=PROMPTS[:1], max_tok=48)
    r_poff, _ = run_srv("perf_off", PROMOTED, 2, True, perf_log=True, prompts=PROMPTS[:1], max_tok=48)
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
            delta_pct = round(100.0 * (on_m - off_m) / off_m, 2)
            out["abba"][key] = {
                "off_mean": round(off_m, 2), "on_mean": round(on_m, 2),
                "delta_pct": delta_pct, "parity": f"{parity}/5",
                "runs": {"off1": r_off1, "on1": r_on1, "on2": r_on2, "off2": r_off2},
            }
            print(f"=== {key}: OFF={off_m:.2f} ON={on_m:.2f} ({delta_pct:+.2f}%) parity={parity}/5 acc={r_off1[acc_rate]}->{r_on1[acc_rate]} ===", flush=True)

    print("=== MULTI-SLOT -np 2 PARITY ===", flush=True)
    r_np_off, t_np_off = run_srv("np2_off", PROMOTED, 2, True, np_slots=2, max_tok=128)
    r_np_on,  t_np_on  = run_srv("np2_on",  PROMOTED, 2, False, np_slots=2, max_tok=128)
    np_par = sum(1 for p in t_np_off if t_np_on.get(p) == t_np_off[p])
    out["np2_parity"] = {"parity": f"{np_par}/{len(t_np_off)}", "off": r_np_off, "on": r_np_on}
    print(f"=== np2: OFF={r_np_off[mean_tg_tps]} ON={r_np_on[mean_tg_tps]} parity={np_par}/{len(t_np_off)} ===", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
