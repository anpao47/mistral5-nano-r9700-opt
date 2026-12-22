#!/usr/bin/env python3
"""Track 12C-2 Probe A: sweep GDN subgroup size and lanes_per_column on R9700."""
import json, os, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
TBO = str(REPO_ROOT / "build-vk/bin/test-backend-ops")
OUT_JSON = REPO_ROOT / "runs/phase12/track12c/12c2_gdn_sweep.json"
OP_RE = re.compile(r"^(.+?):\s+(\d+)\s+x\s+([\d.]+)\s+us\s+=\s+([\d.]+)\s+us(?:\s+\((.+)\))?\s*$")

def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return v
        time.sleep(0.5)
    raise AssertionError("GPU busy")

def parse_gdn_us(log_text):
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
    tgt = [b for b in blocks if sum(c for n, c, _, _ in b["ops"] if "GDN_PAD_FUSED" in n) >= 20 and b["total_us"] < 25000]
    if len(tgt) > 5: tgt = tgt[2:]
    gdn_us = [u for b in tgt for n, c, _, u in b["ops"] if "GDN_PAD_FUSED" in n and c == 32]
    gdn_avg = [a for b in tgt for n, c, a, _ in b["ops"] if "GDN_PAD_FUSED" in n and c == 32]
    tot_us = [b["total_us"] for b in tgt]
    if not gdn_us:
        return {"n": 0, "gdn_step_us": 0.0, "gdn_call_med_us": 0.0, "step_us": 0.0}
    gdn_avg.sort()
    return {
        "n": len(gdn_us),
        "gdn_step_us": round(sum(gdn_us) / len(gdn_us), 2),
        "gdn_call_med_us": round(gdn_avg[len(gdn_avg) // 2], 2),
        "step_us": round(sum(tot_us) / len(tot_us), 2),
    }

def run_cfg(sg, lanes, dmax=2):
    wait_idle()
    env = {"GGML_VK_PERF_LOGGER": "1", "GGML_VK_GDN_DBG": "1", "LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}
    if sg is not None: env["GGML_VK_GDN_SG"] = str(sg)
    if lanes is not None: env["GGML_VK_GDN_LANES"] = str(lanes)
    args = ["-m", PROMOTED, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on",
            "-b", "1024", "-ub", "1024", "--backend-sampling"]
    if dmax > 0:
        args += ["-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0"]
    lp = Path(f"/tmp/p12_gdn_{sg}_{lanes}_d{dmax}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", args, lp, port=18080, extra_env=env, wait_timeout=300)
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        r = srv.chat(PROMPTS[0][1], max_tokens=160, temperature=0.0, seed=42, timeout_s=240)
        tim = r.get("timings", {}) or {}
        txt = (r.get("choices", [{}])[0].get("message", {}) or {}).get("content", "")
    finally:
        srv.stop()
    log_txt = lp.read_text(errors="replace"); lp.unlink(missing_ok=True)
    cfg_lines = [l for l in log_txt.splitlines() if "[GDN_CFG]" in l]
    prof = parse_gdn_us(log_txt)
    return {
        "sg_req": sg, "lanes_req": lanes, "dmax": dmax,
        "cfg_line": cfg_lines[0] if cfg_lines else "",
        "tps": round(tim.get("predicted_per_second", 0.0), 2),
        "prof": prof,
        "out": txt,
    }

def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    cfgs = [
        (None, None), # default baseline
        (64, 16),
        (64, 32),
        (64, 64),
        (32, 8),
        (32, 16),
        (32, 32),
    ]
    rows = []
    base_d2 = None
    for sg, lanes in cfgs:
        r2 = run_cfg(sg, lanes, dmax=2)
        if base_d2 is None:
            base_d2 = r2["out"]
            exact = True
        else:
            exact = (r2["out"] == base_d2)
        rec = {k: v for k, v in r2.items() if k != "out"}
        rec["parity_p0"] = exact
        rows.append(rec)
        pr = rec["prof"]; print(f"[D2] sg={sg} lanes={lanes} cfg=[{rec['cfg_line']}] gdn_step={pr['gdn_step_us']} us ({pr['gdn_call_med_us']} us/call) step={pr['step_us']} tps={rec['tps']} exact={exact}", flush=True)
    # Run d0 on baseline + best 2 by gdn_step_us
    best_cfgs = sorted(rows, key=lambda r: r["prof"]["gdn_step_us"] if r["prof"]["n"] > 0 else 1e9)[:2]
    d0_check = [(None, None)]
    for b in best_cfgs:
        pair = (b["sg_req"], b["lanes_req"])
        if pair not in d0_check:
            d0_check.append(pair)
    d0_rows = []
    base_d0 = None
    for sg, lanes in d0_check:
        r0 = run_cfg(sg, lanes, dmax=0)
        if base_d0 is None: base_d0 = r0["out"]
        rec = {k: v for k, v in r0.items() if k != "out"}
        rec["parity_p0"] = (r0["out"] == base_d0)
        d0_rows.append(rec)
        pr = rec["prof"]; print(f"[D0] sg={sg} lanes={lanes} gdn_step={pr['gdn_step_us']} us ({pr['gdn_call_med_us']} us/call) step={pr['step_us']} tps={rec['tps']} exact={rec['parity_p0']}", flush=True)
    res = {"d2_sweep": rows, "d0_check": d0_rows}
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(f"SAVED {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
