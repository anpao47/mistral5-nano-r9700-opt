#!/usr/bin/env python3
"""Track 10C-3 verification: propose_after + confidence-gated adaptive depth 1..4 on canon5 and code_edit_spec."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OUT_JSON = REPO_ROOT / "runs/phase10/track10c/10c3_verify.json"
WRAPPER = str(REPO_ROOT / "scripts/phase4_track4b_wrappers.py")
KILL = "GGML_VK_DISABLE_SPEC_HYBRID_ADAPTIVE"


def wait_idle():
    v = 0
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000:
            return v
        time.sleep(0.5)
    raise AssertionError(f"GPU busy: {v}")


def server_args(dmax, ctx=16384):
    return [
        "-m", PROMOTED, "--device", "Vulkan1", "-ngl", "999",
        "-c", str(ctx), "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling",
        "-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp",
        "--spec-draft-n-max", str(dmax), "--spec-draft-p-min", "0.0",
    ]


def run_canon5(dmax, env_extra, tag):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3, **env_extra}
    log_p = Path(f"/tmp/phase10_10c3_{tag}.log")
    log_p.unlink(missing_ok=True)
    srv = start_server("vk", server_args(dmax), log_p, port=18080, extra_env=env, wait_timeout=240)
    tgs, texts, dn, da = [], {}, 0, 0
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], max_tokens=16, temperature=0.0, seed=42, timeout_s=120)
        for pname, msgs in PROMPTS:
            r = srv.chat(msgs, max_tokens=512, temperature=0.0, seed=42, timeout_s=240)
            msg = r["choices"][0]["message"]
            texts[pname] = (msg.get("reasoning_content") or "") + "\n<<C>>\n" + (msg.get("content") or "")
            tim = r.get("timings", {}) or {}
            tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
            dn += int(tim.get("draft_n", 0) or 0)
            da += int(tim.get("draft_n_accepted", 0) or 0)
    finally:
        srv.stop()
        log_p.unlink(missing_ok=True)
    rec = {
        "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
        "per_prompt_tps": [round(x, 2) for x in tgs],
        "draft_n": dn,
        "draft_acc": da,
        "acc_rate": round(da / dn, 4) if dn else 0.0,
        "peak_vram_mib": round(srv.peak_vram_mib, 1),
        "idle_after_mib": round(wait_idle() / 1048576.0, 1),
    }
    print(f"[c5 {tag}] {rec}", flush=True)
    return rec, texts


def run_ces(dmax, env_extra, tag):
    wait_idle()
    env = {"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3, **env_extra}
    log_p = Path(f"/tmp/phase10_10c3_ces_{tag}.log")
    out_p = Path(f"/tmp/phase10_10c3_ces_{tag}.json")
    log_p.unlink(missing_ok=True)
    out_p.unlink(missing_ok=True)
    srv = start_server("vk", server_args(dmax, ctx=32768), log_p, port=18080, extra_env=env, wait_timeout=240)
    try:
        p = subprocess.run(
            [sys.executable, WRAPPER, "--suite", "ces", "--port", "18080", "--label", tag, "--out-json", str(out_p)],
            capture_output=True, text=True, timeout=600,
        )
        if p.returncode != 0:
            raise RuntimeError(f"CES {tag} failed: {p.stdout}\n{p.stderr}")
        print(p.stdout.strip().splitlines()[-1], flush=True)
        data = json.loads(out_p.read_text())
    finally:
        srv.stop()
        log_p.unlink(missing_ok=True)
    return data


def ces_hashes(d):
    out = {}
    if isinstance(d, dict):
        items = d.get("cases") or d.get("results") or d.get("runs") or []
        if isinstance(items, list):
            for idx, it in enumerate(items):
                if isinstance(it, dict):
                    k = it.get("id") or it.get("name") or str(idx)
                    if "sha256" in it:
                        out[k] = it["sha256"]
                    elif "text" in it:
                        out[k] = hashlib.sha256(it["text"].encode()).hexdigest()
                    elif "content" in it:
                        out[k] = hashlib.sha256(it["content"].encode()).hexdigest()
    return out


def ces_tps(d):
    for key in ("agg_tps", "mean_tps", "mean_tg_tps", "overall_tps", "tg_tps"):
        if isinstance(d, dict) and key in d:
            return d[key]
    if isinstance(d, dict) and "summary" in d and isinstance(d["summary"], dict):
        return d["summary"]
    return None


def main():
    res = {"canon5": {}, "ces": {}}
    # 1. canon5 baseline & ablation
    r_base, t_base = run_canon5(2, {KILL: "1"}, "d2_off")
    res["canon5"]["d2_off"] = {**r_base, "parity": "5/5"}

    r_pa, t_pa = run_canon5(2, {}, "d2_pa")
    res["canon5"]["d2_propose_after"] = {
        **r_pa,
        "delta_pct": round((r_pa["mean_tg_tps"] / r_base["mean_tg_tps"] - 1.0) * 100.0, 2),
        "parity": f"{sum(1 for p,_ in PROMPTS if t_base[p]==t_pa[p])}/5",
    }

    best_d4 = None
    for p3, p4 in [("0.75", "0.85"), ("0.85", "0.90"), ("0.90", "0.95")]:
        tag = f"d4_p{p3}_p{p4}"
        r, t = run_canon5(4, {"GGML_VK_SPEC_P_EXT3": p3, "GGML_VK_SPEC_P_EXT4": p4}, tag)
        entry = {
            **r,
            "p_ext3": float(p3), "p_ext4": float(p4),
            "delta_vs_d2_off_pct": round((r["mean_tg_tps"] / r_base["mean_tg_tps"] - 1.0) * 100.0, 2),
            "parity": f"{sum(1 for p,_ in PROMPTS if t_base[p]==t[p])}/5",
        }
        res["canon5"][tag] = entry
        if best_d4 is None or entry["mean_tg_tps"] > best_d4["mean_tg_tps"]:
            best_d4 = {"tag": tag, "p3": p3, "p4": p4, **entry}

    # Also test best d4 with propose_after disabled for clean ablation
    r_d4_nopa, t_d4_nopa = run_canon5(
        4, {"GGML_VK_SPEC_DISABLE_PROPOSE_AFTER": "1", "GGML_VK_SPEC_P_EXT3": best_d4["p3"], "GGML_VK_SPEC_P_EXT4": best_d4["p4"]},
        f"d4_nopa_p{best_d4['p3']}_p{best_d4['p4']}",
    )
    res["canon5"]["d4_best_no_propose_after"] = {
        **r_d4_nopa,
        "delta_vs_d2_off_pct": round((r_d4_nopa["mean_tg_tps"] / r_base["mean_tg_tps"] - 1.0) * 100.0, 2),
        "parity": f"{sum(1 for p,_ in PROMPTS if t_base[p]==t_d4_nopa[p])}/5",
    }

    # 2. code_edit_spec (12 cases, SHA-256 parity check)
    c_off = run_ces(2, {KILL: "1"}, "ces_d2_off")
    c_pa  = run_ces(2, {}, "ces_d2_pa")
    c_d4  = run_ces(4, {"GGML_VK_SPEC_P_EXT3": best_d4["p3"], "GGML_VK_SPEC_P_EXT4": best_d4["p4"]}, f"ces_d4_p{best_d4['p3']}_p{best_d4['p4']}")

    h_off, h_pa, h_d4 = ces_hashes(c_off), ces_hashes(c_pa), ces_hashes(c_d4)
    def match_str(h):
        if not h_off or not h:
            return "unknown"
        m = sum(1 for k, v in h_off.items() if h.get(k) == v)
        return f"{m}/{len(h_off)}"

    res["ces"] = {
        "d2_off": {"tps": ces_tps(c_off), "n_hashes": len(h_off)},
        "d2_propose_after": {"tps": ces_tps(c_pa), "parity_vs_off": match_str(h_pa)},
        "d4_best": {"tps": ces_tps(c_d4), "p_ext3": best_d4["p3"], "p_ext4": best_d4["p4"], "parity_vs_off": match_str(h_d4)},
    }
    res["best_d4"] = best_d4
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    print(f"WROTE {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
