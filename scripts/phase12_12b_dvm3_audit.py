#!/usr/bin/env python3
"""Read-only DVM3 262K tier escalation audit across canon5 + multilingual/code prompts."""
import json, re, sys, time
from pathlib import Path
from collections import Counter

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4

PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")
OP_RE = re.compile(r"^(.+?):\s+(\d+)\s+x\s+([\d.]+)\s+us\s+=\s+([\d.]+)\s+us(?:\s+\((.+)\))?\s*$")

EXTRA_PROMPTS = [
    ("cjk_zh", [{"role": "user", "content": "用中文简要解释什么是投机解码以及它如何加速大语言模型推理。"}]),
    ("code_rust", [{"role": "user", "content": "Write a safe Rust function to merge k sorted slices using BinaryHeap."}]),
]

def wait_idle():
    for _ in range(60):
        v = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
        if v < 524288000: return v
        time.sleep(0.5)

def audit_prompt(name, msgs):
    wait_idle()
    lp = Path(f"/tmp/dvm3_{name}.log"); lp.unlink(missing_ok=True)
    srv = start_server("vk", ["-m", PROMOTED, "--device", "Vulkan1", "-ngl", "999", "-c", "16384", "-np", "1",
        "-ctk", "q8_0", "-ctv", "q8_0", "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "--backend-sampling", "-md", MTP_MXFP4, "-ngld", "999", "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0"],
        lp, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3, "GGML_VK_PERF_LOGGER": "1"}, wait_timeout=300)
    try:
        r = srv.chat(msgs, max_tokens=160, temperature=0.0, seed=42, timeout_s=180)
        tim = r.get("timings", {}) or {}
    finally:
        srv.stop()
    txt = lp.read_text(errors="replace"); lp.unlink(missing_ok=True)
    blocks, cur = [], None
    for raw in txt.splitlines():
        ln = raw.strip()
        if ln == "Vulkan Timings:":
            if cur is not None: blocks.append(cur)
            cur = []
        elif ln.startswith("Total time:") and cur is not None:
            blocks.append(cur); cur = None
        elif cur is not None:
            m = OP_RE.match(ln)
            if m: cur.append((m.group(1).strip(), int(m.group(2)), float(m.group(4))))
    tiers = Counter()
    for b in blocks:
        is_tgt = sum(c for n, c, _ in b if "GDN_PAD_FUSED" in n or "GATED_DELTA_NET" in n) >= 20
        if is_tgt: continue
        if any("LMHEAD_SCREEN_TOPK" in n for n, _, _ in b):
            tiers["262K_screen"] += 1
        elif any(n.startswith("TOP_K ") for n, _, _ in b):
            # Look at draft head matvec size if logged
            head = [n for n, _, _ in b if "MUL_MAT_VEC" in n]
            if any("m=32768" in h for h in head): tiers["32K"] += 1
            elif any("m=65536" in h for h in head): tiers["64K"] += 1
            elif any("m=131072" in h for h in head): tiers["128K"] += 1
            else: tiers["pruned_other"] += 1
        elif any("MUL_MAT_VEC" in n for n, _, _ in b):
            tiers["proxy_or_other"] += 1
    tot = sum(tiers.values())
    res = {"draft_blocks": tot, "tiers": dict(tiers),
           "esc_262k_pct": round(100.0 * tiers["262K_screen"] / tot, 1) if tot else 0.0,
           "acc": round(tim.get("draft_n_accepted", 0) / max(1, tim.get("draft_n", 1)), 4)}
    print(f"[{name}] {res}", flush=True)
    return res

def main():
    out = {}
    for name, msgs in list(PROMPTS) + EXTRA_PROMPTS:
        out[name] = audit_prompt(name, msgs)
    p = REPO_ROOT / "runs/phase12/track12b/12b2_dvm3_audit.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {p}", flush=True)

if __name__ == "__main__":
    main()
