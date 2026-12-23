#!/usr/bin/env python3
"""Finish Gate 3 tail checks: Step 1B summary, CES 12/12 SHA-256 parity, Qualify10 @ 4096 diag, 12e4ac331 thinking check."""
import json, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/harness")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import MTP_MXFP4
import phase0_qualify10 as q10_mod

OUT_DIR = REPO_ROOT / "runs/phase15/gate3"
PROMOTED = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf"
DVM3 = str(REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin")

def main():
    # 1. Step 1B 16K summary
    s1b = json.loads((OUT_DIR / "gate3_promoted_step1b_16k.json").read_text())
    rows = s1b.get("results") or s1b.get("tasks") or []
    s1b_pass = sum(1 for r in rows if r.get("passed") or r.get("pass"))
    s1b_trunc = sum(1 for r in rows if r.get("finish_reason") == "length" or r.get("truncated"))
    s1b_mtg = s1b.get("mean_tg_tps")
    print(f"Step 1B 16K: {s1b_pass}/{len(rows)} trunc={s1b_trunc} mean_tg={s1b_mtg}", flush=True)

    # 2. CES 12/12 SHA-256 parity vs Phase 11
    for kind in ("stock", "promoted"):
        p12 = json.loads((REPO_ROOT / f"runs/phase13/gate3/gate3_{kind}_ces.json").read_text())
        p13 = json.loads((OUT_DIR / f"gate3_{kind}_ces.json").read_text())
        def get_map(d):
            out = {}
            for k, v in d.items():
                if isinstance(v, dict) and ("sha256" in v or "content_sha256" in v):
                    out[k] = v.get("sha256") or v.get("content_sha256")
            if not out:
                items = d.get("rows") or d.get("items") or d.get("results") or d.get("cases") or d.get("tasks") or []
                if isinstance(items, dict):
                    for k, v in items.items():
                        out[k] = v.get("sha256") or v.get("content_sha256") or v.get("out_sha256")
                else:
                    for it in items:
                        if isinstance(it, dict):
                            out[it.get("name") or it.get("id")] = it.get("sha256") or it.get("content_sha256") or it.get("out_sha256")
            return out
        m11, m12 = get_map(p12), get_map(p13)
        matches = sum(1 for k, v in m11.items() if m12.get(k) == v and v is not None)
        print(f"CES {kind}: {matches}/{len(m11)} SHA-256 exact | edit_mean p12={p12.get('edit_mean_tps', p12.get('edit_mean'))} -> p13={p13.get('edit_mean_tps', p13.get('edit_mean'))}", flush=True)
        if not m11:
            print(f"  p12 sample: {json.dumps(p12)[:400]}", flush=True)
        (OUT_DIR / f"gate3_{kind}_ces_parity_vs_p13.json").write_text(
            json.dumps({"matches": matches, "total": len(m11), "exact": matches == len(m11) and len(m11) > 0}, indent=2) + "\n"
        )

    # 3. Qualify10 @ 4096 diag + 12e4ac331 thinking check
    q_res = json.loads((OUT_DIR / "gate3_promoted_qualify10.json").read_text())
    failed = [t.get("task") or t.get("name") or t.get("id") for t in q_res.get("tasks", []) if not t.get("passed")]
    print("Qualify10 failed @ 1024:", failed, flush=True)

    for _ in range(60):
        if int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip()) < 524288000: break
        time.sleep(0.5)

    q_args = [
        "-m", PROMOTED, "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-c", "16384", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "1024", "-ub", "1024",
        "-md", MTP_MXFP4, "-ngld", "999",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0",
        "--backend-sampling",
        "--reasoning-budget", "8192",
        "--reasoning-budget-message", "\nThinking budget reached. Provide the final answer now.\n",
    ]
    d_log = Path("/tmp/p15_g3_tail.log"); d_log.unlink(missing_ok=True)
    srv = start_server("vk", q_args, d_log, port=18080, extra_env={"LLAMA_MTP_DRAFT_VOCAB_MAP": DVM3}, wait_timeout=240)
    try:
        tmap = {t["id"]: t for t in q10_mod.TASKS}
        diag = {"model": "BF16NoIQ1S", "max_tokens": 4096, "tasks": {}}
        for fname in failed:
            task = tmap[fname]
            r = srv.chat([{"role": "user", "content": task["prompt"]}], max_tokens=4096, temperature=0.0, seed=42, timeout_s=240)
            content = r["choices"][0]["message"].get("content") or ""
            fr = r["choices"][0].get("finish_reason")
            tim = r.get("timings", {})
            ok, err = False, None
            try:
                ok = bool(task["check"](content))
            except Exception as e:
                err = f"{type(e).__name__}: {e}" 
            pn = tim.get("predicted_n")
            diag["tasks"][fname] = {"passed": bool(ok), "error": err, "pred_n": pn, "finish_reason": fr,
                                    "tg_tps": round(float(tim.get("predicted_per_second", 0.0) or 0.0), 2)}
            print(f"  [q10@4096 {fname}] passed={ok} pred_n={pn} err={err}", flush=True)
        (OUT_DIR / "gate3_promoted_qualify10_4096_diag.json").write_text(json.dumps(diag, indent=2) + "\n")

        def raw_chat(extra):
            payload = {"messages": [{"role": "user", "content": "What is 2+2? Reply with just the number."}],
                       "max_tokens": 256, "temperature": 0.0, "seed": 42}
            payload.update(extra)
            req = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
                                         data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=120).read())
        think = {}
        for label, extra in [
            ("enable_thinking_false", {"chat_template_kwargs": {"enable_thinking": False}}),
            ("reasoning_effort_none", {"reasoning_effort": "none"}),
            ("default_thinking", {}),
        ]:
            r = raw_chat(extra)
            msg = r["choices"][0]["message"]
            rc = msg.get("reasoning_content") or ""
            think[label] = {
                "has_reasoning": len(rc) > 0,
                "reasoning_len": len(rc),
                "content": (msg.get("content") or "").strip(),
                "finish_reason": r["choices"][0].get("finish_reason"),
            }
            print(f"  [12e4ac331 {label}] {think[label]}", flush=True)
        think["passed"] = (
            not think["enable_thinking_false"]["has_reasoning"]
            and think["enable_thinking_false"]["content"] == "4"
            and not think["reasoning_effort_none"]["has_reasoning"]
            and think["reasoning_effort_none"]["content"] == "4"
            and think["default_thinking"]["has_reasoning"]
        )
        (OUT_DIR / "gate3_thinking_check.json").write_text(json.dumps(think, indent=2) + "\n")
        ok_t = think["passed"]
        print(f"  [12e4ac331] passed={ok_t}", flush=True)
    finally:
        srv.stop()
        d_log.unlink(missing_ok=True)
    for lf in OUT_DIR.glob("*.log"):
        lf.unlink(missing_ok=True)
    print("GATE 3 TAIL COMPLETE", flush=True)

if __name__ == "__main__":
    main()
