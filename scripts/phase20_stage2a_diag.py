#!/usr/bin/env python3
"""Phase 20 Stage 2A: -lv 4 allocation audit & ngram-mod m=3/4/6/8 sweep + perf logger."""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.dont_write_bytecode = True

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase20_step0_diag import (  # noqa: E402
    CODE_EDIT_PROMPT,
    OUT_DIR,
    PROMPTS,
    TrackedServer,
    read_vram_mib,
)


def run_lv4() -> None:
    print("=== Stage 2A Step 1a: -lv 4 startup allocation audit ===", flush=True)
    log_path = OUT_DIR / "server_startup_lv4.log"
    srv = TrackedServer(["-lv", "4"], log_path, abort_vram_mib=32300.0)
    try:
        r = srv.chat(
            [{"role": "user", "content": "Say OK."}],
            max_tokens=4,
            temperature=0.0,
            seed=42,
            extra={"chat_template_kwargs": {"enable_thinking": False}},
            timeout_s=120,
        )
        print(f"  lv4 smoke pred_n={r.get('timings', {}).get('predicted_n')}", flush=True)
    finally:
        srv.stop()
    txt = log_path.read_text(errors="replace")
    pat = re.compile(
        r"indexer|kv_size|KV self|\bRS\b|recurrent|buffer size|compute buffer|Vulkan1|cache_type|type_k|type_v|n_layer|llama_kv|llama_memory|n_rs_seq|graph",
        re.IGNORECASE,
    )
    lines = [l for l in txt.splitlines() if pat.search(l)]
    (OUT_DIR / "server_startup_lv4_extract.txt").write_text("\n".join(lines) + "\n")
    print(f"  lv4 total_lines={len(txt.splitlines())} extracted={len(lines)} tel={srv.telemetry()}", flush=True)
    for l in lines[:80]:
        print("   ", l, flush=True)


def run_ngram_mod_sweep() -> None:
    print("=== Stage 2A Step 1b: ngram-mod m=3/4/8 sweep ===", flush=True)
    legs = [
        ("baseline", ["--spec-type", "none"]),
        ("m3", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "2", "--spec-ngram-mod-n-max", "3", "--spec-ngram-mod-n-match", "12"]),
        ("m4", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "3", "--spec-ngram-mod-n-max", "4", "--spec-ngram-mod-n-match", "12"]),
        ("m8", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "8", "--spec-ngram-mod-n-match", "12"]),
    ]
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    out: Dict = {"legs": {}}
    base_shas: Dict[str, str] = {}
    for name, sargs in legs:
        lp = OUT_DIR / f"ngram_mod_{name}.log"
        rec: Dict = {"name": name, "args": sargs, "ok": False}
        try:
            srv = TrackedServer(sargs, lp, abort_vram_mib=32300.0)
        except Exception as e:
            rec["error"] = str(e)[:500]
            out["legs"][name] = rec
            print(f"  [{name}] STARTUP ERR: {rec['error']}", flush=True)
            continue
        try:
            srv.chat([{"role": "user", "content": "Say ready."}], 8, 0.0, 42, extra, 120)
            m0 = srv.metrics()
            r_ce = srv.chat(CODE_EDIT_PROMPT, 512, 0.0, 42, extra, 300)
            m1 = srv.metrics()
            tim_ce = r_ce.get("timings", {}) or {}
            txt_ce = r_ce["choices"][0]["message"].get("content") or ""
            sha_ce = hashlib.sha256(txt_ce.encode("utf-8")).hexdigest()
            if name == "baseline":
                base_shas["code_edit_big"] = sha_ce
            ce_dt = m1.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0) - m0.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0)
            ce_acc = m1.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0) - m0.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0)
            ce_dr = m1.get("llamacpp:spec_decode_num_drafts_total", 0.0) - m0.get("llamacpp:spec_decode_num_drafts_total", 0.0)

            c5_tgs = []
            c5_match = 0
            for pname, msgs in PROMPTS:
                r = srv.chat(msgs, 256, 0.0, 42, extra, 240)
                tim = r.get("timings", {}) or {}
                c5_tgs.append(float(tim.get("predicted_per_second", 0.0) or 0.0))
                txt = r["choices"][0]["message"].get("content") or ""
                sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                if name == "baseline":
                    base_shas[pname] = sha
                if base_shas.get(pname) == sha:
                    c5_match += 1
            m2 = srv.metrics()
            c5_dt = m2.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0) - m1.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0)
            c5_acc = m2.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0) - m1.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0)

            rec.update({
                "ok": True,
                "ce_tg_tps": round(float(tim_ce.get("predicted_per_second", 0.0) or 0.0), 2),
                "ce_eval_ms": round(float(tim_ce.get("predicted_ms", 0.0) or 0.0), 2),
                "ce_pred_n": tim_ce.get("predicted_n"),
                "ce_wall_s": r_ce.get("_wall_s"),
                "ce_drafts": ce_dr,
                "ce_draft_tokens": ce_dt,
                "ce_accepted": ce_acc,
                "ce_accept_rate": round(ce_acc / ce_dt, 4) if ce_dt > 0 else 0.0,
                "ce_sha_match": sha_ce == base_shas.get("code_edit_big"),
                "c5_mean_tg_tps": round(sum(c5_tgs) / len(c5_tgs), 2),
                "c5_draft_tokens": c5_dt,
                "c5_accepted": c5_acc,
                "c5_sha_matches": c5_match,
            })
        finally:
            srv.stop()
        rec["telemetry"] = srv.telemetry()
        out["legs"][name] = rec
        print(
            f"  [{name}] ce={rec['ce_tg_tps']}t/s ({rec['ce_eval_ms']}ms, {rec['ce_accepted']:.0f}/{rec['ce_draft_tokens']:.0f} in {rec['ce_drafts']:.0f} dr, sha={rec['ce_sha_match']}) "
            f"| c5={rec['c5_mean_tg_tps']}t/s ({rec['c5_accepted']:.0f}/{rec['c5_draft_tokens']:.0f}, sha={rec['c5_sha_matches']}/5) "
            f"| vram={rec['telemetry']['peak_vram_mib']} swap={rec['telemetry']['proc_vmswap_mib']}",
            flush=True,
        )

    # Perf logger for m=3 and m=6 on CODE_EDIT_PROMPT (max_tokens=128)
    print("=== Stage 2A Step 1c: PERF_LOGGER_CONCURRENT=1 on ngram-mod m=3 & m=6 ===", flush=True)
    perf_out: Dict = {}
    for name, sargs in [
        ("m3", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "2", "--spec-ngram-mod-n-max", "3", "--spec-ngram-mod-n-match", "12"]),
        ("m6", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "6", "--spec-ngram-mod-n-match", "12"]),
    ]:
        lp = OUT_DIR / f"perf_ngram_mod_{name}.log"
        env_perf = {
            "GGML_VK_PERF_LOGGER": "1",
            "GGML_VK_PERF_LOGGER_CONCURRENT": "1",
            "GGML_VK_PERF_LOGGER_FREQUENCY": "10",
        }
        srv = TrackedServer(sargs, lp, extra_env=env_perf, abort_vram_mib=32300.0)
        try:
            # First prefill only (max_tokens=2) to populate slot 0 KV cache
            srv.chat(CODE_EDIT_PROMPT, 2, 0.0, 42, {**extra, "id_slot": 0, "cache_prompt": True}, 300)
            off = lp.stat().st_size if lp.exists() else 0
            # Then run 256 tokens on cached prompt so most steps are ngram-mod verify steps!
            r = srv.chat(CODE_EDIT_PROMPT, 256, 0.0, 42, {**extra, "id_slot": 0, "cache_prompt": True}, 300)
            tim = r.get("timings", {}) or {}
        finally:
            srv.stop()
        dec_bytes = lp.read_bytes()[off:] if lp.exists() else b""
        (OUT_DIR / f"perf_ngram_mod_{name}_decode_only.log").write_bytes(dec_bytes)
        perf_out[name] = {
            "timings": tim,
            "decode_log_bytes": len(dec_bytes),
            "telemetry": srv.telemetry(),
        }
        print(
            f"  [perf {name}] pred_n={tim.get('predicted_n')} tg={tim.get('predicted_per_second', 0):.2f}t/s "
            f"eval_ms={tim.get('predicted_ms', 0):.1f} draft={tim.get('draft_n_accepted')}/{tim.get('draft_n')} "
            f"bytes={len(dec_bytes)} vram={srv.telemetry()['peak_vram_mib']}",
            flush=True,
        )
    out["perf"] = perf_out
    (OUT_DIR / "ngram_mod_sweep_opt17.json").write_text(json.dumps(out, indent=2) + "\n")
    print("  wrote ngram_mod_sweep_opt17.json", flush=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_lv4()
    run_ngram_mod_sweep()


if __name__ == "__main__":
    main()
