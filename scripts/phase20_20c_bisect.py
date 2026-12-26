#!/usr/bin/env python3
"""Phase 20 Track 20C: Bisect which GDN fusion/path causes rs_replay=true corruption."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.dont_write_bytecode = True

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
import phase20_step0_diag as d0  # noqa: E402

OUT_JSON = Path("/home/<user>/Projects/mistral5-nano-r9700-opt/runs/phase20/track20c/bisect_rs_replay.json")
ALL7 = {
    "GGML_VK_DISABLE_GDN_REPLAY_FUSE": "1",
    "GGML_VK_DISABLE_GDP_GDN_FUSE": "1",
    "GGML_VK_DISABLE_GDP_CONV_FUSE": "1",
    "GGML_VK_DISABLE_GDN_PAD_FUSE": "1",
    "GGML_VK_DISABLE_GDN_WAB_FUSE": "1",
    "GGML_VK_DISABLE_GDN_EPILOGUE_FUSE": "1",
    "GGML_VK_DISABLE_GDN_PREFILL_OPT": "1",
}


def run_one(label: str, sargs: List[str], env: Dict[str, str], base_txt: str | None) -> Dict:
    lp = OUT_JSON.parent / f"bisect_{label}.log"
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    rec: Dict = {"label": label, "sargs": sargs, "env": env}
    try:
        srv = d0.TrackedServer(sargs, lp, extra_env=env, abort_vram_mib=32300.0)
    except Exception as e:
        rec["error"] = str(e)[:400]
        print(f"  [{label:20s}] STARTUP ERR: {rec['error'][:160]}", flush=True)
        return rec
    try:
        r = srv.chat(d0.PROMPTS[0][1], 96, 0.0, 42, extra, 120)
        txt = r["choices"][0]["message"].get("content") or ""
        tim = r.get("timings", {}) or {}
        sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        match = (txt == base_txt) if base_txt is not None else True
        rec.update({
            "ok": True,
            "match_base": match,
            "tg_tps": round(float(tim.get("predicted_per_second", 0.0) or 0.0), 2),
            "draft_n": tim.get("draft_n"),
            "draft_acc": tim.get("draft_n_accepted"),
            "sha": sha,
            "preview": txt[:120],
        })
    except Exception as e:
        rec["error"] = str(e)[:400]
    finally:
        srv.stop()
    rec["telemetry"] = srv.telemetry()
    print(
        f"  [{label:20s}] match={rec.get('match_base')} tg={rec.get('tg_tps')} "
        f"draft={rec.get('draft_acc')}/{rec.get('draft_n')} vram={rec['telemetry']['peak_vram_mib']} "
        f"swap={rec['telemetry']['proc_vmswap_mib']} preview={rec.get('preview', rec.get('error',''))[:70]!r}",
        flush=True,
    )
    return rec


def main() -> None:
    d0.BIN_DIR = Path("/home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    m6 = ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "6", "--spec-ngram-mod-n-match", "16"]
    results: Dict = {"legs": []}

    r_base = run_one("baseline", ["--spec-type", "none"], {}, None)
    results["legs"].append(r_base)
    base_txt = r_base.get("preview")
    # Re-run full text match via sha instead
    base_sha = r_base.get("sha")

    def run_cmp(label: str, sargs: List[str], env: Dict[str, str]) -> Dict:
        r = run_one(label, sargs, env, None)
        r["match_base"] = (r.get("sha") == base_sha) if base_sha and r.get("sha") else False
        print(f"    -> exact_sha_match={r['match_base']}", flush=True)
        results["legs"].append(r)
        return r

    r_on = run_cmp("m6_default_on", m6, {})
    r_all7 = run_cmp("m6_all7_off", m6, ALL7)
    if r_all7.get("match_base"):
        # Test individual culprits
        for name, env in [
            ("off_replay_fuse", {"GGML_VK_DISABLE_GDN_REPLAY_FUSE": "1"}),
            ("off_gdp_gdn_fuse", {"GGML_VK_DISABLE_GDP_GDN_FUSE": "1"}),
            ("off_gdp_conv_fuse", {"GGML_VK_DISABLE_GDP_CONV_FUSE": "1"}),
            ("off_wab_epi_fuse", {"GGML_VK_DISABLE_GDN_WAB_FUSE": "1", "GGML_VK_DISABLE_GDN_EPILOGUE_FUSE": "1"}),
            ("off_pad_fuse", {"GGML_VK_DISABLE_GDN_PAD_FUSE": "1"}),
            ("off_prefill_opt", {"GGML_VK_DISABLE_GDN_PREFILL_OPT": "1"}),
        ]:
            run_cmp(name, m6, env)
    else:
        # Try n_rs_seq=2, no backend sampling, disable lmhead screen, disable draftless spec opt
        m2 = ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "1", "--spec-ngram-mod-n-max", "2", "--spec-ngram-mod-n-match", "16"]
        run_cmp("m2_all7_off", m2, ALL7)
        run_cmp("m6_nobackend_samp", m6 + ["--no-backend-sampling"], ALL7)
        run_cmp("m6_no_lmhead_scr", m6, {**ALL7, "GGML_VK_DISABLE_LMHEAD_SCREEN_IQ4_XS": "1"})
        run_cmp("m6_dl_opt_off", m6, {"LLAMA_SERVER_DISABLE_DRAFTLESS_SPEC_OPT": "1"})

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
