#!/usr/bin/env python3
"""Phase 20 Track 20C: Multi-workload draftless speculation sweep + canon5 parity check."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.dont_write_bytecode = True

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
import phase20_step0_diag as d0  # noqa: E402

JSON_CFG = """{
  "service": "fleet-inference-gateway",
  "version": "2.4.1",
  "listen": { "host": "10.10.0.12", "port": 8080, "tls_enabled": true, "keepalive_s": 60 },
  "timeouts": { "connect_ms": 2500, "read_ms": 120000, "write_ms": 30000, "idle_s": 300 },
  "limits": { "max_concurrent_requests": 16, "max_body_mb": 32, "queue_depth": 64, "rate_limit_rps": 40 },
  "models": [
    {
      "id": "coder-primary",
      "upstream": "http://127.0.0.1:8000",
      "context_window": 131072,
      "max_parallel": 2,
      "cache_type_k": "q8_0",
      "cache_type_v": "q8_0",
      "reasoning_budget": 16384,
      "ttl_seconds": 600,
      "retry": { "attempts": 3, "backoff_ms": 500, "cap_ms": 5000 }
    },
    {
      "id": "vision-reserve",
      "upstream": "http://127.0.0.1:8001",
      "context_window": 65536,
      "max_parallel": 1,
      "cache_type_k": "q8_0",
      "cache_type_v": "q8_0",
      "reasoning_budget": 0,
      "ttl_seconds": 300,
      "retry": { "attempts": 2, "backoff_ms": 750, "cap_ms": 4000 }
    }
  ],
  "telemetry": {
    "metrics_path": "/metrics",
    "prometheus_enabled": true,
    "log_level": "info",
    "redact_headers": ["authorization", "x-api-key"],
    "export_interval_ms": 10000
  },
  "healthcheck": { "path": "/health", "interval_s": 15, "timeout_s": 3, "unhealthy_threshold": 3 }
}"""

HERMES_SNIPPET = """class CheckpointStore:
    def __init__(self, root: Path, max_entries: int = 32) -> None:
        self._root = root
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: Dict[str, Tuple[float, Path]] = {}

    def put(self, key: str, payload: bytes) -> Path:
        if not key:
            raise ValueError("key must be non-empty")
        dst = self._root / f"{key}.bin"
        tmp = self._root / f"{key}.bin.tmp"
        with self._lock:
            self._root.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(payload)
            tmp.replace(dst)
            self._entries[key] = (time.monotonic(), dst)
            self._evict_locked()
        return dst

    def get(self, key: str) -> Optional[bytes]:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            _, path = item
            if not path.exists():
                self._entries.pop(key, None)
                return None
            self._entries[key] = (time.monotonic(), path)
            return path.read_bytes()

    def _evict_locked(self) -> None:
        while len(self._entries) > self._max_entries:
            oldest_key = min(self._entries.items(), key=lambda kv: kv[1][0])[0]
            _, path = self._entries.pop(oldest_key)
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
"""

AGENTIC_SUITE = [
    ("py_refactor", d0.CODE_EDIT_PROMPT),
    (
        "json_patch",
        [
            {
                "role": "user",
                "content": (
                    "Update the JSON config below with these 3 changes ONLY: "
                    "(1) change `version` to `\"2.5.0\"`, "
                    "(2) change `coder-primary` `ttl_seconds` to `900`, "
                    "(3) change `telemetry.log_level` to `\"debug\"`. "
                    "Output ONLY the complete updated JSON in a single ```json code block.\n\n```json\n"
                    + JSON_CFG
                    + "\n```"
                ),
            }
        ],
    ),
    (
        "hermes_tool_echo",
        [
            {
                "role": "user",
                "content": (
                    "Apply the following review fix to `CheckpointStore`: add a method `delete(self, key: str) -> bool` "
                    "that removes the entry and unlinks the file under `self._lock`, and keep every other line identical. "
                    "Output ONLY the complete updated class inside a single ```python code block.\n\n```python\n"
                    + HERMES_SNIPPET
                    + "\n```"
                ),
            }
        ],
    ),
]


def run_leg(name: str, spec_args: List[str], extra_env: Dict[str, str], out_dir: Path, base_shas: Optional[Dict[str, str]]) -> Dict:
    lp = out_dir / f"spec_{name}.log"
    rec: Dict = {"name": name, "spec_args": spec_args, "ok": False}
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    try:
        srv = d0.TrackedServer(spec_args + ["-lv", "4"], lp, extra_env=extra_env, abort_vram_mib=32300.0)
    except Exception as e:
        rec["error"] = str(e)[:600]
        rec["idle_after_mib"] = round(d0.read_vram_mib(), 1)
        print(f"  [{name}] STARTUP FAIL: {rec['error'][:200]}", flush=True)
        return rec
    try:
        srv.chat([{"role": "user", "content": "Say ready."}], 8, 0.0, 42, extra, 120)
        shas: Dict[str, str] = {}
        ce_items = []
        m0 = srv.metrics()
        for cname, msgs in AGENTIC_SUITE:
            r = srv.chat(msgs, 512, 0.0, 42, extra, 300)
            tim = r.get("timings", {}) or {}
            txt = r["choices"][0]["message"].get("content") or ""
            sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            shas[cname] = sha
            ce_items.append({
                "prompt": cname,
                "pred_n": tim.get("predicted_n"),
                "eval_ms": round(float(tim.get("predicted_ms", 0.0) or 0.0), 1),
                "tg_tps": round(float(tim.get("predicted_per_second", 0.0) or 0.0), 2),
                "draft_n": tim.get("draft_n"),
                "draft_n_accepted": tim.get("draft_n_accepted"),
                "sha_match": (base_shas.get(cname) == sha) if base_shas else True,
            })
        m1 = srv.metrics()
        c5_items = []
        for pname, msgs in d0.PROMPTS:
            r = srv.chat(msgs, 256, 0.0, 42, extra, 240)
            tim = r.get("timings", {}) or {}
            txt = r["choices"][0]["message"].get("content") or ""
            sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            shas[pname] = sha
            c5_items.append({
                "prompt": pname,
                "pred_n": tim.get("predicted_n"),
                "tg_tps": round(float(tim.get("predicted_per_second", 0.0) or 0.0), 2),
                "draft_n": tim.get("draft_n"),
                "draft_n_accepted": tim.get("draft_n_accepted"),
                "sha_match": (base_shas.get(pname) == sha) if base_shas else True,
            })
        m2 = srv.metrics()

        ce_dt = m1.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0) - m0.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0)
        ce_acc = m1.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0) - m0.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0)
        ce_dr = m1.get("llamacpp:spec_decode_num_drafts_total", 0.0) - m0.get("llamacpp:spec_decode_num_drafts_total", 0.0)
        c5_dt = m2.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0) - m1.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0)
        c5_acc = m2.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0) - m1.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0)
        ce_mean = sum(x["tg_tps"] for x in ce_items) / len(ce_items)
        c5_mean = sum(x["tg_tps"] for x in c5_items) / len(c5_items)
        rec.update({
            "ok": True,
            "ce_mean_tg_tps": round(ce_mean, 2),
            "ce_drafts": ce_dr,
            "ce_draft_tokens": ce_dt,
            "ce_accepted": ce_acc,
            "ce_accept_rate": round(ce_acc / ce_dt, 4) if ce_dt > 0 else 0.0,
            "ce_sha_matches": sum(1 for x in ce_items if x["sha_match"]),
            "ce_items": ce_items,
            "c5_mean_tg_tps": round(c5_mean, 2),
            "c5_draft_tokens": c5_dt,
            "c5_accepted": c5_acc,
            "c5_sha_matches": sum(1 for x in c5_items if x["sha_match"]),
            "c5_items": c5_items,
            "shas": shas,
        })
    except Exception as e:
        rec["error"] = str(e)[:600]
    finally:
        srv.stop()
    rec["telemetry"] = srv.telemetry()
    pat = re.compile(r"n_rs_seq|rs_replay|RS buffer|checkpoint|compute buffer|common_memory_breakdown|graph realloc", re.IGNORECASE)
    rec["mem_lines"] = [l for l in lp.read_text(errors="replace").splitlines() if pat.search(l)][:25]
    if rec.get("ok"):
        print(
            f"  [{name:18s}] ce={rec['ce_mean_tg_tps']:6.2f}t/s (acc={rec['ce_accepted']:.0f}/{rec['ce_draft_tokens']:.0f}, sha={rec['ce_sha_matches']}/3) "
            f"| c5={rec['c5_mean_tg_tps']:6.2f}t/s (acc={rec['c5_accepted']:.0f}/{rec['c5_draft_tokens']:.0f}, sha={rec['c5_sha_matches']}/5) "
            f"| vram={rec['telemetry']['peak_vram_mib']} swap={rec['telemetry']['proc_vmswap_mib']}",
            flush=True,
        )
    else:
        print(f"  [{name:18s}] ERROR: {rec.get('error','')[:200]}", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--mode", choices=["audit", "sweep"], default="sweep")
    args = ap.parse_args()

    d0.BIN_DIR = Path(args.bin_dir)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "audit":
        legs = [
            ("audit_m6", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "6", "--spec-ngram-mod-n-match", "16"]),
            ("audit_m8", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "8", "--spec-ngram-mod-n-match", "16"]),
        ]
    else:
        legs = [
            ("baseline", ["--spec-type", "none"]),
            ("mod_nm16_m6", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "6", "--spec-ngram-mod-n-match", "16"]),
            ("mod_nm16_m8", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "8", "--spec-ngram-mod-n-match", "16"]),
            ("mod_nm16_m12", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "12", "--spec-ngram-mod-n-match", "16"]),
            ("mod_nm24_m8", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "8", "--spec-ngram-mod-n-match", "24"]),
            ("mod_nm12_m3", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "2", "--spec-ngram-mod-n-max", "3", "--spec-ngram-mod-n-match", "12"]),
            ("mod_nm12_m8", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "8", "--spec-ngram-mod-n-match", "12"]),
            ("simple_n12_m8", ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "12", "--spec-ngram-simple-size-m", "8", "--spec-ngram-simple-min-hits", "1"]),
        ]
    out: Dict = {"bin_dir": args.bin_dir, "legs": {}}
    base_shas: Optional[Dict[str, str]] = None
    for name, sargs in legs:
        rec = run_leg(name, sargs, {}, out_path.parent, base_shas)
        if name == "baseline" and rec.get("ok"):
            base_shas = rec.get("shas")
        rec.pop("shas", None)
        out["legs"][name] = rec
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
