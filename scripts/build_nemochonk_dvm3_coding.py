#!/usr/bin/env python3
"""Build coding-calibrated 3-tier nested DVM3 draft vocabulary map (32K / 64K / 128K of 262,144).

Uses disjoint coding/JSON/SQL/Rust/C++/Go/TS/bash/diff/Vulkan source files and synthetic prompts
(zero overlap with Qualify10, Step 1B, spb40, or canon5). Writes a NEW file:
  profiles/draft_vocab_nemochonk_dvm3_coding.bin
Never overwrites profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin.
"""
from __future__ import annotations

import collections
import json
import struct
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase0_common import REPO_ROOT, start_server

MODEL_IQ2 = "/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
OUT_PATH = REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_coding.bin"

N_TIER1 = 32768
N_TIER2 = 65536
N_TIER3 = 131072

CORPUS_FILES = [
    REPO_ROOT / "llama.cpp/src/models/nemochonk.cpp",
    REPO_ROOT / "llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/hc_write_mix_read_rms_norm.comp",
    REPO_ROOT / "llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_base.glsl",
    REPO_ROOT / "llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan-types.h",
    REPO_ROOT / "llama.cpp/common/arg.cpp",
    REPO_ROOT / "llama.cpp/tools/server/server-common.cpp",
    REPO_ROOT / "scripts/phase0_common.py",
    REPO_ROOT / "handoff/phase5-prefill-itl-glue-quant-handoff/PHASE5_HANDOFF.md",
]

CALIBRATION_PROMPTS: List[Tuple[str, str]] = [
    ("You are a concise software engineer. Return valid JSON only.",
     "Write a JSON schema for an HTTP webhook retry policy with max_attempts, backoff_ms, jitter, and retryable_status_codes."),
    ("You are a systems programmer.",
     "Explain lock-free SPSC ring buffer memory ordering in C++20 using std::atomic with acquire/release and a short snippet."),
    ("You are a database architect.",
     "Write an SQL CTE using ROW_NUMBER() OVER (PARTITION BY ...) to deduplicate audit rows by (org_id, req_id)."),
    ("You are a Rust developer.",
     "Show an idiomatic Rust Result<T, E> error enum with thiserror-style Display and From impls for parsing config files."),
    ("You are a Go backend engineer.",
     "Write a Go context-aware worker pool using channels and sync.WaitGroup with graceful shutdown."),
    ("You are a TypeScript developer.",
     "Write a strict TypeScript generic Result<T, E> discriminated union with map and unwrapOr helpers."),
    ("You are a Linux/bash SRE.",
     "Show a safe bash script using set -euo pipefail, trap cleanup, mktemp, and jq to filter JSONL logs."),
    ("You are a Python debugging engineer.",
     "Explain how to fix a mutable default argument bug and a late-binding closure bug in Python dataclasses and list comprehensions."),
    ("You are a compiler/GPU engineer.",
     "Compare subgroupAdd versus shared-memory tree reduction in GLSL Wave32 compute shaders, including bank conflicts."),
    ("You are an API engineer.",
     "Draft a unified git diff patch adding request timeout validation and structured error JSON to a REST handler."),
]

def gpt2_bytes_to_unicode() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

UNICODE_TO_BYTE = gpt2_bytes_to_unicode()

def is_pure_ascii_token(tok: str) -> bool:
    try:
        raw = bytes(UNICODE_TO_BYTE[ch] for ch in tok)
    except KeyError:
        return False
    return all(b < 128 for b in raw)

def is_code_punct_token(tok: str) -> bool:
    try:
        raw = bytes(UNICODE_TO_BYTE[ch] for ch in tok)
    except KeyError:
        return False
    if not all(32 <= b < 127 or b in (9, 10, 13) for b in raw):
        return False
    text = raw.decode("ascii")
    punct = "{}[]()<>=+-*/%&|^~!:;.,\x27\"`\\@#$_?"
    return any(ch in punct for ch in text)

def read_vocab(gguf_path: Path) -> Tuple[List[str], List[int]]:
    sys.path.insert(0, str(REPO_ROOT / "llama.cpp/gguf-py"))
    from gguf import GGUFReader
    r = GGUFReader(str(gguf_path))
    toks = [bytes(r.fields["tokenizer.ggml.tokens"].parts[i]).decode("utf-8", errors="replace")
            for i in r.fields["tokenizer.ggml.tokens"].data]
    ttypes = [int(r.fields["tokenizer.ggml.token_type"].parts[i][0])
              for i in r.fields["tokenizer.ggml.token_type"].data]
    return toks, ttypes

def tokenize_text(text: str) -> List[int]:
    body = json.dumps({"content": text}).encode()
    req = urllib.request.Request("http://127.0.0.1:18080/tokenize", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read()).get("tokens", [])

def collect_calib_counts() -> collections.Counter:
    counts = collections.Counter()
    log_path = REPO_ROOT / "runs/phase5/track5c/dvm3_coding_calib.log"
    srv_args = [
        "-m", MODEL_IQ2, "--device", "Vulkan1", "-ngl", "999",
        "-c", "8192", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "512", "-ub", "512",
    ]
    srv = start_server("vk", srv_args, log_path, port=18080, wait_timeout=360)
    try:
        # 1. Real source corpus files (capped to 40 KB each)
        for fp in CORPUS_FILES:
            if fp.exists():
                chunk = fp.read_text(errors="replace")[:40000]
                counts.update(tokenize_text(chunk))
        # 2. Generated model outputs (captures reasoning + markdown + code formatting tokens)
        for sys_p, usr_p in CALIBRATION_PROMPTS:
            res = srv.chat(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                max_tokens=384, temperature=0.0, seed=42, timeout_s=180,
            )
            msg = res["choices"][0]["message"]
            txt = (msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or "")
            counts.update(tokenize_text(usr_p + "\n" + txt))
    finally:
        srv.stop()
    return counts

def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    toks, ttypes = read_vocab(Path(MODEL_IQ2))
    n_full = len(toks)
    assert n_full == 262144

    print("Collecting coding-calibrated token frequencies...", flush=True)
    counts = collect_calib_counts()
    print(f"Observed {len(counts)} unique tokens ({sum(counts.values())} total).", flush=True)

    selected: List[int] = []
    seen = set()

    def add(tid: int, limit: int) -> None:
        if len(selected) < limit and 0 <= tid < n_full and tid not in seen:
            seen.add(tid)
            selected.append(tid)

    # 1. Special/control + 256 byte fallback tokens
    for tid in range(n_full):
        if ttypes[tid] != 1 or (1000 <= tid < 1256):
            add(tid, N_TIER3)
    n_fixed = len(selected)

    # 2. Observed coding/source tokens by frequency desc, ID asc (fill up to Tier 1)
    for tid, _cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        add(tid, N_TIER1)
    n_after_calib = len(selected)

    # 3. Prioritize code/punct ASCII tokens in Tier 1, then remaining ASCII, then lowest BPE IDs
    ascii_ids = [tid for tid in range(1256, n_full) if is_pure_ascii_token(toks[tid])]
    code_punct_ids = [tid for tid in ascii_ids if is_code_punct_token(toks[tid])]
    for tid in code_punct_ids:
        add(tid, N_TIER1)
    for tid in ascii_ids:
        add(tid, N_TIER1)
    for tid in range(1256, n_full):
        add(tid, N_TIER1)
    assert len(selected) == N_TIER1

    # 4. Tier 2 (64K): remaining observed, code/punct, ASCII, lowest IDs
    for tid, _cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        add(tid, N_TIER2)
    for tid in code_punct_ids:
        add(tid, N_TIER2)
    for tid in ascii_ids:
        add(tid, N_TIER2)
    for tid in range(1256, n_full):
        add(tid, N_TIER2)
    assert len(selected) == N_TIER2

    # 5. Tier 3 (128K): remaining lowest BPE IDs
    for tid in range(1256, n_full):
        add(tid, N_TIER3)
    assert len(selected) == N_TIER3

    header = b"DVM3" + struct.pack("<4I", n_full, N_TIER3, N_TIER2, N_TIER1)
    payload = struct.pack(f"<{N_TIER3}i", *selected)
    OUT_PATH.write_bytes(header + payload)

    t1, t2, t3 = set(selected[:N_TIER1]), set(selected[:N_TIER2]), set(selected)
    tot = max(sum(counts.values()), 1)
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")
    print(f"Fixed={n_fixed}, after_calib={n_after_calib}, code_punct={len(code_punct_ids)}, ascii={len(ascii_ids)}")
    print(f"Calibration coverage: 32K={sum(c for k,c in counts.items() if k in t1)/tot*100:.2f}%, "
          f"64K={sum(c for k,c in counts.items() if k in t2)/tot*100:.2f}%, "
          f"128K={sum(c for k,c in counts.items() if k in t3)/tot*100:.2f}%")

if __name__ == "__main__":
    main()
