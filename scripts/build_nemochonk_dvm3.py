#!/usr/bin/env python3
"""Build NemoChonk tekken-num3 3-tier nested DVM3 draft vocabulary map (32K / 64K / 128K of 262,144).

Uses disjoint synthetic coding/JSON/SQL/Rust/C++/math/prose calibration prompts (zero held-out eval leakage).
Writes DVM3 binary format: b"DVM3" + <4I (n_full, n_128k, n_64k, n_32k) + <n_128k i (token IDs).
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
OUT_PATH = REPO_ROOT / "profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin"

N_TIER1 = 32768
N_TIER2 = 65536
N_TIER3 = 131072

CALIBRATION_PROMPTS: List[Tuple[str, str]] = [
    ("You are a concise software engineer. Return valid JSON only.",
     "Write a JSON object describing a binary search function in Python with keys signature, time_complexity, space_complexity, and edge_cases (array of 3 strings)."),
    ("You are a systems programmer.",
     "Explain lock-free SPSC ring buffer memory ordering in C++20 using std::atomic with memory_order_acquire and memory_order_release. Keep it under 220 words with a short code snippet."),
    ("You are a database architect.",
     "Write an SQL query using a CTE and window function ROW_NUMBER() to deduplicate events by (tenant_id, event_uuid) keeping the latest received_at timestamp, plus explain the composite index needed."),
    ("You are an API tool assistant.",
     "Produce a structured JSON tool call payload for searching flight schedules (origin SFO, destination NRT, depart_date 2026-05-14, passengers 2, cabin economy) and explain schema validation."),
    ("You are a numerical methods tutor.",
     "Derive the Newton-Raphson iteration for computing sqrt(x) and show 3 iterations starting from x0 = 2.0 for x = 5.0."),
    ("You are a Linux kernel and GPU performance engineer.",
     "Compare subgroup reductions versus shared memory barriers in Vulkan GLSL compute shaders for matrix-vector multiplication on Wave32 architectures."),
    ("You are a Rust developer.",
     "Show how to implement a small LRU cache struct in Rust using HashMap and VecDeque, handling capacity eviction cleanly."),
    ("You are a technical writer.",
     "Draft a brief incident postmortem template with sections: Summary, Timeline, Root Cause, Remediation, and Action Items."),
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
    punct = "{}[]()<>=+-*/%&|^~!:;.,'\"`\\@#$_?"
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


def collect_calib_counts() -> collections.Counter:
    counts = collections.Counter()
    log_path = REPO_ROOT / "runs/phase2/track2b/dvm3_calib_server.log"
    srv_args = [
        "-m", MODEL_IQ2, "--device", "Vulkan1", "-ngl", "999",
        "-c", "8192", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "none", "--jinja", "-fa", "on", "-b", "512", "-ub", "512",
    ]
    srv = start_server("vk", srv_args, log_path, port=18080, wait_timeout=360)
    try:
        for sys_p, usr_p in CALIBRATION_PROMPTS:
            res = srv.chat(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                max_tokens=384, temperature=0.0, seed=42, timeout_s=180,
            )
            msg = res["choices"][0]["message"]
            txt = (msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or "")
            body = json.dumps({"content": usr_p + "\n" + txt}).encode()
            req = urllib.request.Request("http://127.0.0.1:18080/tokenize", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                toks = json.loads(resp.read()).get("tokens", [])
            counts.update(toks)
    finally:
        srv.stop()
    return counts


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Reading tekken-num3 vocab from", MODEL_IQ2, flush=True)
    toks, ttypes = read_vocab(Path(MODEL_IQ2))
    n_full = len(toks)
    assert n_full == 262144, f"Expected 262144 vocab, got {n_full}"

    print("Collecting synthetic calibration token frequencies...", flush=True)
    counts = collect_calib_counts()
    print(f"Observed {len(counts)} unique tokens ({sum(counts.values())} total) in synthetic calibration.", flush=True)

    selected: List[int] = []
    seen = set()

    def add(tid: int, limit: int) -> None:
        if len(selected) < limit and 0 <= tid < n_full and tid not in seen:
            seen.add(tid)
            selected.append(tid)

    # 1. All control/special tokens + all 256 byte fallback tokens
    for tid in range(n_full):
        if ttypes[tid] != 1 or (1000 <= tid < 1256):
            add(tid, N_TIER3)
    n_fixed = len(selected)

    # 2. All tokens seen in synthetic calibration, ordered by frequency desc then token ID asc
    for tid, _cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        add(tid, N_TIER1)
    n_after_calib = len(selected)

    # 3. Pure ASCII tokens ordered by BPE rank (token ID asc) -> fill Tier 1 (32K)
    ascii_ids = [tid for tid in range(1256, n_full) if is_pure_ascii_token(toks[tid])]
    code_punct_ids = [tid for tid in ascii_ids if is_code_punct_token(toks[tid])]
    print(f"Pure ASCII tokens: {len(ascii_ids)} (code/punct: {len(code_punct_ids)})", flush=True)

    for tid in ascii_ids:
        add(tid, N_TIER1)
    for tid in range(1256, n_full):
        add(tid, N_TIER1)
    assert len(selected) == N_TIER1

    # 4. Fill Tier 2 (64K): remaining ASCII/code tokens first, then lowest BPE IDs
    for tid in code_punct_ids:
        add(tid, N_TIER2)
    for tid in ascii_ids:
        add(tid, N_TIER2)
    for tid in range(1256, n_full):
        add(tid, N_TIER2)
    assert len(selected) == N_TIER2

    # 5. Fill Tier 3 (128K): remaining lowest BPE IDs
    for tid in range(1256, n_full):
        add(tid, N_TIER3)
    assert len(selected) == N_TIER3
    assert len(set(selected)) == N_TIER3

    header = b"DVM3" + struct.pack("<4I", n_full, N_TIER3, N_TIER2, N_TIER1)
    payload = struct.pack(f"<{N_TIER3}i", *selected)
    OUT_PATH.write_bytes(header + payload)

    t1_set = set(selected[:N_TIER1])
    t2_set = set(selected[:N_TIER2])
    t3_set = set(selected)
    tot = max(sum(counts.values()), 1)
    cov1 = sum(c for k, c in counts.items() if k in t1_set) / tot
    cov2 = sum(c for k, c in counts.items() if k in t2_set) / tot
    cov3 = sum(c for k, c in counts.items() if k in t3_set) / tot
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")
    print(f"Fixed={n_fixed}, after_calib={n_after_calib}, tiers=({N_TIER1}, {N_TIER2}, {N_TIER3}) / {n_full}")
    print(f"Calibration token coverage: 32K={cov1*100:.2f}%, 64K={cov2*100:.2f}%, 128K={cov3*100:.2f}%")


if __name__ == "__main__":
    main()
