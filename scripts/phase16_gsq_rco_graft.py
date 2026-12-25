#!/usr/bin/env python3
"""Phase 16 GSQ-RCO offline inspection, HTTP-Range slicing, streaming GGUF grafting, and verification.

Targets:
  https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF

Subcommands (zero GPU usage):
  inspect   --donors IQ2_S,IQ2_XS,IQ3_XXS,IQ2_XXS --out <manifest.json>
  mtp-diff  [--local-mtp <path>] [--out <diff.json>]
  fetch     --recipe <name> --slices-dir <dir> [--manifest <json>] [--override tensor=DONOR ...] [--fetch-base <path>] [--base-donor <DONOR>]
  graft     --base <base.gguf> --recipe <name> --slices-dir <dir> --out <out.gguf> [--override tensor=DONOR ...] [--quantize-wab-q8_0] [--graft-q5k-lmhead <donor.gguf>]
  verify    --base <base.gguf> --gguf <out.gguf> --recipe <name> [--override tensor=DONOR ...] [--expect-wab-q8_0] [--expect-q5k-lmhead]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HF_REPO_BASE = "https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/main"

DONORS: Dict[str, str] = {
    "IQ2_S": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf",
    "IQ2_XS": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf",
    "IQ2_XXS": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf",
    "IQ3_XXS": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf",
    "IQ3_S": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf",
    "MTP_MXFP4": "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
}

HEADER_FETCH_BYTES = 20 * 1024 * 1024
HEADER_FETCH_FALLBACK_BYTES = 32 * 1024 * 1024
GGUF_ALIGN = 32
CHUNK = 64 * 1024 * 1024
USER_AGENT = "mistral5-nano-opt/phase16"

# Fallback GGML quantization table: ttype_int -> (name, block_size, type_size_bytes)
GGML_TYPE_INFO: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}


def _try_merge_gguf_py() -> None:
    """Merge live llama.cpp/gguf-py quant definitions when present (e.g. on DISIRI)."""
    candidates = []
    env_p = os.environ.get("GGUF_PY_PATH")
    if env_p:
        candidates.append(Path(env_p))
    candidates.append(Path(__file__).resolve().parent.parent / "llama.cpp" / "gguf-py")
    candidates.append(Path("/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp/gguf-py"))

    for cand in candidates:
        if cand.is_dir():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            try:
                from gguf import GGMLQuantizationType, GGML_QUANT_SIZES  # type: ignore

                for qt in GGMLQuantizationType:
                    if qt in GGML_QUANT_SIZES:
                        bs, ts = GGML_QUANT_SIZES[qt]
                        GGML_TYPE_INFO[int(qt)] = (qt.name, int(bs), int(ts))
                return
            except Exception:
                continue


_try_merge_gguf_py()

GGML_NAME_TO_TYPE: Dict[str, int] = {name: tid for tid, (name, _, _) in GGML_TYPE_INFO.items()}
TTYPE_Q8_0 = GGML_NAME_TO_TYPE["Q8_0"]
TTYPE_Q5_K = GGML_NAME_TO_TYPE["Q5_K"]
TTYPE_BF16 = GGML_NAME_TO_TYPE["BF16"]


# Verified built-in recipes against ISTA-DASLab IQ2_S / IQ2_XS / IQ3_XXS .rco-allocation.txt
# overrides: tensor_name -> (donor_key, expected_type_name_or_None)
RECIPES: Dict[str, dict] = {
    "iq2s_trim_r1": {
        "base_donor": "IQ2_S",
        "description": "Trim 3 non-monotonic RCO anomalies where IQ3_XXS used lower quant than IQ2_S (-312.0 MiB -> ~30,606 MiB GPU weights)",
        "overrides": {
            "blk.25.ffn_up_exps.weight": ("IQ2_XS", "IQ2_S"),      # IQ3_S -> IQ2_S   (-168 MiB)
            "blk.36.ffn_up_exps.weight": ("IQ2_XS", "IQ3_XXS"),    # IQ3_S -> IQ3_XXS (-72 MiB)
            "blk.12.ffn_down_exps.weight": ("IQ3_XXS", "IQ3_XXS"), # IQ3_S -> IQ3_XXS (-72 MiB)
        },
    },
    "iq2s_trim_r2": {
        "base_donor": "IQ2_S",
        "description": "r1 + 3 mid-layer up_exps IQ3_XXS->IQ2_S trims (-600.0 MiB -> ~30,318 MiB GPU weights; comfortable 2x64K d=0 headroom)",
        "overrides": {
            "blk.25.ffn_up_exps.weight": ("IQ2_XS", "IQ2_S"),
            "blk.36.ffn_up_exps.weight": ("IQ2_XS", "IQ3_XXS"),
            "blk.12.ffn_down_exps.weight": ("IQ3_XXS", "IQ3_XXS"),
            "blk.17.ffn_up_exps.weight": ("IQ2_XS", "IQ2_S"),      # IQ3_XXS -> IQ2_S (-96 MiB)
            "blk.23.ffn_up_exps.weight": ("IQ2_XS", "IQ2_S"),      # IQ3_XXS -> IQ2_S (-96 MiB)
            "blk.24.ffn_up_exps.weight": ("IQ2_XS", "IQ2_S"),      # IQ3_XXS -> IQ2_S (-96 MiB)
        },
    },
    "iq2s_trim_r3": {
        "base_donor": "IQ2_S",
        "description": "r2 + 3 late up_exps trims (-960.0 MiB -> ~29,958 MiB GPU weights; room for optional Q5_K lm_head +120 MiB)",
        "overrides": {
            "blk.25.ffn_up_exps.weight": ("IQ2_XS", "IQ2_S"),
            "blk.36.ffn_up_exps.weight": ("IQ2_XS", "IQ3_XXS"),
            "blk.12.ffn_down_exps.weight": ("IQ3_XXS", "IQ3_XXS"),
            "blk.17.ffn_up_exps.weight": ("IQ2_XS", "IQ2_S"),
            "blk.23.ffn_up_exps.weight": ("IQ2_XS", "IQ2_S"),
            "blk.24.ffn_up_exps.weight": ("IQ2_XS", "IQ2_S"),
            "blk.19.ffn_up_exps.weight": ("IQ2_XS", "IQ2_S"),      # IQ3_XXS -> IQ2_S (-96 MiB)
            "blk.27.ffn_up_exps.weight": ("IQ2_XS", "IQ2_S"),      # IQ3_XXS -> IQ2_S (-96 MiB)
            "blk.37.ffn_up_exps.weight": ("IQ2_XS", "IQ2_S"),      # IQ3_S -> IQ2_S   (-168 MiB)
        },
    },
    "iq2xs_plus": {
        "base_donor": "IQ2_XS",
        "description": "Regime B 2x64K+MTP candidate: fix blk.3/4/5 IQ1_M cliff using IQ2_S slices, offset mid/late up/down (+156.0 MiB -> ~28,251 MiB GPU weights)",
        "overrides": {
            # Upgrades from IQ2_S
            "blk.3.ffn_up_exps.weight": ("IQ2_S", "IQ3_XXS"),      # IQ2_XXS -> IQ3_XXS (+192 MiB)
            "blk.3.ffn_down_exps.weight": ("IQ2_S", "IQ3_XXS"),    # IQ1_M -> IQ3_XXS   (+252 MiB)
            "blk.4.ffn_down_exps.weight": ("IQ2_S", "IQ2_XXS"),    # IQ1_M -> IQ2_XXS   (+60 MiB)
            "blk.5.ffn_down_exps.weight": ("IQ2_S", "IQ2_XS"),     # IQ1_M -> IQ2_XS    (+108 MiB)
            # Offsets from IQ2_S
            "blk.9.ffn_up_exps.weight": ("IQ2_S", "IQ2_XS"),       # IQ2_S -> IQ2_XS    (-48 MiB)
            "blk.13.ffn_up_exps.weight": ("IQ2_S", "IQ2_S"),       # IQ3_S -> IQ2_S     (-168 MiB)
            "blk.17.ffn_down_exps.weight": ("IQ2_S", "IQ2_XXS"),   # IQ2_XS -> IQ2_XXS  (-48 MiB)
            "blk.22.ffn_up_exps.weight": ("IQ2_S", "IQ2_S"),       # IQ3_XXS -> IQ2_S   (-96 MiB)
            "blk.29.ffn_up_exps.weight": ("IQ2_S", "IQ2_S"),       # IQ3_XXS -> IQ2_S   (-96 MiB)
        },
    },
    "custom": {
        "base_donor": None,
        "description": "Custom recipe driven purely by --override tensor_name=DONOR_KEY flags",
        "overrides": {},
    },
}


def donor_url(donor_key: str) -> str:
    if donor_key not in DONORS:
        raise ValueError(f"Unknown donor key {donor_key!r}; expected one of {sorted(DONORS)}")
    return f"{HF_REPO_BASE}/{DONORS[donor_key]}"


def type_info(ttype_int: int) -> Tuple[str, int, int]:
    if ttype_int not in GGML_TYPE_INFO:
        raise ValueError(f"Unknown GGML ttype id {ttype_int}; set GGUF_PY_PATH to llama.cpp/gguf-py")
    return GGML_TYPE_INFO[ttype_int]


def tensor_nbytes(ttype_int: int, dims: Tuple[int, ...]) -> int:
    name, block_size, type_size = type_info(ttype_int)
    if not dims:
        raise ValueError(f"Empty tensor dims for type {name}")
    if dims[0] % block_size != 0:
        raise AssertionError(f"dim0={dims[0]} not divisible by block_size={block_size} for {name}")
    n_elems = 1
    for d in dims:
        n_elems *= d
    if n_elems % block_size != 0:
        raise AssertionError(f"n_elems={n_elems} not divisible by block_size={block_size} for {name}")
    return (n_elems // block_size) * type_size


def align_up(x: int, a: int = GGUF_ALIGN) -> int:
    rem = x % a
    return x if rem == 0 else x + (a - rem)


def read_str(f) -> Tuple[bytes, str]:
    raw_len = f.read(8)
    if len(raw_len) != 8:
        raise EOFError("Short read in read_str length")
    (n,) = struct.unpack("<Q", raw_len)
    s = f.read(n)
    if len(s) != n:
        raise EOFError(f"Short read in read_str body: got {len(s)}/{n}")
    return raw_len + s, s.decode("utf-8")


def skip_val(f, vtype: int) -> None:
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in sizes:
        b = f.read(sizes[vtype])
        if len(b) != sizes[vtype]:
            raise EOFError("Short read in skip_val")
    elif vtype == 8:
        raw_n = f.read(8)
        if len(raw_n) != 8:
            raise EOFError("Short read in skip_val string len")
        (n,) = struct.unpack("<Q", raw_n)
        pos = f.tell()
        f.seek(n, io.SEEK_CUR)
        if f.tell() - pos != n:
            raise EOFError("Short read in skip_val string body")
    elif vtype == 9:
        raw = f.read(12)
        if len(raw) != 12:
            raise EOFError("Short read in skip_val array hdr")
        elem_t, n = struct.unpack("<IQ", raw)
        if elem_t in sizes:
            skip_bytes = sizes[elem_t] * n
            pos = f.tell()
            f.seek(skip_bytes, io.SEEK_CUR)
            if f.tell() - pos != skip_bytes:
                raise EOFError("Short read in skip_val array body")
        else:
            for _ in range(n):
                skip_val(f, elem_t)
    else:
        raise ValueError(f"Unknown GGUF value type {vtype}")


def parse_gguf_stream(f) -> Tuple[bytes, List[dict], int, int]:
    alignment = GGUF_ALIGN
    hdr = f.read(24)
    if len(hdr) != 24:
        raise EOFError("Short read in GGUF header")
    magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", hdr)
    if magic != b"GGUF" or version != 3:
        raise AssertionError(f"Bad GGUF header: magic={magic!r} version={version}")
    for _ in range(n_kv):
        _, key = read_str(f)
        raw_vt = f.read(4)
        if len(raw_vt) != 4:
            raise EOFError("Short read in KV vtype")
        (vtype,) = struct.unpack("<I", raw_vt)
        if key == "general.alignment" and vtype == 4:
            raw_a = f.read(4)
            if len(raw_a) != 4:
                raise EOFError("Short read in general.alignment")
            (alignment,) = struct.unpack("<I", raw_a)
        else:
            skip_val(f, vtype)
    kv_end = f.tell()
    f.seek(0)
    header_kv_bytes = f.read(kv_end)
    if len(header_kv_bytes) != kv_end:
        raise EOFError("Short read rereading header_kv_bytes")
    tensors: List[dict] = []
    for _ in range(n_tensors):
        raw_name, name = read_str(f)
        raw_nd = f.read(4)
        if len(raw_nd) != 4:
            raise EOFError("Short read in n_dims")
        (n_dims,) = struct.unpack("<I", raw_nd)
        raw_dims = f.read(8 * n_dims)
        if len(raw_dims) != 8 * n_dims:
            raise EOFError("Short read in dims")
        dims = struct.unpack(f"<{n_dims}Q", raw_dims)
        raw_to = f.read(12)
        if len(raw_to) != 12:
            raise EOFError("Short read in ttype/offset")
        ttype, offset = struct.unpack("<IQ", raw_to)
        tname, _, _ = type_info(ttype)
        nbytes = tensor_nbytes(ttype, dims)
        tensors.append({
            "name": name,
            "raw_name": raw_name,
            "n_dims": n_dims,
            "raw_dims": raw_dims,
            "dims": dims,
            "ttype": ttype,
            "type": tname,
            "offset": offset,
            "n_bytes": nbytes,
        })
    data_start = align_up(f.tell(), alignment)
    for t in tensors:
        t["abs_start"] = data_start + t["offset"]
        t["abs_end"] = t["abs_start"] + t["n_bytes"] - 1
    return header_kv_bytes, tensors, data_start, alignment


def parse_gguf_raw(path: Path) -> Tuple[bytes, List[dict], int, int]:
    with path.open("rb") as f:
        return parse_gguf_stream(f)


def fetch_range_bytes(url: str, start: int, end_inclusive: int) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end_inclusive}",
            "User-Agent": USER_AGENT,
        },
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        if resp.status not in (200, 206):
            raise RuntimeError(f"Unexpected HTTP status {resp.status} for {url}")
        data = resp.read()
    expected = end_inclusive - start + 1
    if len(data) != expected:
        raise RuntimeError(f"Range read short for {url}: got {len(data)}/{expected}")
    return data


def parse_remote_header(donor_key: str) -> dict:
    url = donor_url(donor_key)
    hdr_bytes = fetch_range_bytes(url, 0, HEADER_FETCH_BYTES - 1)
    try:
        _, tensors, data_start, alignment = parse_gguf_stream(io.BytesIO(hdr_bytes))
    except EOFError:
        hdr_bytes = fetch_range_bytes(url, 0, HEADER_FETCH_FALLBACK_BYTES - 1)
        _, tensors, data_start, alignment = parse_gguf_stream(io.BytesIO(hdr_bytes))
    serial_tensors = []
    gpu_bytes = 0
    embd_bytes = 0
    type_counts: Dict[str, int] = {}
    for t in tensors:
        tn = t["type"]
        type_counts[tn] = type_counts.get(tn, 0) + 1
        if t["name"] == "token_embd.weight":
            embd_bytes += t["n_bytes"]
        else:
            gpu_bytes += t["n_bytes"]
        serial_tensors.append({
            "name": t["name"],
            "dims": list(t["dims"]),
            "ttype": t["ttype"],
            "type": tn,
            "rel_offset": t["offset"],
            "abs_start": t["abs_start"],
            "abs_end": t["abs_end"],
            "n_bytes": t["n_bytes"],
        })
    return {
        "donor_key": donor_key,
        "filename": DONORS[donor_key],
        "url": url,
        "n_tensors": len(tensors),
        "data_start": data_start,
        "alignment": alignment,
        "gpu_weight_bytes": gpu_bytes,
        "gpu_weight_mib": round(gpu_bytes / (1024 * 1024), 2),
        "embd_bytes": embd_bytes,
        "embd_mib": round(embd_bytes / (1024 * 1024), 2),
        "type_counts": dict(sorted(type_counts.items())),
        "tensors": serial_tensors,
    }


def is_wab_tensor(name: str) -> bool:
    return name.startswith("blk.") and (name.endswith(".ssm_alpha.weight") or name.endswith(".ssm_beta.weight"))


def quantize_bf16_to_q8_0(raw_bf16: bytes) -> bytes:
    """Exact GGML quantize_row_q8_0_ref conversion from packed BF16 bytes to Q8_0 blocks."""
    if len(raw_bf16) % 64 != 0:
        raise ValueError(f"BF16 byte length {len(raw_bf16)} is not a multiple of 64 (32 elems/block)")
    n_blocks = len(raw_bf16) // 64
    out = bytearray(n_blocks * 34)
    out_off = 0
    for off in range(0, len(raw_bf16), 64):
        u16s = struct.unpack_from("<32H", raw_bf16, off)
        vals = struct.unpack("<32f", struct.pack("<32I", *(u << 16 for u in u16s)))
        amax = 0.0
        for x in vals:
            ax = abs(x)
            if ax > amax:
                amax = ax
        d = amax / 127.0
        inv_d = (1.0 / d) if d != 0.0 else 0.0
        qs = []
        for x in vals:
            v = x * inv_d
            if v >= 0.0:
                q = int(math.floor(v + 0.5))
            else:
                q = -int(math.floor(-v + 0.5))
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            qs.append(q)
        struct.pack_into("<e32b", out, out_off, d, *qs)
        out_off += 34
    return bytes(out)


def parse_override_arg(spec: str) -> Tuple[str, str]:
    if "=" not in spec:
        raise ValueError(f"Invalid --override {spec!r}; expected tensor_name=DONOR_KEY")
    tname, donor_key = spec.split("=", 1)
    tname = tname.strip()
    donor_key = donor_key.strip()
    if not tname or donor_key not in DONORS:
        raise ValueError(f"Invalid --override {spec!r}; donor must be one of {sorted(DONORS)}")
    return tname, donor_key


def resolve_overrides(recipe_name: str, override_args: List[str]) -> Dict[str, Tuple[str, Optional[str]]]:
    if recipe_name not in RECIPES:
        raise ValueError(f"Unknown recipe {recipe_name!r}; expected one of {sorted(RECIPES)}")
    resolved: Dict[str, Tuple[str, Optional[str]]] = dict(RECIPES[recipe_name]["overrides"])
    for spec in override_args:
        tname, donor_key = parse_override_arg(spec)
        resolved[tname] = (donor_key, None)
    return resolved


def slice_filename(donor_key: str, tensor_name: str) -> str:
    if "/" in tensor_name or "\\" in tensor_name or ".." in tensor_name:
        raise ValueError(f"Unsafe tensor name for slice file: {tensor_name!r}")
    return f"{donor_key}__{tensor_name}.bin"


def download_range_curl(url: str, start: int, end_inclusive: int, out_path: Path, n_bytes: int) -> None:
    if out_path.exists() and out_path.stat().st_size == n_bytes:
        print(f"SKIP {out_path.name} (already {n_bytes} B)", flush=True)
        return
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    for attempt in range(1, 6):
        cur = tmp_path.stat().st_size if tmp_path.exists() else 0
        if cur == n_bytes:
            tmp_path.rename(out_path)
            return
        if cur > n_bytes:
            tmp_path.unlink()
            cur = 0
        req_start = start + cur
        mode = "ab" if cur > 0 else "wb"
        t0 = time.time()
        cmd = [
            "curl", "-sS", "-L", "--fail", "--retry", "5", "--retry-delay", "3",
            "--connect-timeout", "30", "--speed-limit", "10240", "--speed-time", "30",
            "-A", USER_AGENT,
            "-r", f"{req_start}-{end_inclusive}",
            "-o", str(tmp_path) if cur == 0 else "-",
            url,
        ]
        try:
            if cur == 0:
                subprocess.run(cmd, check=True)
            else:
                with tmp_path.open(mode) as fo:
                    subprocess.run(cmd, stdout=fo, check=True)
        except subprocess.CalledProcessError as e:
            print(f"  attempt {attempt} failed for {out_path.name}: {e}", flush=True)
            time.sleep(3 * attempt)
            continue
        got = tmp_path.stat().st_size
        if got == n_bytes:
            dt = max(time.time() - t0, 1e-6)
            print(
                f"OK   {out_path.name}: {n_bytes / (1024 * 1024):.1f} MiB "
                f"in {dt:.1f}s ({(n_bytes - cur) / (1024 * 1024) / dt:.1f} MiB/s)",
                flush=True,
            )
            tmp_path.rename(out_path)
            return
        print(f"  attempt {attempt} short read {out_path.name}: {got}/{n_bytes}", flush=True)
        time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {out_path.name} ({n_bytes} B)")


def download_full_curl(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    cmd = [
        "curl", "-L", "--fail", "--retry", "5", "--retry-delay", "3",
        "--connect-timeout", "30", "-C", "-",
        "-A", USER_AGENT,
        "-o", str(tmp_path),
        url,
    ]
    print(f"Downloading full file -> {out_path} (resumable via .part)", flush=True)
    subprocess.run(cmd, check=True)
    tmp_path.rename(out_path)
    print(f"OK   {out_path.name}: {out_path.stat().st_size / (1024 ** 3):.3f} GiB", flush=True)


def copy_range(src_f, src_off: int, n_bytes: int, dst_f) -> None:
    src_f.seek(src_off)
    rem = n_bytes
    while rem > 0:
        b = src_f.read(min(CHUNK, rem))
        if not b:
            raise EOFError(f"Short read at offset {src_off}, remaining={rem}")
        dst_f.write(b)
        rem -= len(b)


def hash_slice(f, off: int, n_bytes: int) -> str:
    h = hashlib.sha256()
    f.seek(off)
    rem = n_bytes
    while rem > 0:
        b = f.read(min(CHUNK, rem))
        if not b:
            raise EOFError(f"Short read in hash_slice at offset {off}, remaining={rem}")
        h.update(b)
        rem -= len(b)
    return h.hexdigest()


def cmd_inspect(args: argparse.Namespace) -> None:
    donor_keys = [k.strip() for k in args.donors.split(",") if k.strip()]
    for k in donor_keys:
        if k not in DONORS:
            raise ValueError(f"Unknown donor {k!r}; expected one of {sorted(DONORS)}")
    donors_info: Dict[str, dict] = {}
    for k in donor_keys:
        print(f"Fetching remote header for {k} ({DONORS[k]})...", flush=True)
        info = parse_remote_header(k)
        donors_info[k] = info
        print(
            f"  {k:8s}: n_tensors={info['n_tensors']} data_start={info['data_start']} "
            f"gpu={info['gpu_weight_mib']:.1f} MiB embd={info['embd_mib']:.1f} MiB",
            flush=True,
        )

    recipes_summary: Dict[str, dict] = {}
    print("\n=== Recipe Delta Summary (vs base donor) ===", flush=True)
    for rname, rcfg in RECIPES.items():
        base_k = rcfg["base_donor"]
        if not base_k or base_k not in donors_info:
            continue
        overrides = rcfg["overrides"]
        if not all(dk in donors_info for dk, _ in overrides.values()):
            continue
        base_map = {t["name"]: t for t in donors_info[base_k]["tensors"]}
        delta_bytes = 0
        details = []
        for tname, (dk, exp_type) in sorted(overrides.items()):
            donor_map = {t["name"]: t for t in donors_info[dk]["tensors"]}
            bt = base_map[tname]
            dt = donor_map[tname]
            if exp_type and dt["type"] != exp_type:
                raise AssertionError(
                    f"Recipe {rname} {tname}: expected {dk} type {exp_type}, got {dt['type']}"
                )
            if dt["dims"] != bt["dims"]:
                raise AssertionError(
                    f"Recipe {rname} {tname}: dims mismatch {dt['dims']} != {bt['dims']}"
                )
            d_bytes = dt["n_bytes"] - bt["n_bytes"]
            delta_bytes += d_bytes
            details.append({
                "tensor": tname,
                "from_type": bt["type"],
                "to_donor": dk,
                "to_type": dt["type"],
                "delta_mib": round(d_bytes / (1024 * 1024), 2),
            })
        est_gpu_mib = (donors_info[base_k]["gpu_weight_bytes"] + delta_bytes) / (1024 * 1024)
        recipes_summary[rname] = {
            "base_donor": base_k,
            "delta_bytes": delta_bytes,
            "delta_mib": round(delta_bytes / (1024 * 1024), 2),
            "est_gpu_weight_mib": round(est_gpu_mib, 2),
            "overrides": details,
        }
        print(
            f"  {rname:14s}: base={base_k:6s} delta={delta_bytes / (1024 * 1024):+7.1f} MiB "
            f"-> gpu_weights={est_gpu_mib:8.1f} MiB ({len(details)} slices)",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "repo_base": HF_REPO_BASE,
        "donors": donors_info,
        "recipes": recipes_summary,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWROTE {out_path}", flush=True)


def cmd_mtp_diff(args: argparse.Namespace) -> None:
    print(f"Fetching remote header for MTP_MXFP4 ({DONORS['MTP_MXFP4']})...", flush=True)
    remote = parse_remote_header("MTP_MXFP4")
    result: dict = {
        "note": "Header-only HTTP Range diff; does NOT download full 3.53 GB MTP weights.",
        "remote": {
            "filename": remote["filename"],
            "url": remote["url"],
            "n_tensors": remote["n_tensors"],
            "data_start": remote["data_start"],
            "type_counts": remote["type_counts"],
            "tensors": [
                {"name": t["name"], "dims": t["dims"], "type": t["type"], "n_bytes": t["n_bytes"]}
                for t in remote["tensors"]
            ],
        },
    }
    if args.local_mtp:
        lp = Path(args.local_mtp)
        _, local_tensors, local_data_start, _ = parse_gguf_raw(lp)
        local_map = {t["name"]: t for t in local_tensors}
        remote_map = {t["name"]: t for t in remote["tensors"]}
        all_names = sorted(set(local_map) | set(remote_map))
        diffs = []
        identical_meta = 0
        for name in all_names:
            lt = local_map.get(name)
            rt = remote_map.get(name)
            if lt is None:
                diffs.append({"name": name, "status": "only_remote", "remote": [rt["type"], rt["dims"], rt["n_bytes"]]})
            elif rt is None:
                diffs.append({"name": name, "status": "only_local", "local": [lt["type"], list(lt["dims"]), lt["n_bytes"]]})
            elif lt["type"] == rt["type"] and list(lt["dims"]) == rt["dims"] and lt["n_bytes"] == rt["n_bytes"]:
                identical_meta += 1
            else:
                diffs.append({
                    "name": name,
                    "status": "meta_diff",
                    "local": [lt["type"], list(lt["dims"]), lt["n_bytes"]],
                    "remote": [rt["type"], rt["dims"], rt["n_bytes"]],
                })
        local_counts: Dict[str, int] = {}
        for t in local_tensors:
            local_counts[t["type"]] = local_counts.get(t["type"], 0) + 1
        result["local"] = {
            "path": str(lp),
            "size_bytes": lp.stat().st_size,
            "n_tensors": len(local_tensors),
            "data_start": local_data_start,
            "type_counts": dict(sorted(local_counts.items())),
        }
        result["comparison"] = {
            "identical_meta_count": identical_meta,
            "diff_count": len(diffs),
            "diffs": diffs,
        }
        print(
            f"MTP header diff: remote={remote['n_tensors']} local={len(local_tensors)} "
            f"identical_meta={identical_meta} diffs={len(diffs)}",
            flush=True,
        )
        for d in diffs:
            print(f"  {d['status']:11s} {d['name']}: {d}", flush=True)
    else:
        print(
            f"Remote MTP_MXFP4: n_tensors={remote['n_tensors']} data_start={remote['data_start']} "
            f"types={remote['type_counts']}",
            flush=True,
        )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2) + "\n")
        print(f"WROTE {out_p}", flush=True)


def cmd_fetch(args: argparse.Namespace) -> None:
    overrides = resolve_overrides(args.recipe, args.override)
    base_donor = args.base_donor or RECIPES[args.recipe]["base_donor"]
    slices_dir = Path(args.slices_dir)
    slices_dir.mkdir(parents=True, exist_ok=True)

    needed_donors = sorted({dk for dk, _ in overrides.values()})
    manifest_donors: Dict[str, dict] = {}
    if args.manifest:
        m_in = json.loads(Path(args.manifest).read_text())
        manifest_donors = m_in.get("donors", {})

    for dk in needed_donors:
        if dk not in manifest_donors:
            print(f"Fetching remote header for donor {dk}...", flush=True)
            manifest_donors[dk] = parse_remote_header(dk)

    slices = []
    total_bytes = 0
    for tname, (dk, exp_type) in sorted(overrides.items()):
        dinfo = manifest_donors[dk]
        tmap = {t["name"]: t for t in dinfo["tensors"]}
        if tname not in tmap:
            raise KeyError(f"Tensor {tname!r} not found in donor {dk}")
        t = tmap[tname]
        if exp_type and t["type"] != exp_type:
            raise AssertionError(f"{tname} in {dk}: expected {exp_type}, got {t['type']}")
        fname = slice_filename(dk, tname)
        slices.append({
            "name": tname,
            "donor_key": dk,
            "url": dinfo["url"],
            "type": t["type"],
            "ttype": t["ttype"],
            "dims": t["dims"],
            "abs_start": t["abs_start"],
            "abs_end": t["abs_end"],
            "n_bytes": t["n_bytes"],
            "filename": fname,
        })
        total_bytes += t["n_bytes"]

    manifest_out = {
        "recipe": args.recipe,
        "base_donor": base_donor,
        "total_slice_bytes": total_bytes,
        "total_slice_gib": round(total_bytes / (1024 ** 3), 3),
        "slices": slices,
    }
    manifest_path = slices_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_out, indent=2) + "\n")
    print(
        f"Fetching {len(slices)} slices ({total_bytes / (1024 ** 3):.3f} GiB) "
        f"for recipe={args.recipe} -> {slices_dir}",
        flush=True,
    )
    t0 = time.time()
    for s in slices:
        download_range_curl(s["url"], s["abs_start"], s["abs_end"], slices_dir / s["filename"], s["n_bytes"])
    print(f"All {len(slices)} slices verified in {time.time() - t0:.1f}s (manifest: {manifest_path})", flush=True)

    if args.fetch_base:
        if not base_donor:
            raise ValueError("--fetch-base requires a recipe with base_donor or --base-donor")
        download_full_curl(donor_url(base_donor), Path(args.fetch_base))


def cmd_graft(args: argparse.Namespace) -> None:
    overrides = resolve_overrides(args.recipe, args.override)
    base_path = Path(args.base)
    slices_dir = Path(args.slices_dir)
    out_path = Path(args.out)

    slice_map: Dict[str, dict] = {}
    if overrides:
        manifest_path = slices_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        slice_map = {s["name"]: s for s in manifest["slices"]}

    lmhead_donor_path = Path(args.graft_q5k_lmhead) if args.graft_q5k_lmhead else None
    lmhead_info: Optional[dict] = None
    lmhead_data_start = 0
    if lmhead_donor_path:
        _, lm_tensors, lmhead_data_start, _ = parse_gguf_raw(lmhead_donor_path)
        lm_map = {t["name"]: t for t in lm_tensors}
        if "output.weight" not in lm_map:
            raise KeyError(f"output.weight not found in {lmhead_donor_path}")
        lmhead_info = lm_map["output.weight"]
        if lmhead_info["ttype"] != TTYPE_Q5_K:
            raise AssertionError(
                f"Expected Q5_K output.weight in {lmhead_donor_path}, got {lmhead_info['type']}"
            )

    base_hdr, base_tensors, base_data, base_align = parse_gguf_raw(base_path)

    cur_off = 0
    gpu_weight_bytes = 0
    embd_bytes = 0
    new_info_chunks: List[bytes] = []
    copy_plan: List[tuple] = []
    wab_converted = 0
    lmhead_grafted = False

    for t in base_tensors:
        name = t["name"]
        if name == "output.weight" and lmhead_info is not None:
            if lmhead_info["dims"] != t["dims"]:
                raise AssertionError(f"output.weight dims mismatch: {lmhead_info['dims']} != {t['dims']}")
            new_ttype = lmhead_info["ttype"]
            nbytes = lmhead_info["n_bytes"]
            copy_plan.append((align_up(cur_off, base_align), nbytes, "lmhead", lmhead_donor_path, lmhead_data_start + lmhead_info["offset"]))
            lmhead_grafted = True
        elif name in overrides:
            dk, exp_type = overrides[name]
            if name not in slice_map:
                raise KeyError(f"Slice for {name!r} missing from {slices_dir / 'manifest.json'}")
            s = slice_map[name]
            if s["donor_key"] != dk:
                raise AssertionError(f"{name}: manifest donor {s['donor_key']} != requested {dk}")
            if exp_type and s["type"] != exp_type:
                raise AssertionError(f"{name}: slice type {s['type']} != expected {exp_type}")
            if tuple(s["dims"]) != t["dims"]:
                raise AssertionError(f"{name}: dims {s['dims']} != {t['dims']}")
            new_ttype = s["ttype"]
            nbytes = s["n_bytes"]
            sp = slices_dir / s["filename"]
            if not sp.exists() or sp.stat().st_size != nbytes:
                raise FileNotFoundError(f"Missing or wrong-size slice file {sp} (expected {nbytes} B)")
            copy_plan.append((align_up(cur_off, base_align), nbytes, "slice", sp, 0))
        elif args.quantize_wab_q8_0 and is_wab_tensor(name):
            if t["ttype"] != TTYPE_BF16:
                raise AssertionError(f"{name}: expected BF16 for --quantize-wab-q8_0, got {t['type']}")
            new_ttype = TTYPE_Q8_0
            nbytes = tensor_nbytes(TTYPE_Q8_0, t["dims"])
            copy_plan.append((align_up(cur_off, base_align), nbytes, "wab_q8_0", base_path, (base_data + t["offset"], t["n_bytes"])))
            wab_converted += 1
        else:
            new_ttype = t["ttype"]
            nbytes = t["n_bytes"]
            copy_plan.append((align_up(cur_off, base_align), nbytes, "base", base_path, base_data + t["offset"]))

        cur_off = align_up(cur_off, base_align)
        new_info_chunks.append(
            t["raw_name"]
            + struct.pack("<I", t["n_dims"])
            + t["raw_dims"]
            + struct.pack("<IQ", new_ttype, cur_off)
        )
        cur_off += nbytes
        if name == "token_embd.weight":
            embd_bytes += nbytes
        else:
            gpu_weight_bytes += nbytes

    if lmhead_info is not None and not lmhead_grafted:
        raise RuntimeError("output.weight was not found in base GGUF")

    info_bytes = b"".join(new_info_chunks)
    new_data_start = align_up(len(base_hdr) + len(info_bytes), base_align)
    pad_hdr = b"\x00" * (new_data_start - (len(base_hdr) + len(info_bytes)))
    est_total = new_data_start + cur_off

    print(
        f"[{args.recipe}] Grafting {len(overrides)} slices "
        f"(wab_q8_0={wab_converted}, q5k_lmhead={lmhead_grafted}) -> {out_path} "
        f"(est {est_total / (1024 ** 3):.3f} GiB)...",
        flush=True,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with base_path.open("rb") as fb, out_path.open("wb") as fo:
        fl = lmhead_donor_path.open("rb") if lmhead_donor_path else None
        try:
            fo.write(base_hdr)
            fo.write(info_bytes)
            fo.write(pad_hdr)
            pos = 0
            for dst_off, nbytes, kind, src_path, src_info in copy_plan:
                if dst_off > pos:
                    fo.write(b"\x00" * (dst_off - pos))
                    pos = dst_off
                if kind == "base":
                    copy_range(fb, src_info, nbytes, fo)
                elif kind == "lmhead":
                    assert fl is not None
                    copy_range(fl, src_info, nbytes, fo)
                elif kind == "slice":
                    with src_path.open("rb") as fs:
                        copy_range(fs, 0, nbytes, fo)
                elif kind == "wab_q8_0":
                    src_off, raw_len = src_info
                    fb.seek(src_off)
                    raw_bf16 = fb.read(raw_len)
                    if len(raw_bf16) != raw_len:
                        raise EOFError(f"Short read reading BF16 tensor at {src_off}")
                    q8 = quantize_bf16_to_q8_0(raw_bf16)
                    if len(q8) != nbytes:
                        raise AssertionError(f"Q8_0 length mismatch {len(q8)} != {nbytes}")
                    fo.write(q8)
                else:
                    raise ValueError(f"Unknown copy kind {kind!r}")
                pos += nbytes
        finally:
            if fl is not None:
                fl.close()

    final_sz = out_path.stat().st_size
    if final_sz != est_total:
        raise AssertionError(f"Output size mismatch: got {final_sz}, expected {est_total}")

    gpu_mib = gpu_weight_bytes / (1024 * 1024)
    embd_mib = embd_bytes / (1024 * 1024)
    print(f"[{args.recipe}] Done: {final_sz / (1024 ** 3):.3f} GiB ({final_sz} bytes)", flush=True)
    print(f"  GPU weights (excl. token_embd): {gpu_mib:.1f} MiB ({gpu_mib / 1024:.3f} GiB)", flush=True)
    print(f"  CPU token_embd:                 {embd_mib:.1f} MiB", flush=True)
    print(f"  Est 2x64K d=0 VRAM (pre-probe): {gpu_mib + 1440:.0f}-{gpu_mib + 1880:.0f} MiB (-b 512..-b 1024)", flush=True)
    print(f"  Est 2x64K d=2 VRAM (pre-probe): {gpu_mib + 3830:.0f}-{gpu_mib + 4274:.0f} MiB (-b 1024, w/ MTP+DVM3)", flush=True)


def cmd_verify(args: argparse.Namespace) -> None:
    overrides = resolve_overrides(args.recipe, args.override)
    base_path = Path(args.base)
    gguf_path = Path(args.gguf)
    _, base_tensors, base_data, _ = parse_gguf_raw(base_path)
    _, out_tensors, out_data, _ = parse_gguf_raw(gguf_path)

    if len(out_tensors) != 1048:
        raise AssertionError(f"Expected 1048 tensors, got {len(out_tensors)}")
    if len(base_tensors) != len(out_tensors):
        raise AssertionError(f"Base tensor count {len(base_tensors)} != output {len(out_tensors)}")

    base_map = {t["name"]: t for t in base_tensors}
    counts: Dict[str, int] = {}
    untouched = []
    gpu_bytes = 0
    embd_bytes = 0

    for t in out_tensors:
        name = t["name"]
        tn = t["type"]
        counts[tn] = counts.get(tn, 0) + 1
        if tn == "IQ1_S":
            raise AssertionError(f"Unexpected IQ1_S tensor: {name}")
        if name == "token_embd.weight":
            embd_bytes += t["n_bytes"]
        else:
            gpu_bytes += t["n_bytes"]

        bt = base_map[name]
        if t["dims"] != bt["dims"]:
            raise AssertionError(f"Dims modified for {name}: {t['dims']} != {bt['dims']}")

        if name == "output.weight" and args.expect_q5k_lmhead:
            if tn != "Q5_K":
                raise AssertionError(f"output.weight expected Q5_K, got {tn}")
        elif name in overrides:
            _, exp_type = overrides[name]
            if exp_type and tn != exp_type:
                raise AssertionError(f"{name}: expected {exp_type}, got {tn}")
        elif args.expect_wab_q8_0 and is_wab_tensor(name):
            if tn != "Q8_0":
                raise AssertionError(f"{name}: expected Q8_0, got {tn}")
        else:
            if t["ttype"] != bt["ttype"]:
                raise AssertionError(f"Modified untouched tensor {name}: {tn} != {bt['type']}")
            untouched.append((name, bt, t))

    # Byte-exact SHA-256 spot check on first, middle, last, and blk.7.ffn_down_exps.weight
    sample = [untouched[0], untouched[len(untouched) // 2], untouched[-1]]
    for u in untouched:
        if u[0] == "blk.7.ffn_down_exps.weight":
            if u not in sample:
                sample.append(u)
            break
    with base_path.open("rb") as fb, gguf_path.open("rb") as fo:
        for name, bt, ot in sample:
            hb = hash_slice(fb, base_data + bt["offset"], bt["n_bytes"])
            ho = hash_slice(fo, out_data + ot["offset"], ot["n_bytes"])
            if hb != ho:
                raise AssertionError(f"Byte mismatch on untouched tensor {name}")

    print(
        f"VERIFY {args.recipe} PASS: 1048 tensors, 0 IQ1_S, {len(sample)} untouched SHA-256 exact, "
        f"file={gguf_path.stat().st_size / (1024 ** 3):.3f} GiB, "
        f"gpu_weights={gpu_bytes / (1024 * 1024):.1f} MiB, embd={embd_bytes / (1024 * 1024):.1f} MiB",
        flush=True,
    )
    print(f"  types={dict(sorted(counts.items()))}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 16 GSQ-RCO HTTP-Range inspection and streaming GGUF grafter")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("inspect", help="Fetch remote GGUF headers via HTTP Range and emit manifest JSON")
    pi.add_argument("--donors", default="IQ2_S,IQ2_XS,IQ3_XXS,IQ2_XXS", help="Comma-separated donor keys")
    pi.add_argument("--out", required=True, help="Output manifest JSON path")
    pi.set_defaults(func=cmd_inspect)

    pm = sub.add_parser("mtp-diff", help="Header-only HTTP Range diff of remote MTP_MXFP4 against local MTP GGUF")
    pm.add_argument("--local-mtp", default=None, help="Path to local mtp-*.gguf")
    pm.add_argument("--out", default=None, help="Optional output JSON path")
    pm.set_defaults(func=cmd_mtp_diff)

    pf = sub.add_parser("fetch", help="Download required HTTP-Range slices (and optionally full base GGUF)")
    pf.add_argument("--recipe", required=True, choices=sorted(RECIPES))
    pf.add_argument("--slices-dir", required=True)
    pf.add_argument("--manifest", default=None, help="Optional manifest JSON from inspect")
    pf.add_argument("--override", action="append", default=[], help="Extra override tensor_name=DONOR_KEY")
    pf.add_argument("--base-donor", default=None, choices=sorted(DONORS), help="Override recipe base donor")
    pf.add_argument("--fetch-base", default=None, help="Optional output path to download full base GGUF via curl -C -")
    pf.set_defaults(func=cmd_fetch)

    pg = sub.add_parser("graft", help="Stream-graft slices (+ optional wab Q8_0 / Q5_K lm_head) into output GGUF")
    pg.add_argument("--base", required=True, help="Local base GGUF path")
    pg.add_argument("--recipe", required=True, choices=sorted(RECIPES))
    pg.add_argument("--slices-dir", required=True)
    pg.add_argument("--out", required=True, help="Output grafted GGUF path")
    pg.add_argument("--override", action="append", default=[], help="Extra override tensor_name=DONOR_KEY")
    pg.add_argument("--quantize-wab-q8_0", action="store_true", help="Convert 64 BF16 ssm_alpha/beta tensors to Q8_0 for GDN_WAB_FUSED")
    pg.add_argument("--graft-q5k-lmhead", default=None, help="Optional local GGUF donor (e.g. BF16NoIQ1S) supplying Q5_K output.weight")
    pg.set_defaults(func=cmd_graft)

    pv = sub.add_parser("verify", help="Verify grafted GGUF tensor count, types, dims, 0 IQ1_S, and SHA-256 spot checks")
    pv.add_argument("--base", required=True, help="Local base GGUF path")
    pv.add_argument("--gguf", required=True, help="Grafted output GGUF path")
    pv.add_argument("--recipe", required=True, choices=sorted(RECIPES))
    pv.add_argument("--override", action="append", default=[], help="Extra override tensor_name=DONOR_KEY")
    pv.add_argument("--expect-wab-q8_0", action="store_true", help="Assert all ssm_alpha/beta tensors are Q8_0")
    pv.add_argument("--expect-q5k-lmhead", action="store_true", help="Assert output.weight is Q5_K")
    pv.set_defaults(func=cmd_verify)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
