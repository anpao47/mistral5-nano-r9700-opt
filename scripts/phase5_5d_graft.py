#!/usr/bin/env python3
"""Track 5D surgical byte-preserving GGUF grafter (streaming, <2 GiB RAM).

Subcommands:
  gen-types  <mxfp4.gguf> <out_types.txt>
  graft      <base_ud_iq2xxs.gguf> <donor_iq2.gguf> <out.gguf> <mode:candA|candB>
  verify     <gguf_path> <mode:candA|candB>
"""
from __future__ import annotations

import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp/gguf-py")
from gguf import GGUFReader, GGMLQuantizationType

CAND_A_IQ2_S = {3, 4, 7, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37}
CAND_B_IQ2_XS = {8, 9, 10, 12, 13}

TARGET_MAP_B: Dict[str, str] = {}
for blk in sorted(CAND_A_IQ2_S):
    TARGET_MAP_B[f"blk.{blk}.ffn_down_exps.weight"] = "iq2_s"
for blk in sorted(CAND_B_IQ2_XS):
    TARGET_MAP_B[f"blk.{blk}.ffn_down_exps.weight"] = "iq2_xs"

TARGET_SET_A = {f"blk.{blk}.ffn_down_exps.weight" for blk in CAND_A_IQ2_S}
TARGET_SET_B = set(TARGET_MAP_B.keys())
CAND_C_MXFP4 = {3, 4, 7, 36, 37}
CAND_D_MXFP4 = {3, 4, 7, 34, 36, 37}
TARGET_MAP_C = {f"blk.{b}.ffn_down_exps.weight": "mxfp4" for b in sorted(CAND_C_MXFP4)}
TARGET_MAP_D = {f"blk.{b}.ffn_down_exps.weight": "mxfp4" for b in sorted(CAND_D_MXFP4)}
TARGET_SET_C = set(TARGET_MAP_C.keys())
TARGET_SET_D = set(TARGET_MAP_D.keys())

def get_mode_spec(mode: str):
    if mode == "candA": return TARGET_SET_A, TARGET_MAP_B
    if mode == "candB": return TARGET_SET_B, TARGET_MAP_B
    if mode == "candC": return TARGET_SET_C, TARGET_MAP_C
    if mode == "candD": return TARGET_SET_D, TARGET_MAP_D
    raise ValueError(f"Unknown mode {mode}")

GGUF_ALIGN = 32
CHUNK = 64 * 1024 * 1024

def align_up(x: int, a: int = GGUF_ALIGN) -> int:
    rem = x % a
    return x if rem == 0 else x + (a - rem)

def read_str(f) -> Tuple[bytes, str]:
    raw_len = f.read(8)
    (n,) = struct.unpack("<Q", raw_len)
    s = f.read(n)
    return raw_len + s, s.decode("utf-8")

def skip_val(f, vtype: int) -> None:
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in sizes:
        f.read(sizes[vtype])
    elif vtype == 8:
        (n,) = struct.unpack("<Q", f.read(8))
        f.read(n)
    elif vtype == 9:
        elem_t, n = struct.unpack("<IQ", f.read(12))
        if elem_t in sizes:
            f.read(sizes[elem_t] * n)
        else:
            for _ in range(n):
                skip_val(f, elem_t)
    else:
        raise ValueError(f"Unknown GGUF value type {vtype}")

def parse_gguf_raw(path: Path):
    """Return (header_kv_bytes, tensors_list, data_start_offset, alignment)."""
    alignment = GGUF_ALIGN
    with path.open("rb") as f:
        hdr = f.read(24)
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", hdr)
        assert magic == b"GGUF" and version == 3, f"Bad GGUF {magic} v{version}"
        kv_start = f.tell()
        for _ in range(n_kv):
            _, key = read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            if key == "general.alignment" and vtype == 4:
                (alignment,) = struct.unpack("<I", f.read(4))
            else:
                skip_val(f, vtype)
        kv_end = f.tell()
        f.seek(0)
        header_kv_bytes = f.read(kv_end)
        tensors = []
        for _ in range(n_tensors):
            raw_name, name = read_str(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            raw_dims = f.read(8 * n_dims)
            dims = struct.unpack(f"<{n_dims}Q", raw_dims)
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors.append({
                "name": name,
                "raw_name": raw_name,
                "n_dims": n_dims,
                "raw_dims": raw_dims,
                "dims": dims,
                "ttype": ttype,
                "offset": offset,
            })
        data_start = align_up(f.tell(), alignment)
    return header_kv_bytes, tensors, data_start, alignment

def compute_tensor_sizes(tensors: List[dict], file_size: int, data_start: int) -> Dict[str, int]:
    """Compute exact byte span of each tensor (via sorted offsets up to next tensor or EOF)."""
    ordered = sorted(tensors, key=lambda t: t["offset"])
    sizes = {}
    for i, t in enumerate(ordered):
        if i + 1 < len(ordered):
            span = ordered[i + 1]["offset"] - t["offset"]
        else:
            span = (file_size - data_start) - t["offset"]
        sizes[t["name"]] = span
    return sizes

def gen_types(mxfp4_path: Path, out_types: Path) -> None:
    r = GGUFReader(str(mxfp4_path))
    lines = []
    n_target = 0
    for t in r.tensors:
        esc = re.escape(t.name)
        if t.name in TARGET_MAP_B:
            lines.append(f"^{esc}$={TARGET_MAP_B[t.name]}")
            n_target += 1
        else:
            lines.append(f"^{esc}$={t.tensor_type.name.lower()}")
    assert n_target == 18, f"Expected 18 target tensors, got {n_target}"
    out_types.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} tensor type rules ({n_target} upgraded) to {out_types}")

def copy_range(src_f, src_off: int, n_bytes: int, dst_f) -> None:
    src_f.seek(src_off)
    rem = n_bytes
    while rem > 0:
        b = src_f.read(min(CHUNK, rem))
        if not b:
            raise EOFError(f"Short read at {src_off}, rem={rem}")
        dst_f.write(b)
        rem -= len(b)

def graft(base_path: Path, donor_path: Path, out_path: Path, mode: str) -> None:
    targets, tmap = get_mode_spec(mode)
    base_hdr, base_tensors, base_data, base_align = parse_gguf_raw(base_path)
    _, donor_tensors, donor_data, _ = parse_gguf_raw(donor_path)

    base_sz = base_path.stat().st_size
    donor_sz = donor_path.stat().st_size
    # Exact unpadded byte lengths from GGUFReader
    br = GGUFReader(str(base_path))
    dr = GGUFReader(str(donor_path))
    base_nbytes = {t.name: int(t.n_bytes) for t in br.tensors}
    donor_nbytes = {t.name: int(t.n_bytes) for t in dr.tensors}
    donor_map = {t["name"]: t for t in donor_tensors}

    # Verify all targets present with exact expected type
    for name in sorted(targets):
        assert name in donor_map, f"Missing target {name} in donor"
        expected_type = tmap[name].upper()
        actual_type = GGMLQuantizationType(donor_map[name]["ttype"]).name
        assert actual_type == expected_type, f"{name}: expected {expected_type}, got {actual_type}"

    # Build new tensor info table with exact 32B-aligned offsets
    cur_off = 0
    new_info_chunks = []
    copy_plan = []
    for t in base_tensors:
        name = t["name"]
        if name in targets:
            dt = donor_map[name]
            assert dt["dims"] == t["dims"], f"Dim mismatch for {name}: {dt['dims']} vs {t['dims']}"
            new_ttype = dt["ttype"]
            nbytes = donor_nbytes[name]
            src_kind = "donor"
            src_off = donor_data + dt["offset"]
        else:
            new_ttype = t["ttype"]
            nbytes = base_nbytes[name]
            src_kind = "base"
            src_off = base_data + t["offset"]
        cur_off = align_up(cur_off, base_align)
        new_info_chunks.append(
            t["raw_name"] + struct.pack("<I", t["n_dims"]) + t["raw_dims"] + struct.pack("<IQ", new_ttype, cur_off)
        )
        copy_plan.append((cur_off, nbytes, src_kind, src_off))
        cur_off += nbytes

    info_bytes = b"".join(new_info_chunks)
    new_data_start = align_up(len(base_hdr) + len(info_bytes), base_align)
    pad_hdr = b"\x00" * (new_data_start - (len(base_hdr) + len(info_bytes)))

    print(f"[{mode}] Grafting {len(targets)} tensors -> {out_path} (est {(new_data_start + cur_off)/1024**3:.3f} GiB)...", flush=True)
    with base_path.open("rb") as fb, donor_path.open("rb") as fd, out_path.open("wb") as fo:
        fo.write(base_hdr)
        fo.write(info_bytes)
        fo.write(pad_hdr)
        pos = 0
        for dst_off, nbytes, src_kind, src_off in copy_plan:
            if dst_off > pos:
                fo.write(b"\x00" * (dst_off - pos))
                pos = dst_off
            assert pos == dst_off
            copy_range(fd if src_kind == "donor" else fb, src_off, nbytes, fo)
            pos += nbytes
    final_sz = out_path.stat().st_size
    assert final_sz == new_data_start + cur_off, f"Size mismatch: {final_sz} vs {new_data_start + cur_off}"
    print(f"[{mode}] Done: {final_sz/1024**3:.3f} GiB ({final_sz} bytes)", flush=True)

def verify(gguf_path: Path, mode: str) -> None:
    targets, tmap = get_mode_spec(mode)
    r = GGUFReader(str(gguf_path))
    assert len(r.tensors) == 1048, f"Expected 1048 tensors, got {len(r.tensors)}"
    counts = {}
    for t in r.tensors:
        tn = t.tensor_type.name
        counts[tn] = counts.get(tn, 0) + 1
        if t.name in targets:
            exp = tmap[t.name].upper()
            assert tn == exp, f"{t.name}: expected {exp}, got {tn}"
        elif mode == "candA" and t.name in TARGET_SET_B:
            assert tn == "IQ2_XXS", f"{t.name}: expected untouched IQ2_XXS, got {tn}"
    print(f"VERIFY {mode} OK: 1048 tensors, size={gguf_path.stat().st_size/1024**3:.3f} GiB, types={counts}")

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gen-types":
        gen_types(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "graft":
        graft(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5])
    elif cmd == "verify":
        verify(Path(sys.argv[2]), sys.argv[3])
    else:
        raise SystemExit(f"Unknown cmd {cmd}")
