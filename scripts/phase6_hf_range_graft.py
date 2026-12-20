#!/usr/bin/env python3
"""Track 6D BF16-sourced Unsloth UD-Q2_K_XL HTTP Range downloader & streaming GGUF grafter.

Subcommands:
  inspect <out_json>
  fetch   <slices_dir>
  graft   <base_ud_iq2xxs.gguf> <local_mxfp4.gguf> <slices_dir> <out.gguf> <candE|candF|candG|candH>
  verify  <base_ud_iq2xxs.gguf> <gguf_path> <candE|candF|candG|candH>
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import struct
import urllib.request

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp/gguf-py")
from gguf import GGUFReader, GGMLQuantizationType, GGML_QUANT_SIZES

HF_URL = "https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf"
HEADER_FETCH_BYTES = 20 * 1024 * 1024  # 20 MiB (data_start ~= 19.27 MB)
GGUF_ALIGN = 32
CHUNK = 64 * 1024 * 1024

IQ2_S_BLKS = [25, 27, 28, 29, 30, 32, 36, 37]
IQ2_XS_BLKS = [7, 33, 34]
Q2_K_BLKS = [3, 4]
IQ3_S_BLKS = [8, 9, 10]

EXPECTED_REMOTE_TYPES: Dict[str, str] = {}
for b in IQ2_S_BLKS:
    EXPECTED_REMOTE_TYPES[f"blk.{b}.ffn_down_exps.weight"] = "IQ2_S"
for b in IQ2_XS_BLKS:
    EXPECTED_REMOTE_TYPES[f"blk.{b}.ffn_down_exps.weight"] = "IQ2_XS"
for b in Q2_K_BLKS:
    EXPECTED_REMOTE_TYPES[f"blk.{b}.ffn_down_exps.weight"] = "Q2_K"
for b in IQ3_S_BLKS:
    EXPECTED_REMOTE_TYPES[f"blk.{b}.ffn_down_exps.weight"] = "IQ3_S"


def get_mode_spec(mode: str) -> Dict[str, Tuple[str, str]]:
    """Return {tensor_name: (source_kind, expected_type_name)}."""
    spec: Dict[str, Tuple[str, str]] = {}
    for b in IQ2_S_BLKS:
        spec[f"blk.{b}.ffn_down_exps.weight"] = ("slice", "IQ2_S")
    for b in IQ2_XS_BLKS:
        spec[f"blk.{b}.ffn_down_exps.weight"] = ("slice", "IQ2_XS")
    if mode == "candE":
        for b in Q2_K_BLKS:
            spec[f"blk.{b}.ffn_down_exps.weight"] = ("slice", "Q2_K")
    elif mode == "candF":
        for b in Q2_K_BLKS:
            spec[f"blk.{b}.ffn_down_exps.weight"] = ("mxfp4", "MXFP4")
    elif mode == "candG":
        for b in Q2_K_BLKS:
            spec[f"blk.{b}.ffn_down_exps.weight"] = ("slice", "Q2_K")
        for b in IQ3_S_BLKS:
            spec[f"blk.{b}.ffn_down_exps.weight"] = ("slice", "IQ3_S")
    elif mode == "candH":
        for b in Q2_K_BLKS:
            spec[f"blk.{b}.ffn_down_exps.weight"] = ("mxfp4", "MXFP4")
        for b in IQ3_S_BLKS:
            spec[f"blk.{b}.ffn_down_exps.weight"] = ("slice", "IQ3_S")
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return spec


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
        f.seek(n, io.SEEK_CUR)
    elif vtype == 9:
        raw = f.read(12)
        if len(raw) != 12:
            raise EOFError("Short read in skip_val array hdr")
        elem_t, n = struct.unpack("<IQ", raw)
        if elem_t in sizes:
            f.seek(sizes[elem_t] * n, io.SEEK_CUR)
        else:
            for _ in range(n):
                skip_val(f, elem_t)
    else:
        raise ValueError(f"Unknown GGUF value type {vtype}")


def parse_gguf_stream(f):
    alignment = GGUF_ALIGN
    hdr = f.read(24)
    magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", hdr)
    assert magic == b"GGUF" and version == 3, f"Bad GGUF {magic} v{version}"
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


def parse_gguf_raw(path: Path):
    with path.open("rb") as f:
        return parse_gguf_stream(f)


def tensor_nbytes(ttype_int: int, dims: Tuple[int, ...]) -> int:
    qtype = GGMLQuantizationType(ttype_int)
    block_size, type_size = GGML_QUANT_SIZES[qtype]
    assert dims[0] % block_size == 0, f"dim0={dims[0]} not divisible by block_size={block_size} for {qtype.name}"
    n_elems = 1
    for d in dims:
        n_elems *= d
    return (n_elems // block_size) * type_size


def fetch_range_bytes(url: str, start: int, end_inclusive: int) -> bytes:
    req = urllib.request.Request(url, headers={
        "Range": f"bytes={start}-{end_inclusive}",
        "User-Agent": "mistral5-nano-opt/phase6",
    })
    with urllib.request.urlopen(req, timeout=120) as resp:
        assert resp.status in (200, 206), f"Unexpected HTTP status {resp.status}"
        data = resp.read()
    expected = end_inclusive - start + 1
    if len(data) != expected:
        raise RuntimeError(f"Range read short: got {len(data)}/{expected}")
    return data


def parse_remote_header() -> Tuple[List[dict], int, int]:
    hdr_bytes = fetch_range_bytes(HF_URL, 0, HEADER_FETCH_BYTES - 1)
    try:
        _, tensors, data_start, alignment = parse_gguf_stream(io.BytesIO(hdr_bytes))
    except EOFError:
        hdr_bytes = fetch_range_bytes(HF_URL, 0, 32 * 1024 * 1024 - 1)
        _, tensors, data_start, alignment = parse_gguf_stream(io.BytesIO(hdr_bytes))
    return tensors, data_start, alignment


def build_remote_manifest() -> dict:
    tensors, data_start, alignment = parse_remote_header()
    tmap = {t["name"]: t for t in tensors}
    slices = []
    total_bytes = 0
    for name, exp_type in sorted(EXPECTED_REMOTE_TYPES.items()):
        assert name in tmap, f"Missing remote tensor {name}"
        t = tmap[name]
        act_type = GGMLQuantizationType(t["ttype"]).name
        assert act_type == exp_type, f"Type mismatch {name}: expected {exp_type}, got {act_type}"
        nbytes = tensor_nbytes(t["ttype"], t["dims"])
        abs_start = data_start + t["offset"]
        abs_end = abs_start + nbytes - 1
        slices.append({
            "name": name,
            "type": act_type,
            "ttype": t["ttype"],
            "dims": list(t["dims"]),
            "rel_offset": t["offset"],
            "abs_start": abs_start,
            "abs_end": abs_end,
            "n_bytes": nbytes,
            "filename": f"{name}.{act_type.lower()}.bin",
        })
        total_bytes += nbytes
    return {
        "url": HF_URL,
        "n_tensors": len(tensors),
        "data_start": data_start,
        "alignment": alignment,
        "total_slice_bytes": total_bytes,
        "slices": slices,
    }


def download_slice_curl(url: str, start: int, end_inclusive: int, out_path: Path, n_bytes: int) -> None:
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
            print(f"OK   {out_path.name}: {n_bytes/1024**2:.1f} MiB in {dt:.1f}s ({(n_bytes-cur)/1024**2/dt:.1f} MiB/s)", flush=True)
            tmp_path.rename(out_path)
            return
        print(f"  attempt {attempt} short read {out_path.name}: {got}/{n_bytes}", flush=True)
        time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {out_path.name} ({n_bytes} B)")


def cmd_inspect(out_json: Path) -> None:
    m = build_remote_manifest()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(m, indent=2) + "\n")
    print(f"n_tensors={m['n_tensors']}, data_start={m['data_start']}, total_slice_gib={m['total_slice_bytes']/1024**3:.3f}")
    for s in m["slices"]:
        print(f"  {s['name']:36s} {s['type']:6s} {s['n_bytes']/1024**2:6.1f} MiB  [{s['abs_start']}..{s['abs_end']}]")


def cmd_fetch(slices_dir: Path) -> None:
    slices_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = slices_dir / "manifest.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
    else:
        m = build_remote_manifest()
        manifest_path.write_text(json.dumps(m, indent=2) + "\n")
    print(f"Fetching {len(m['slices'])} slices ({m['total_slice_bytes']/1024**3:.3f} GiB) -> {slices_dir}", flush=True)
    t_all = time.time()
    for s in m["slices"]:
        out = slices_dir / s["filename"]
        download_slice_curl(m["url"], s["abs_start"], s["abs_end"], out, s["n_bytes"])
    print(f"All {len(m['slices'])} slices verified in {time.time()-t_all:.1f}s", flush=True)


def copy_range(src_f, src_off: int, n_bytes: int, dst_f) -> None:
    src_f.seek(src_off)
    rem = n_bytes
    while rem > 0:
        b = src_f.read(min(CHUNK, rem))
        if not b:
            raise EOFError(f"Short read at {src_off}, rem={rem}")
        dst_f.write(b)
        rem -= len(b)


def cmd_graft(base_path: Path, mxfp4_path: Path, slices_dir: Path, out_path: Path, mode: str) -> None:
    spec = get_mode_spec(mode)
    manifest = json.loads((slices_dir / "manifest.json").read_text())
    slice_map = {s["name"]: s for s in manifest["slices"]}

    base_hdr, base_tensors, base_data, base_align = parse_gguf_raw(base_path)
    _, mx_tensors, mx_data, _ = parse_gguf_raw(mxfp4_path)
    mx_map = {t["name"]: t for t in mx_tensors}

    cur_off = 0
    new_info_chunks = []
    copy_plan = []
    for t in base_tensors:
        name = t["name"]
        if name in spec:
            kind, exp_type = spec[name]
            if kind == "slice":
                s = slice_map[name]
                assert s["type"] == exp_type, f"{name}: slice type {s['type']} != {exp_type}"
                assert tuple(s["dims"]) == t["dims"], f"{name}: dims {s['dims']} != {t['dims']}"
                new_ttype = s["ttype"]
                nbytes = s["n_bytes"]
                sp = slices_dir / s["filename"]
                assert sp.exists() and sp.stat().st_size == nbytes, f"Bad slice file {sp}"
                copy_plan.append((align_up(cur_off, base_align), nbytes, "slice", sp, 0))
            elif kind == "mxfp4":
                mt = mx_map[name]
                act = GGMLQuantizationType(mt["ttype"]).name
                assert act == exp_type, f"{name}: mxfp4 type {act} != {exp_type}"
                assert mt["dims"] == t["dims"], f"{name}: dims {mt['dims']} != {t['dims']}"
                new_ttype = mt["ttype"]
                nbytes = tensor_nbytes(mt["ttype"], mt["dims"])
                copy_plan.append((align_up(cur_off, base_align), nbytes, "mxfp4", mxfp4_path, mx_data + mt["offset"]))
            else:
                raise ValueError(kind)
        else:
            new_ttype = t["ttype"]
            nbytes = tensor_nbytes(t["ttype"], t["dims"])
            copy_plan.append((align_up(cur_off, base_align), nbytes, "base", base_path, base_data + t["offset"]))
        cur_off = align_up(cur_off, base_align)
        new_info_chunks.append(
            t["raw_name"] + struct.pack("<I", t["n_dims"]) + t["raw_dims"] + struct.pack("<IQ", new_ttype, cur_off)
        )
        cur_off += nbytes

    info_bytes = b"".join(new_info_chunks)
    new_data_start = align_up(len(base_hdr) + len(info_bytes), base_align)
    pad_hdr = b"\x00" * (new_data_start - (len(base_hdr) + len(info_bytes)))
    print(f"[{mode}] Grafting {len(spec)} tensors -> {out_path} (est {(new_data_start+cur_off)/1024**3:.3f} GiB)...", flush=True)
    with base_path.open("rb") as fb, mxfp4_path.open("rb") as fm, out_path.open("wb") as fo:
        fo.write(base_hdr)
        fo.write(info_bytes)
        fo.write(pad_hdr)
        pos = 0
        for dst_off, nbytes, kind, sp, src_off in copy_plan:
            if dst_off > pos:
                fo.write(b"\x00" * (dst_off - pos))
                pos = dst_off
            if kind == "base":
                copy_range(fb, src_off, nbytes, fo)
            elif kind == "mxfp4":
                copy_range(fm, src_off, nbytes, fo)
            else:
                with sp.open("rb") as fs:
                    copy_range(fs, 0, nbytes, fo)
            pos += nbytes
    final_sz = out_path.stat().st_size
    assert final_sz == new_data_start + cur_off, f"Size mismatch {final_sz} != {new_data_start + cur_off}"
    print(f"[{mode}] Done: {final_sz/1024**3:.3f} GiB ({final_sz} bytes)", flush=True)


def hash_slice(f, off: int, nbytes: int) -> str:
    h = hashlib.sha256()
    f.seek(off)
    rem = nbytes
    while rem > 0:
        b = f.read(min(CHUNK, rem))
        if not b:
            raise EOFError("Short read in hash_slice")
        h.update(b)
        rem -= len(b)
    return h.hexdigest()


def cmd_verify(base_path: Path, gguf_path: Path, mode: str) -> None:
    spec = get_mode_spec(mode)
    _, base_tensors, base_data, _ = parse_gguf_raw(base_path)
    _, out_tensors, out_data, _ = parse_gguf_raw(gguf_path)
    assert len(out_tensors) == 1048, f"Expected 1048 tensors, got {len(out_tensors)}"
    assert len(base_tensors) == len(out_tensors)
    base_map = {t["name"]: t for t in base_tensors}
    counts: Dict[str, int] = {}
    untouched = []
    for t in out_tensors:
        name = t["name"]
        tn = GGMLQuantizationType(t["ttype"]).name
        counts[tn] = counts.get(tn, 0) + 1
        assert tn != "IQ1_S", f"Unexpected leftover IQ1_S tensor: {name}"
        if name in spec:
            exp = spec[name][1]
            assert tn == exp, f"{name}: expected {exp}, got {tn}"
        else:
            bt = base_map[name]
            assert t["ttype"] == bt["ttype"] and t["dims"] == bt["dims"], f"Modified untouched tensor {name}"
            untouched.append((name, bt, t))
    # Byte-exact SHA-256 spot check on first, middle, last, and an IQ2_XXS ffn_down_exps untouched tensor
    sample = [untouched[0], untouched[len(untouched) // 2], untouched[-1]]
    for u in untouched:
        if "blk.12.ffn_down_exps.weight" in u[0]:
            sample.append(u)
            break
    with base_path.open("rb") as fb, gguf_path.open("rb") as fo:
        for name, bt, ot in sample:
            nb = tensor_nbytes(bt["ttype"], bt["dims"])
            hb = hash_slice(fb, base_data + bt["offset"], nb)
            ho = hash_slice(fo, out_data + ot["offset"], nb)
            assert hb == ho, f"Byte mismatch on untouched tensor {name}"
    print(f"VERIFY {mode} OK: 1048 tensors, 0 IQ1_S, {len(sample)} untouched SHA256 exact, size={gguf_path.stat().st_size/1024**3:.3f} GiB, types={counts}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "inspect":
        cmd_inspect(Path(sys.argv[2]))
    elif cmd == "fetch":
        cmd_fetch(Path(sys.argv[2]))
    elif cmd == "graft":
        cmd_graft(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), sys.argv[6])
    elif cmd == "verify":
        cmd_verify(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
    else:
        raise SystemExit(f"Unknown cmd {cmd}")
