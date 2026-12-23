#!/usr/bin/env python3
"""Track 15A-2: HTTP Range header inspector & selective MoE grafter on BF16NoIQ1S."""
from __future__ import annotations

import io
import json
import struct
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp/gguf-py")
from gguf import GGMLQuantizationType, GGML_QUANT_SIZES

BASE_URL = "https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/main/"
DONORS = {
    "UD-IQ3_XXS": BASE_URL + "NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf",
    "UD-Q2_K_XL": BASE_URL + "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf",
}
HEADER_FETCH_BYTES = 20 * 1024 * 1024
GGUF_ALIGN = 32
CHUNK = 64 * 1024 * 1024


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
            "dims": list(dims),
            "ttype": ttype,
            "ttype_name": GGMLQuantizationType(ttype).name,
            "offset": offset,
        })
    tensor_info_end = f.tell()
    data_start = align_up(tensor_info_end, alignment)
    for t in tensors:
        ne = 1
        for d in t["dims"]:
            ne *= d
        bs, ts = GGML_QUANT_SIZES[GGMLQuantizationType(t["ttype"])]
        assert ne % bs == 0, f"{t["name"]} ne={ne} % bs={bs}"
        t["n_bytes"] = (ne // bs) * ts
        t["abs_start"] = data_start + t["offset"]
        t["abs_end"] = t["abs_start"] + t["n_bytes"]
    return alignment, header_kv_bytes, data_start, tensors


def fetch_range(url: str, start: int, end_inclusive: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end_inclusive}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
        expected = end_inclusive - start + 1
        assert len(data) == expected, f"Short range read: got {len(data)}/{expected}"
        return data


def cmd_inspect(base_path: str, out_json: str):
    with open(base_path, "rb") as f:
        _, _, _, base_tensors = parse_gguf_stream(f)
    base_map = {t["name"]: t for t in base_tensors}
    report = {"base": base_path, "donors": {}, "moe_diffs": []}
    donor_maps = {}
    for dname, url in DONORS.items():
        print(f"Fetching header for {dname}...", flush=True)
        hdr = fetch_range(url, 0, HEADER_FETCH_BYTES - 1)
        _, _, ds, tensors = parse_gguf_stream(io.BytesIO(hdr))
        donor_maps[dname] = {t["name"]: t for t in tensors}
        report["donors"][dname] = {"url": url, "data_start": ds, "n_tensors": len(tensors)}
    for t in base_tensors:
        name = t["name"]
        if not ("ffn_" in name and "_exps" in name):
            continue
        row = {
            "name": name,
            "dims": t["dims"],
            "base_type": t["ttype_name"],
            "base_bytes": t["n_bytes"],
        }
        any_diff = False
        for dname in DONORS:
            dt = donor_maps[dname].get(name)
            if dt:
                row[dname] = {
                    "type": dt["ttype_name"],
                    "bytes": dt["n_bytes"],
                    "delta_mib": round((dt["n_bytes"] - t["n_bytes"]) / (1024 * 1024), 2),
                    "abs_start": dt["abs_start"],
                    "abs_end": dt["abs_end"],
                }
                if dt["ttype_name"] != t["ttype_name"]:
                    any_diff = True
        if any_diff:
            report["moe_diffs"].append(row)
    # Also check non-MoE diffs summary
    non_moe = []
    for t in base_tensors:
        name = t["name"]
        if "ffn_" in name and "_exps" in name:
            continue
        d1 = donor_maps["UD-IQ3_XXS"].get(name)
        d2 = donor_maps["UD-Q2_K_XL"].get(name)
        if (d1 and d1["ttype_name"] != t["ttype_name"]) or (d2 and d2["ttype_name"] != t["ttype_name"]):
            non_moe.append({
                "name": name,
                "base": t["ttype_name"],
                "base_mib": round(t["n_bytes"] / 1048576, 2),
                "iq3_xxs": d1["ttype_name"] if d1 else None,
                "iq3_delta_mib": round((d1["n_bytes"] - t["n_bytes"]) / 1048576, 2) if d1 else None,
                "q2_k_xl": d2["ttype_name"] if d2 else None,
                "q2_delta_mib": round((d2["n_bytes"] - t["n_bytes"]) / 1048576, 2) if d2 else None,
            })
    report["non_moe_diffs"] = non_moe
    Path(out_json).write_text(json.dumps(report, indent=2))
    print(f"Wrote {out_json}: {len(report["moe_diffs"])} MoE diffs, {len(non_moe)} non-MoE diffs", flush=True)


def cmd_graft(base_path: str, donor_name: str, tensor_names_csv: str, slices_dir: str, out_path: str):
    url = DONORS[donor_name]
    sdir = Path(slices_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    wanted = [x.strip() for x in tensor_names_csv.split(",") if x.strip()]
    hdr = fetch_range(url, 0, HEADER_FETCH_BYTES - 1)
    _, _, _, d_tensors = parse_gguf_stream(io.BytesIO(hdr))
    d_map = {t["name"]: t for t in d_tensors}
    # Fetch missing slices
    slice_paths: Dict[str, Path] = {}
    for nm in wanted:
        dt = d_map[nm]
        sp = sdir / f"{donor_name}__{nm}.bin"
        if not sp.exists() or sp.stat().st_size != dt["n_bytes"]:
            print(f"Fetching {donor_name} {nm} ({dt["ttype_name"]}, {dt["n_bytes"]/1048576:.2f} MiB)...", flush=True)
            t0 = time.time()
            data = fetch_range(url, dt["abs_start"], dt["abs_end"] - 1)
            sp.write_bytes(data)
            print(f"  done in {time.time()-t0:.1f}s", flush=True)
        slice_paths[nm] = sp
    # Stream-graft into out_path
    with open(base_path, "rb") as fin:
        alignment, kv_bytes, base_data_start, base_tensors = parse_gguf_stream(fin)
        # Recompute offsets
        new_infos = []
        cur_off = 0
        for t in base_tensors:
            nm = t["name"]
            if nm in slice_paths:
                dt = d_map[nm]
                ttype = dt["ttype"]
                n_bytes = dt["n_bytes"]
            else:
                ttype = t["ttype"]
                n_bytes = t["n_bytes"]
            cur_off = align_up(cur_off, alignment)
            new_infos.append((t, ttype, cur_off, n_bytes))
            cur_off += n_bytes
        hdr_buf = bytearray(kv_bytes)
        for t, ttype, new_off, _ in new_infos:
            hdr_buf += t["raw_name"]
            hdr_buf += struct.pack("<I", t["n_dims"])
            hdr_buf += t["raw_dims"]
            hdr_buf += struct.pack("<IQ", ttype, new_off)
        new_data_start = align_up(len(hdr_buf), alignment)
        hdr_buf += b"\x00" * (new_data_start - len(hdr_buf))
        with open(out_path, "wb") as fout:
            fout.write(hdr_buf)
            written = 0
            for t, ttype, new_off, n_bytes in new_infos:
                if written < new_off:
                    fout.write(b"\x00" * (new_off - written))
                    written = new_off
                nm = t["name"]
                if nm in slice_paths:
                    with open(slice_paths[nm], "rb") as fs:
                        while True:
                            buf = fs.read(CHUNK)
                            if not buf:
                                break
                            fout.write(buf)
                else:
                    fin.seek(t["abs_start"])
                    rem = n_bytes
                    while rem > 0:
                        buf = fin.read(min(CHUNK, rem))
                        assert buf, f"EOF copying {nm}"
                        fout.write(buf)
                        rem -= len(buf)
                written += n_bytes
    print(f"Grafted {out_path}: {Path(out_path).stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "inspect":
        cmd_inspect(sys.argv[2], sys.argv[3])
    elif cmd == "graft":
        cmd_graft(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])
    else:
        raise ValueError(cmd)
