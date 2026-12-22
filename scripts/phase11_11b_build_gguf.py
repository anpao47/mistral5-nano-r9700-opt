#!/usr/bin/env python3
"""Track 11B-1: Streaming GGUF assembler for additive BF16NoIQ1S-SparseW2-11B.gguf (24 IQ2_S + 4 IQ3_XXS)."""
import json
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp/gguf-py")
from gguf import GGMLQuantizationType, GGML_QUANT_SIZES

BASE = Path("/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf")
MXFP4 = Path("/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf")
OUT = Path("/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S-SparseW2-11B.gguf")
WORKER = "/tmp/build_sparse_w2_11b"
OUT_JSON = Path("/home/<user>/Projects/mistral5-nano-r9700-opt/runs/phase11/track11b/11b1_build.json")
GGUF_ALIGN = 32
CHUNK = 64 * 1024 * 1024
IQ3_XXS_LAYERS = {3, 4, 5, 7}


def align_up(x, a=GGUF_ALIGN):
    r = x % a
    return x if r == 0 else x + (a - r)


def read_str(f):
    raw_len = f.read(8)
    (n,) = struct.unpack("<Q", raw_len)
    s = f.read(n)
    return raw_len + s, s.decode("utf-8")


def skip_val(f, vtype):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in sizes:
        f.read(sizes[vtype])
    elif vtype == 8:
        (n,) = struct.unpack("<Q", f.read(8))
        f.read(n)
    elif vtype == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        if et in sizes:
            f.read(sizes[et] * n)
        else:
            for _ in range(n):
                skip_val(f, et)
    else:
        raise ValueError(f"Unknown vtype {vtype}")


def parse_gguf_header(path):
    with path.open("rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", magic
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        align = GGUF_ALIGN
        for _ in range(n_kv):
            _, k = read_str(f)
            (vt,) = struct.unpack("<I", f.read(4))
            if k == "general.alignment" and vt == 4:
                (align,) = struct.unpack("<I", f.read(4))
            else:
                skip_val(f, vt)
        hdr_end = f.tell()
        f.seek(0)
        base_hdr = f.read(hdr_end)
        tensors = []
        for _ in range(n_tensors):
            raw_name, name = read_str(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            raw_dims = f.read(8 * n_dims)
            dims = list(struct.unpack(f"<{n_dims}Q", raw_dims))
            ttype, off = struct.unpack("<IQ", f.read(12))
            qtype = GGMLQuantizationType(ttype)
            blk, ts = GGML_QUANT_SIZES[qtype]
            ne = 1
            for d in dims:
                ne *= d
            nbytes = (ne // blk) * ts
            tensors.append({
                "raw_name": raw_name, "name": name, "n_dims": n_dims,
                "raw_dims": raw_dims, "dims": dims, "ttype": ttype,
                "type_name": qtype.name, "offset": off, "nbytes": nbytes,
            })
        info_end = f.tell()
        data_start = align_up(info_end, align)
    return base_hdr, align, data_start, tensors


def copy_range(fi, off, nbytes, fo):
    fi.seek(off)
    rem = nbytes
    while rem > 0:
        b = fi.read(min(rem, CHUNK))
        assert b, f"EOF with {rem} left"
        fo.write(b)
        rem -= len(b)


def main():
    t0 = time.time()
    base_hdr, align, base_data, tensors = parse_gguf_header(BASE)
    moe_layers = sorted(
        int(t["name"].split(".")[1])
        for t in tensors
        if t["name"].endswith(".ffn_down_exps.weight") and t["dims"] == [4096, 768, 512, 1]
    )
    assert len(moe_layers) == 28, moe_layers
    w2_plan = {il: ("IQ3_XXS" if il in IQ3_XXS_LAYERS else "IQ2_S") for il in moe_layers}
    print(f"Plan: {sum(v=='IQ3_XXS' for v in w2_plan.values())} IQ3_XXS + {sum(v=='IQ2_S' for v in w2_plan.values())} IQ2_S", flush=True)

    cur_off = 0
    new_info = []
    plan = []
    for t in tensors:
        name = t["name"]
        new_dims = t["dims"]
        new_ttype = t["ttype"]
        new_nbytes = t["nbytes"]
        if name.endswith(".ffn_down_exps.weight") and t["dims"] == [4096, 768, 512, 1]:
            il = int(name.split(".")[1])
            qtype = GGMLQuantizationType[w2_plan[il]]
            blk, ts = GGML_QUANT_SIZES[qtype]
            new_dims = [768, 4096, 512, 1]
            new_ttype = int(qtype)
            new_nbytes = (768 * 4096 * 512 // blk) * ts
            kind = ("gen_w2", il)
        elif name.endswith(".ffn_up_exps.weight") and t["dims"] == [768, 4096, 512, 1]:
            il = int(name.split(".")[1])
            kind = ("gen_w1", il)
        else:
            kind = ("copy", t["offset"])
        raw_dims = struct.pack(f"<{len(new_dims)}Q", *new_dims)
        new_info.append(t["raw_name"] + struct.pack("<I", len(new_dims)) + raw_dims + struct.pack("<IQ", new_ttype, cur_off))
        plan.append((name, kind, new_nbytes, cur_off))
        cur_off = align_up(cur_off + new_nbytes, align)

    info_bytes = b"".join(new_info)
    out_data_start = align_up(len(base_hdr) + len(info_bytes), align)
    pad0 = out_data_start - (len(base_hdr) + len(info_bytes))

    tmp_dir = Path("/tmp/p11_11b_work")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    layer_stats = []
    total_dead = 0

    with BASE.open("rb") as fi, OUT.open("wb") as fo:
        fo.write(base_hdr)
        fo.write(info_bytes)
        if pad0:
            fo.write(b"\x00" * pad0)
        written = 0
        for name, kind, nbytes, off in plan:
            if off > written:
                fo.write(b"\x00" * (off - written))
                written = off
            if kind[0] == "copy":
                copy_range(fi, base_data + kind[1], nbytes, fo)
                written += nbytes
            else:
                il = kind[1]
                w1_bin = tmp_dir / f"w1_{il}.bin"
                w2_bin = tmp_dir / f"w2_{il}.bin"
                if kind[0] == "gen_w2":
                    if not w2_bin.exists():
                        qt = w2_plan[il]
                        p = subprocess.run([WORKER, str(MXFP4), str(BASE), str(il), qt, str(w1_bin), str(w2_bin)], capture_output=True, text=True, check=True)
                        st = json.loads(p.stdout.strip().splitlines()[-1])
                        layer_stats.append(st)
                        total_dead += st["dead_cols"]
                        print(f"[blk.{il:2d}] {qt} dead={st['dead_cols']} ({time.time()-t0:.1f}s)", flush=True)
                    with w2_bin.open("rb") as fw:
                        copy_range(fw, 0, nbytes, fo)
                    w2_bin.unlink()
                    written += nbytes
                elif kind[0] == "gen_w1":
                    if not w1_bin.exists():
                        qt = w2_plan[il]
                        p = subprocess.run([WORKER, str(MXFP4), str(BASE), str(il), qt, str(w1_bin), str(w2_bin)], capture_output=True, text=True, check=True)
                        st = json.loads(p.stdout.strip().splitlines()[-1])
                        layer_stats.append(st)
                        total_dead += st["dead_cols"]
                        print(f"[blk.{il:2d}] {qt} dead={st['dead_cols']} ({time.time()-t0:.1f}s)", flush=True)
                    with w1_bin.open("rb") as fw:
                        copy_range(fw, 0, nbytes, fo)
                    w1_bin.unlink()
                    written += nbytes
        if written < cur_off:
            fo.write(b"\x00" * (cur_off - written))

    res = {
        "out_path": str(OUT),
        "size_bytes": OUT.stat().st_size,
        "size_gib": round(OUT.stat().st_size / (1024**3), 3),
        "total_dead_cols": total_dead,
        "w2_plan": w2_plan,
        "elapsed_s": round(time.time() - t0, 1),
        "layers": sorted(layer_stats, key=lambda x: x["blk"]),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(f"DONE {OUT} ({res['size_gib']} GiB, dead={total_dead}, {res['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
