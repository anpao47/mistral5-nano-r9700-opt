#!/usr/bin/env python3
"""Track 10D-1B: Streaming GGUF assembler for additive BF16NoIQ1S-SparseW2.gguf."""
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
OUT = Path("/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S-SparseW2.gguf")
WORKER = "/tmp/build_sparse_w2"
OUT_JSON = Path("/home/<user>/Projects/mistral5-nano-r9700-opt/runs/phase10/track10d/10d1_build.json")
GGUF_ALIGN = 32
CHUNK = 64 * 1024 * 1024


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
        hdr_start = 0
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
        f.seek(hdr_start)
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
    print(f"Parsed BASE: {len(tensors)} tensors, data_start={base_data}, align={align}", flush=True)

    # Plan w2 target types: IQ2_S on Q2_K/IQ2_S layers (19), IQ2_XS on IQ2_XS/IQ2_XXS layers (9).
    moe_layers = []
    w2_plan = {}
    for t in tensors:
        if t["name"].endswith(".ffn_down_exps.weight") and t["dims"] == [4096, 768, 512, 1]:
            il = int(t["name"].split(".")[1])
            moe_layers.append(il)
            w2_plan[il] = "IQ2_S" if t["type_name"] in ("Q2_K", "IQ2_S") else "IQ2_XS"
    moe_layers.sort()
    assert len(moe_layers) == 28, moe_layers
    print(f"Plan: {sum(v=='IQ2_S' for v in w2_plan.values())} IQ2_S + {sum(v=='IQ2_XS' for v in w2_plan.values())} IQ2_XS", flush=True)

    # Build new tensor info table and copy plan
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
            qt_name = w2_plan[il]
            qtype = GGMLQuantizationType[qt_name]
            blk, ts = GGML_QUANT_SIZES[qtype]
            new_dims = [768, 4096, 512, 1]
            new_ttype = int(qtype)
            new_nbytes = (768 * 4096 * 512 // blk) * ts
        cur_off = align_up(cur_off, align)
        raw_dims = struct.pack(f"<{len(new_dims)}Q", *new_dims)
        new_info.append(t["raw_name"] + struct.pack("<I", len(new_dims)) + raw_dims + struct.pack("<IQ", new_ttype, cur_off))
        plan.append((name, cur_off, new_nbytes, base_data + t["offset"]))
        cur_off += new_nbytes

    info_bytes = b"".join(new_info)
    new_data_start = align_up(len(base_hdr) + len(info_bytes), align)
    pad_hdr = b"\x00" * (new_data_start - (len(base_hdr) + len(info_bytes)))
    print(f"Estimated output size: {(new_data_start + cur_off)/1024**3:.3f} GiB", flush=True)

    tmp_dir = Path("/tmp/sparse_w2_tmp")
    tmp_dir.mkdir(exist_ok=True)
    layer_stats = []
    total_dead = 0

    with BASE.open("rb") as fb, OUT.open("wb") as fo:
        fo.write(base_hdr)
        fo.write(info_bytes)
        fo.write(pad_hdr)
        pos = 0
        for name, dst_off, nbytes, src_off in plan:
            if dst_off > pos:
                fo.write(b"\x00" * (dst_off - pos))
                pos = dst_off
            assert pos == dst_off

            if name.endswith(".ffn_up_exps.weight") and int(name.split(".")[1]) in w2_plan:
                il = int(name.split(".")[1])
                p_w1 = tmp_dir / f"blk{il}_w1.bin"
                p_w2 = tmp_dir / f"blk{il}_w2.bin"
                if not p_w1.exists():
                    out = subprocess.check_output([WORKER, str(MXFP4), str(BASE), str(il), str(p_w1), str(p_w2), w2_plan[il]], text=True)
                    st = json.loads(out.strip().splitlines()[-1])
                    layer_stats.append(st)
                    total_dead += st["dead_cols"]
                    print(f"  [blk.{il:2d}] {st['w2_type']} dead={st['dead_cols']:6d} ({100*st['dead_cols']/2097152:5.2f}%)  elapsed={time.time()-t0:5.1f}s", flush=True)
                assert p_w1.stat().st_size == nbytes, f"w1 size mismatch blk.{il}"
                with p_w1.open("rb") as fw:
                    copy_range(fw, 0, nbytes, fo)
                p_w1.unlink()
            elif name.endswith(".ffn_down_exps.weight") and int(name.split(".")[1]) in w2_plan:
                il = int(name.split(".")[1])
                p_w1 = tmp_dir / f"blk{il}_w1.bin"
                p_w2 = tmp_dir / f"blk{il}_w2.bin"
                if not p_w2.exists():
                    out = subprocess.check_output([WORKER, str(MXFP4), str(BASE), str(il), str(p_w1), str(p_w2), w2_plan[il]], text=True)
                    st = json.loads(out.strip().splitlines()[-1])
                    layer_stats.append(st)
                    total_dead += st["dead_cols"]
                    print(f"  [blk.{il:2d}] {st['w2_type']} dead={st['dead_cols']:6d} ({100*st['dead_cols']/2097152:5.2f}%)  elapsed={time.time()-t0:5.1f}s", flush=True)
                assert p_w2.stat().st_size == nbytes, f"w2 size mismatch blk.{il}"
                with p_w2.open("rb") as fw:
                    copy_range(fw, 0, nbytes, fo)
                p_w2.unlink()
            else:
                copy_range(fb, src_off, nbytes, fo)
            pos += nbytes

    tmp_dir.rmdir()
    final_sz = OUT.stat().st_size
    assert final_sz == new_data_start + cur_off
    summary = {
        "out_path": str(OUT),
        "size_bytes": final_sz,
        "size_gib": round(final_sz / 1024**3, 3),
        "total_dead_cols": total_dead,
        "expected_dead_cols": 1272835,
        "dead_count_exact_match": total_dead == 1272835,
        "w2_plan": {str(k): v for k, v in sorted(w2_plan.items())},
        "elapsed_s": round(time.time() - t0, 1),
        "layers": sorted(layer_stats, key=lambda x: x["blk"]),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"DONE: {OUT} ({summary['size_gib']} GiB), total_dead={total_dead} (match={total_dead==1272835}), elapsed={summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
