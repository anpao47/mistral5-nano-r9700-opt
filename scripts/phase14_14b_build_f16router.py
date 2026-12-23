#!/usr/bin/env python3
"""Build Track 14B-1 GGUF: BF16NoIQ1S with ffn_gate_inp.weight converted F32 -> F16."""
import io, os, struct, sys
from pathlib import Path
import numpy as np

SRC = Path("/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf")
DST = Path("/home/<user>/Models/mistral5-nano/phase14-custom/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S-F16Router.gguf")
ALIGN = 32
CHUNK = 64 * 1024 * 1024

GGML_QUANT_SIZES = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 29: (256, 56), 30: (1, 2), 39: (32, 17),
}

def align_up(x, a=ALIGN):
    r = x % a
    return x if r == 0 else x + (a - r)

def read_str(f):
    raw_len = f.read(8)
    (n,) = struct.unpack("<Q", raw_len)
    s = f.read(n)
    return raw_len + s, s.decode("utf-8")

def skip_val(f, vt):
    sizes = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    if vt in sizes: f.seek(sizes[vt], io.SEEK_CUR)
    elif vt == 8:
        (n,) = struct.unpack("<Q", f.read(8)); f.seek(n, io.SEEK_CUR)
    elif vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        for _ in range(cnt): skip_val(f, et)
    else: raise ValueError(vt)

def main():
    assert SRC.exists()
    with open(SRC, "rb") as f:
        magic = f.read(4); assert magic == b"GGUF"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        kv_start = f.tell()
        for _ in range(n_kv):
            read_str(f); vt = struct.unpack("<I", f.read(4))[0]; skip_val(f, vt)
        kv_end = f.tell()
        f.seek(0)
        header_and_kv = f.read(kv_end)

        tensors = []
        for _ in range(n_tensors):
            raw_name, name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            raw_dims = f.read(8 * nd)
            dims = struct.unpack(f"<{nd}Q", raw_dims)
            tt, off = struct.unpack("<IQ", f.read(12))
            ne = 1
            for d in dims: ne *= d
            blk, bsz = GGML_QUANT_SIZES[tt]
            nbytes = (ne // blk) * bsz
            tensors.append((raw_name, name, nd, raw_dims, dims, tt, off, nbytes, ne))
        src_data_base = align_up(f.tell())

        # Compute new offsets
        cur_off = 0
        out_meta = bytearray(header_and_kv)
        plan = []
        converted = 0
        saved_bytes = 0
        for raw_name, name, nd, raw_dims, dims, tt, src_off, nbytes, ne in tensors:
            if name.endswith(".ffn_gate_inp.weight") and tt == 0:
                new_tt = 1  # F16
                new_nb = ne * 2
                converted += 1
                saved_bytes += (nbytes - new_nb)
            else:
                new_tt = tt
                new_nb = nbytes
            out_meta.extend(raw_name)
            out_meta.extend(struct.pack("<I", nd))
            out_meta.extend(raw_dims)
            out_meta.extend(struct.pack("<IQ", new_tt, cur_off))
            plan.append((name, src_off, nbytes, tt, new_tt, cur_off, new_nb))
            cur_off = align_up(cur_off + new_nb)
        dst_data_base = align_up(len(out_meta))
        out_meta.extend(b"\x00" * (dst_data_base - len(out_meta)))

        print(f"Converting {converted} ffn_gate_inp tensors F32->F16, saving {saved_bytes/1048576:.2f} MiB", flush=True)
        tmp = DST.with_suffix(".gguf.tmp")
        with open(tmp, "wb") as out:
            out.write(out_meta)
            for name, src_off, src_nb, tt, new_tt, dst_off, dst_nb in plan:
                assert out.tell() == dst_data_base + dst_off
                f.seek(src_data_base + src_off)
                if tt == 0 and new_tt == 1:
                    buf = f.read(src_nb)
                    arr = np.frombuffer(buf, dtype=np.float32)
                    max_abs = float(np.max(np.abs(arr)))
                    assert max_abs < 65000.0, f"Overflow risk on {name}: {max_abs}"
                    f16 = arr.astype(np.float16).tobytes()
                    assert len(f16) == dst_nb
                    out.write(f16)
                else:
                    rem = src_nb
                    while rem > 0:
                        b = f.read(min(rem, CHUNK))
                        out.write(b)
                        rem -= len(b)
                pad = align_up(dst_nb) - dst_nb
                if pad: out.write(b"\x00" * pad)
        tmp.replace(DST)
        print(f"Wrote {DST} ({DST.stat().st_size/1073741824:.2f} GiB)", flush=True)

if __name__ == "__main__":
    main()
