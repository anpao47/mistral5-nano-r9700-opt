#!/usr/bin/env python3
"""Build Track 14B-2A (DenseTrim-v1) GGUF and screen PPL + canon5 + acc + VRAM."""
import io, json, os, re, shutil, struct, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT, start_server
from phase0_gate3_mtp import PROMPTS, MTP_MXFP4
from phase14_14b1_verify import run_ppl, run_canon5, BASE, EVAL_TXT, DVM3

MXFP4 = "/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
IMAT  = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/nemochonk_mxfp4_imatrix.gguf"
CAND  = Path("/home/<user>/Models/mistral5-nano/phase14-custom/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S-DenseTrim-v1.gguf")
OUT_JSON = REPO_ROOT / "runs/phase14/track14b/14b2a_densetrim_v1_verify.json"

TYPE_ID = {"F32": 0, "F16": 1, "Q8_0": 8, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ4_XS": 23}
GGML_QUANT_SIZES = {
    0:(1,4),1:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(32,24),8:(32,34),9:(32,36),
    10:(256,84),11:(256,110),12:(256,144),13:(256,176),14:(256,210),15:(256,292),
    16:(256,66),17:(256,74),18:(256,98),19:(256,50),20:(32,18),21:(256,110),
    22:(256,82),23:(256,136),29:(256,56),30:(1,2),39:(32,17),
}
ALIGN = 32
CHUNK = 64 * 1024 * 1024

def align_up(x, a=ALIGN): r = x % a; return x if r == 0 else x + (a - r)
def read_str(f):
    rl = f.read(8); (n,) = struct.unpack("<Q", rl); s = f.read(n); return rl + s, s.decode("utf-8")
def skip_val(f, vt):
    sizes = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    if vt in sizes: f.seek(sizes[vt], io.SEEK_CUR)
    elif vt == 8: (n,) = struct.unpack("<Q", f.read(8)); f.seek(n, io.SEEK_CUR)
    elif vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        for _ in range(cnt): skip_val(f, et)

def build_gguf():
    # Parse BASE header to find exact layer indices and build conservative middle-layer spec
    with open(BASE, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv): read_str(f); skip_val(f, struct.unpack("<I", f.read(4))[0])
        kv_end = f.tell(); f.seek(0); header_and_kv = f.read(kv_end)
        tensors = []
        for _ in range(n_tensors):
            rn, nm = read_str(f); nd = struct.unpack("<I", f.read(4))[0]
            rd = f.read(8 * nd); dims = struct.unpack(f"<{nd}Q", rd)
            tt, off = struct.unpack("<IQ", f.read(12))
            ne = 1
            for d in dims: ne *= d
            blk, bsz = GGML_QUANT_SIZES[tt]
            tensors.append((rn, nm, nd, rd, dims, tt, off, (ne // blk) * bsz, ne))
        src_data_base = align_up(f.tell())

        # Build spec for DenseTrim-v1
        spec = {}
        for _, nm, _, _, dims, tt, _, _, _ in tensors:
            if not nm.startswith("blk."): continue
            blk_i = int(nm.split(".")[1])
            suf = nm.split(".", 2)[2]
            if suf in ("ffn_up_shexp.weight", "ffn_down_shexp.weight") and 5 <= blk_i <= 34 and tt == 13:
                spec[nm] = "Q4_K"
            elif suf == "attn_gate.weight" and 4 <= blk_i <= 36 and tt == 14:
                spec[nm] = "Q4_K"
            elif suf == "attn_output.weight" and 4 <= blk_i <= 36 and tt == 14:
                spec[nm] = "Q5_K"
            elif suf in ("attn_q.weight", "attn_output.weight") and blk_i in (7, 12, 17, 22, 27, 32) and tt == 13:
                spec[nm] = "Q4_K"
            elif suf in ("ffn_latent_down.weight", "ffn_latent_up.weight") and 5 <= blk_i <= 34 and tt == 8:
                spec[nm] = "Q5_K"

        blob_dir = Path("/tmp/p14_14b2a_blobs")
        if blob_dir.exists(): shutil.rmtree(blob_dir)
        blob_dir.mkdir(parents=True)
        spec_p = blob_dir / "spec.txt"
        spec_p.write_text("".join(f"{k} {v}\n" for k, v in sorted(spec.items())))
        print(f"Quantizing {len(spec)} tensors from MXFP4 Q8_0 + imatrix...", flush=True)
        subprocess.run(["/tmp/phase14_14b2_requant", MXFP4, IMAT, str(spec_p), str(blob_dir)], check=True)

        # Splice into new GGUF
        cur_off = 0
        out_meta = bytearray(header_and_kv)
        plan = []
        saved = 0
        for rn, nm, nd, rd, dims, tt, src_off, src_nb, ne in tensors:
            if nm in spec:
                new_tt = TYPE_ID[spec[nm]]
                blk, bsz = GGML_QUANT_SIZES[new_tt]
                new_nb = (ne // blk) * bsz
                saved += (src_nb - new_nb)
                blob_p = blob_dir / f"{nm}.bin"
                assert blob_p.stat().st_size == new_nb, f"size mismatch {nm}"
            else:
                new_tt = tt; new_nb = src_nb; blob_p = None
            out_meta.extend(rn); out_meta.extend(struct.pack("<I", nd)); out_meta.extend(rd)
            out_meta.extend(struct.pack("<IQ", new_tt, cur_off))
            plan.append((nm, src_off, src_nb, cur_off, new_nb, blob_p))
            cur_off = align_up(cur_off + new_nb)
        dst_data_base = align_up(len(out_meta))
        out_meta.extend(b"\x00" * (dst_data_base - len(out_meta)))
        print(f"Splicing {len(spec)} tensors, saving {saved/1048576:.2f} MiB...", flush=True)
        tmp = CAND.with_suffix(".gguf.tmp")
        with open(tmp, "wb") as out:
            out.write(out_meta)
            for nm, src_off, src_nb, dst_off, dst_nb, blob_p in plan:
                assert out.tell() == dst_data_base + dst_off
                if blob_p is not None:
                    out.write(blob_p.read_bytes())
                else:
                    f.seek(src_data_base + src_off)
                    rem = src_nb
                    while rem > 0:
                        b = f.read(min(rem, CHUNK)); out.write(b); rem -= len(b)
                pad = align_up(dst_nb) - dst_nb
                if pad: out.write(b"\x00" * pad)
        tmp.replace(CAND)
        shutil.rmtree(blob_dir)
        print(f"Wrote {CAND} ({CAND.stat().st_size/1073741824:.2f} GiB), saved {saved/1048576:.2f} MiB", flush=True)
        return len(spec), round(saved / 1048576.0, 2)

def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    n_t, saved_mib = build_gguf()
    data = {"n_tensors": n_t, "saved_mib": saved_mib, "ppl_base": 7.3552}
    data["ppl_cand"] = run_ppl("densetrim_v1", str(CAND))
    data["ppl_delta"] = round(data["ppl_cand"]["ppl"] - 7.3552, 4)
    print(f"[14B-2A PPL DELTA] {data['ppl_delta']:+.4f}", flush=True)
    # Screen canon5 d0_greedy, d2_greedy, d2_sampled (ABBA vs BASE)
    for cell, dmax, temp in [("d0_greedy", 0, 0.0), ("d2_greedy", 2, 0.0), ("d2_sampled", 2, 0.6)]:
        runs = {}
        for leg, mp in [("A1", BASE), ("B1", str(CAND)), ("B2", str(CAND)), ("A2", BASE)]:
            runs[leg] = run_canon5(mp, dmax, temp, f"14b2a_{cell}_{leg}")
            print(f"[ABBA {cell}] {leg}: tps={runs[leg]['tps']} acc={runs[leg]['acc']} vram={runs[leg]['peak_vram_mib']}", flush=True)
        at = 0.5*(runs["A1"]["tps"] + runs["A2"]["tps"])
        bt = 0.5*(runs["B1"]["tps"] + runs["B2"]["tps"])
        dp = round(100.0*(bt - at)/at, 2)
        data[cell] = {"base_tps": round(at, 2), "cand_tps": round(bt, 2), "delta_pct": dp,
                      "acc_base": runs["A1"]["acc"], "acc_cand": runs["B1"]["acc"],
                      "vram_base": runs["A1"]["peak_vram_mib"], "vram_cand": runs["B1"]["peak_vram_mib"]}
        print(f"[ABBA-SUM {cell}] base={at:.2f} cand={bt:.2f} delta={dp:+.2f}% acc={runs['A1']['acc']}->{runs['B1']['acc']}", flush=True)
    OUT_JSON.write_text(json.dumps(data, indent=2) + "\n")
    print("Wrote", OUT_JSON, flush=True)

if __name__ == "__main__":
    main()
