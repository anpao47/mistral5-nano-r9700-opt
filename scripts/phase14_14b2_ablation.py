#!/usr/bin/env python3
"""4-way dense re-quantization sensitivity ablation on BF16NoIQ1S."""
import io, json, shutil, struct, subprocess, sys
from pathlib import Path

sys.path.insert(0, "/home/<user>/Projects/mistral5-nano-r9700-opt/scripts")
from phase0_common import REPO_ROOT
from phase14_14b1_verify import run_ppl, run_canon5, BASE
from phase14_14b2_build_and_eval import MXFP4, IMAT, TYPE_ID, GGML_QUANT_SIZES, align_up, read_str, skip_val, CHUNK

TMP_GGUF = Path("/home/<user>/Models/mistral5-nano/phase14-custom/tmp_ablation.gguf")
OUT_JSON = REPO_ROOT / "runs/phase14/track14b/14b2_ablation.json"

def build_variant(name, match_fn):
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

        spec = {}
        for _, nm, _, _, dims, tt, _, _, _ in tensors:
            if not nm.startswith("blk."): continue
            blk_i = int(nm.split(".")[1])
            suf = nm.split(".", 2)[2]
            qt = match_fn(blk_i, suf, tt)
            if qt: spec[nm] = qt

        blob_dir = Path(f"/tmp/p14_abl_{name}")
        if blob_dir.exists(): shutil.rmtree(blob_dir)
        blob_dir.mkdir(parents=True)
        spec_p = blob_dir / "spec.txt"
        spec_p.write_text("".join(f"{k} {v}\n" for k, v in sorted(spec.items())))
        subprocess.run(["/tmp/phase14_14b2_requant", MXFP4, IMAT, str(spec_p), str(blob_dir)], check=True)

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
            else:
                new_tt = tt; new_nb = src_nb; blob_p = None
            out_meta.extend(rn); out_meta.extend(struct.pack("<I", nd)); out_meta.extend(rd)
            out_meta.extend(struct.pack("<IQ", new_tt, cur_off))
            plan.append((nm, src_off, src_nb, cur_off, new_nb, blob_p))
            cur_off = align_up(cur_off + new_nb)
        dst_data_base = align_up(len(out_meta))
        out_meta.extend(b"\x00" * (dst_data_base - len(out_meta)))
        with open(TMP_GGUF, "wb") as out:
            out.write(out_meta)
            for nm, src_off, src_nb, dst_off, dst_nb, blob_p in plan:
                if blob_p is not None: out.write(blob_p.read_bytes())
                else:
                    f.seek(src_data_base + src_off); rem = src_nb
                    while rem > 0:
                        b = f.read(min(rem, CHUNK)); out.write(b); rem -= len(b)
                pad = align_up(dst_nb) - dst_nb
                if pad: out.write(b"\x00" * pad)
        shutil.rmtree(blob_dir)
        return len(spec), round(saved / 1048576.0, 2)

VARIANTS = [
    ("A_shexp_q4k",  lambda i, s, t: "Q4_K" if s in ("ffn_up_shexp.weight", "ffn_down_shexp.weight") and t == 13 else None),
    ("B_wg_q5k",     lambda i, s, t: "Q5_K" if s == "attn_gate.weight" and 4 <= i <= 36 and t == 14 else None),
    ("C_wo_q5k",     lambda i, s, t: "Q5_K" if s == "attn_output.weight" and 4 <= i <= 36 and t == 14 else None),
    ("D_latent_q5k", lambda i, s, t: "Q5_K" if s in ("ffn_latent_down.weight", "ffn_latent_up.weight") and 5 <= i <= 34 and t == 8 else None),
]

def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    res = {"base_ppl": 7.3552, "base_d2_tps": 169.82, "base_d2_acc": 0.6616, "variants": {}}
    for vname, fn in VARIANTS:
        nt, saved = build_variant(vname, fn)
        ppl = run_ppl(vname, str(TMP_GGUF))
        d2 = run_canon5(str(TMP_GGUF), 2, 0.0, f"abl_{vname}")
        rec = {
            "n_tensors": nt, "saved_mib": saved,
            "ppl": ppl["ppl"], "ppl_delta": round(ppl["ppl"] - 7.3552, 4),
            "d2_tps": d2["tps"], "d2_acc": d2["acc"],
            "d2_delta_pct": round(100.0 * (d2["tps"] - 169.82) / 169.82, 2),
        }
        res["variants"][vname] = rec
        print(f"[ABL {vname}] saved={saved} MiB ppl={ppl['ppl']} ({rec['ppl_delta']:+.4f}) d2_tps={d2['tps']} ({rec['d2_delta_pct']:+.2f}%) acc={d2['acc']}", flush=True)
        TMP_GGUF.unlink(missing_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print("Wrote", OUT_JSON, flush=True)

if __name__ == "__main__":
    main()
