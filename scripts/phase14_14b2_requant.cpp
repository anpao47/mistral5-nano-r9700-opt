// Track 14B-2: Re-quantize selected dense tensors from MXFP4 GGUF (Q8_0 source)
// using nemochonk_mxfp4_imatrix.gguf and emit raw quantized blobs for GGUF splicing.
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <omp.h>

struct TLoc {
    ggml_type type;
    int64_t ne[4];
    size_t abs_offset;
    size_t n_bytes;
};

static bool find_tensor(gguf_context * ctx, const char * name, TLoc & out) {
    int64_t tid = gguf_find_tensor(ctx, name);
    if (tid < 0) return false;
    out.type = gguf_get_tensor_type(ctx, tid);
    out.n_bytes = gguf_get_tensor_size(ctx, tid);
    out.abs_offset = gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, tid);
    const int64_t * ne = gguf_get_tensor_ne(ctx, tid);
    for (int i = 0; i < 4; ++i) out.ne[i] = ne[i];
    return true;
}

static void read_exact(FILE * f, size_t off, void * dst, size_t n) {
    if (fseeko(f, (off_t)off, SEEK_SET) != 0) { perror("fseeko"); exit(1); }
    if (fread(dst, 1, n, f) != n) { fprintf(stderr, "short read %zu\n", n); exit(1); }
}

static ggml_type parse_type(const std::string & s) {
    if (s == "Q4_K")   return GGML_TYPE_Q4_K;
    if (s == "Q5_K")   return GGML_TYPE_Q5_K;
    if (s == "IQ4_XS") return GGML_TYPE_IQ4_XS;
    if (s == "Q6_K")   return GGML_TYPE_Q6_K;
    if (s == "F16")    return GGML_TYPE_F16;
    fprintf(stderr, "Unknown type %s\n", s.c_str()); exit(1);
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "Usage: %s <mxfp4.gguf> <imatrix.gguf> <spec.txt> <out_dir>\n", argv[0]);
        return 1;
    }
    const char * mxfp4_path = argv[1];
    const char * imat_path  = argv[2];
    const char * spec_path  = argv[3];
    const std::string out_dir = argv[4];

    gguf_init_params p = { true, nullptr };
    gguf_context * mctx = gguf_init_from_file(mxfp4_path, p);
    gguf_context * ictx = gguf_init_from_file(imat_path, p);
    if (!mctx || !ictx) { fprintf(stderr, "Failed to open gguf\n"); return 1; }

    FILE * fm = fopen(mxfp4_path, "rb");
    FILE * fi = fopen(imat_path, "rb");
    if (!fm || !fi) { perror("fopen"); return 1; }

    std::ifstream sf(spec_path);
    std::string tname, qstr;
    int done = 0;
    while (sf >> tname >> qstr) {
        ggml_type dst_t = parse_type(qstr);
        TLoc ml {};
        if (!find_tensor(mctx, tname.c_str(), ml)) {
            fprintf(stderr, "Missing %s in mxfp4\n", tname.c_str());
            return 1;
        }
        int64_t ne0 = ml.ne[0];
        int64_t nrows = ml.ne[1] * ml.ne[2] * ml.ne[3];
        int64_t ne = ne0 * nrows;

        std::vector<uint8_t> src_raw(ml.n_bytes);
        read_exact(fm, ml.abs_offset, src_raw.data(), ml.n_bytes);
        std::vector<float> wf((size_t)ne);
        if (ml.type == GGML_TYPE_F32) {
            std::memcpy(wf.data(), src_raw.data(), (size_t)ne * sizeof(float));
        } else {
            ggml_get_type_traits(ml.type)->to_float(src_raw.data(), wf.data(), ne);
        }

        // Load imatrix = in_sum2 / counts
        std::vector<float> imat;
        const float * imat_ptr = nullptr;
        TLoc is2 {}, icnt {};
        if (find_tensor(ictx, (tname + ".in_sum2").c_str(), is2) &&
            find_tensor(ictx, (tname + ".counts").c_str(), icnt) &&
            is2.ne[0] == ne0) {
            imat.resize((size_t)ne0);
            read_exact(fi, is2.abs_offset, imat.data(), (size_t)ne0 * sizeof(float));
            float cnt = 1.0f;
            read_exact(fi, icnt.abs_offset, &cnt, sizeof(float));
            if (cnt > 0.0f) {
                for (float & v : imat) v /= cnt;
            }
            imat_ptr = imat.data();
        }

        const size_t row_bytes = ggml_row_size(dst_t, ne0);
        std::vector<uint8_t> dst_raw((size_t)nrows * row_bytes);

        #pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < nrows; ++r) {
            ggml_quantize_chunk(dst_t, wf.data() + r * ne0, dst_raw.data() + (size_t)r * row_bytes,
                                0, 1, ne0, imat_ptr);
        }

        std::string out_p = out_dir + "/" + tname + ".bin";
        FILE * fo = fopen(out_p.c_str(), "wb");
        if (!fo) { perror(out_p.c_str()); return 1; }
        if (fwrite(dst_raw.data(), 1, dst_raw.size(), fo) != dst_raw.size()) {
            fprintf(stderr, "short write %s\n", out_p.c_str()); return 1;
        }
        fclose(fo);
        done++;
    }
    fprintf(stderr, "Quantized %d tensors cleanly\n", done);
    fclose(fm); fclose(fi);
    gguf_free(mctx); gguf_free(ictx);
    return 0;
}
