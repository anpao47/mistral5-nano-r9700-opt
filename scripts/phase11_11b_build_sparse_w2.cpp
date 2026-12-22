// Track 11B-1: Permute w1 rows & transpose/quantize MXFP4 w2 columns to col-major [768, 4096, 512]
// using deterministic +/-1e-7f zero-sign dither and exact col_norm2 (||ffn_latent_up[:, m]||_2^2) importance vector.
// Usage: build_sparse_w2_11b <mxfp4.gguf> <bf16noiq1s.gguf> <blk_idx> <IQ2_S|IQ3_XXS|IQ2_XS> <out_w1.bin> <out_w2.bin>
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <omp.h>

struct TensorLoc {
    ggml_type type;
    int64_t ne[4];
    size_t abs_offset;
    size_t n_bytes;
};

static TensorLoc find_tensor(const char * path, const char * name) {
    gguf_init_params p = { true, nullptr };
    gguf_context * ctx = gguf_init_from_file(path, p);
    if (!ctx) { fprintf(stderr, "Failed to open %s\n", path); exit(1); }
    int64_t tid = gguf_find_tensor(ctx, name);
    if (tid < 0) { fprintf(stderr, "Tensor %s not found in %s\n", name, path); exit(1); }
    TensorLoc loc {};
    loc.type = gguf_get_tensor_type(ctx, tid);
    loc.n_bytes = gguf_get_tensor_size(ctx, tid);
    loc.abs_offset = gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, tid);
    const int64_t * ne = gguf_get_tensor_ne(ctx, tid);
    for (int i = 0; i < 4; ++i) loc.ne[i] = ne[i];
    gguf_free(ctx);
    return loc;
}

static void read_exact(FILE * f, size_t off, void * dst, size_t n) {
    if (fseeko(f, (off_t)off, SEEK_SET) != 0) { perror("fseeko"); exit(1); }
    size_t got = fread(dst, 1, n, f);
    if (got != n) { fprintf(stderr, "short read %zu/%zu\n", got, n); exit(1); }
}

static void write_exact(const char * path, const void * src, size_t n) {
    FILE * f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    size_t put = fwrite(src, 1, n, f);
    fclose(f);
    if (put != n) { fprintf(stderr, "short write %zu/%zu\n", put, n); exit(1); }
}

static std::vector<float> compute_col_norm2(const char * path, int il, int64_t M) {
    char nm[128];
    snprintf(nm, sizeof(nm), "blk.%d.ffn_latent_up.weight", il);
    TensorLoc l = find_tensor(path, nm);
    if (l.ne[0] != M) { fprintf(stderr, "latent_up ne[0]=%lld != %lld\n", (long long)l.ne[0], (long long)M); exit(1); }
    int64_t D = l.ne[1];
    std::vector<uint8_t> raw(l.n_bytes);
    FILE * f = fopen(path, "rb");
    read_exact(f, l.abs_offset, raw.data(), l.n_bytes);
    fclose(f);
    std::vector<float> wf((size_t)M * (size_t)D);
    ggml_get_type_traits(l.type)->to_float(raw.data(), wf.data(), M * D);
    std::vector<float> n2(M, 0.0f);
    for (int64_t d = 0; d < D; ++d) {
        const float * row = wf.data() + d * M;
        for (int64_t m = 0; m < M; ++m) n2[m] += row[m] * row[m];
    }
    double sum = 0.0;
    for (float x : n2) sum += x;
    float inv = (float)((double)M / std::max(sum, 1e-12));
    for (float & x : n2) x = std::max(x * inv, 1e-4f);
    return n2;
}

int main(int argc, char ** argv) {
    if (argc < 7) {
        fprintf(stderr, "Usage: %s <mxfp4> <bf16noiq1s> <blk> <qtype> <out_w1> <out_w2>\n", argv[0]);
        return 1;
    }
    const char * mxfp4_path = argv[1];
    const char * bf16_path  = argv[2];
    const int il            = std::atoi(argv[3]);
    const char * qname      = argv[4];
    const char * out_w1     = argv[5];
    const char * out_w2     = argv[6];

    ggml_type dst_w2_type = GGML_TYPE_IQ2_S;
    if (std::strcmp(qname, "IQ2_S") == 0) dst_w2_type = GGML_TYPE_IQ2_S;
    else if (std::strcmp(qname, "IQ2_XS") == 0) dst_w2_type = GGML_TYPE_IQ2_XS;
    else if (std::strcmp(qname, "IQ3_XXS") == 0) dst_w2_type = GGML_TYPE_IQ3_XXS;
    else if (std::strcmp(qname, "Q3_K") == 0) dst_w2_type = GGML_TYPE_Q3_K;
    else { fprintf(stderr, "Bad qtype %s\n", qname); return 1; }

    std::string w2_name = "blk." + std::to_string(il) + ".ffn_down_exps.weight";
    std::string w1_name = "blk." + std::to_string(il) + ".ffn_up_exps.weight";
    TensorLoc lw2_ref = find_tensor(mxfp4_path, w2_name.c_str());
    TensorLoc lw1_src = find_tensor(bf16_path,  w1_name.c_str());

    const int64_t K = lw2_ref.ne[0]; // 4096
    const int64_t M = lw2_ref.ne[1]; // 768
    const int64_t E = lw2_ref.ne[2]; // 512
    const size_t w2_ref_exp_bytes = lw2_ref.n_bytes / (size_t)E;
    const size_t w1_row_bytes     = ggml_row_size(lw1_src.type, M);
    const size_t w1_exp_bytes     = w1_row_bytes * (size_t)K;
    const size_t w2_col_bytes     = ggml_row_size(dst_w2_type, M);
    const size_t w2_dst_exp_bytes = w2_col_bytes * (size_t)K;

    std::vector<float> imat = compute_col_norm2(bf16_path, il, M);

    std::vector<uint8_t> buf_w2_ref(lw2_ref.n_bytes);
    std::vector<uint8_t> buf_w1_src(lw1_src.n_bytes);
    {
        FILE * fm = fopen(mxfp4_path, "rb");
        FILE * fb = fopen(bf16_path, "rb");
        read_exact(fm, lw2_ref.abs_offset, buf_w2_ref.data(), lw2_ref.n_bytes);
        read_exact(fb, lw1_src.abs_offset, buf_w1_src.data(), lw1_src.n_bytes);
        fclose(fm);
        fclose(fb);
    }

    std::vector<uint8_t> buf_w1_dst(lw1_src.n_bytes);
    std::vector<uint8_t> buf_w2_dst(w2_dst_exp_bytes * (size_t)E);
    const auto * tr_mxfp4 = ggml_get_type_traits(lw2_ref.type);

    int64_t total_dead = 0;
    #pragma omp parallel for reduction(+:total_dead) schedule(dynamic, 4)
    for (int64_t e = 0; e < E; ++e) {
        std::vector<float> f_row((size_t)M * (size_t)K);
        std::vector<float> f_col_perm((size_t)M * (size_t)K);
        const uint8_t * src_w2_e = buf_w2_ref.data() + (size_t)e * w2_ref_exp_bytes;
        tr_mxfp4->to_float(src_w2_e, f_row.data(), M * K);

        std::vector<int> live_idx;
        live_idx.reserve((size_t)K);
        int64_t dead_e = 0;
        for (int64_t k = 0; k < K; ++k) {
            bool dead = true;
            for (int64_t m = 0; m < M; ++m) {
                if (f_row[(size_t)m * (size_t)K + (size_t)k] != 0.0f) { dead = false; break; }
            }
            if (dead) dead_e++;
            else live_idx.push_back((int)k);
        }
        const int64_t n_live = (int64_t)live_idx.size();
        total_dead += dead_e;

        // 1. Raw byte-level lossless row permutation + dead-row zeroing of w1 ([768, 4096])
        const uint8_t * src_w1_e = buf_w1_src.data() + (size_t)e * w1_exp_bytes;
        uint8_t * dst_w1_e       = buf_w1_dst.data() + (size_t)e * w1_exp_bytes;
        for (int64_t nk = 0; nk < n_live; ++nk) {
            memcpy(dst_w1_e + (size_t)nk * w1_row_bytes,
                   src_w1_e + (size_t)live_idx[(size_t)nk] * w1_row_bytes,
                   w1_row_bytes);
        }
        if (n_live < K) {
            memset(dst_w1_e + (size_t)n_live * w1_row_bytes, 0, (size_t)(K - n_live) * w1_row_bytes);
        }

        // 2. Permute & transpose live columns of MXFP4 w2 into column-major [768, 4096]
        //    with deterministic +/-1e-7f zero-sign dither & col_norm2 imatrix.
        uint32_t rng = 0x9e3779b9u ^ ((uint32_t)il * 2654435761u) ^ ((uint32_t)e * 2246822519u);
        if (rng == 0u) rng = 1u;
        for (int64_t nk = 0; nk < n_live; ++nk) {
            const int ok = live_idx[(size_t)nk];
            float * col = f_col_perm.data() + (size_t)nk * (size_t)M;
            for (int64_t m = 0; m < M; ++m) {
                float v = f_row[(size_t)m * (size_t)K + (size_t)ok];
                if (v == 0.0f) {
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    v = (rng & 1u) ? -1e-7f : 1e-7f;
                }
                col[m] = v;
            }
        }

        uint8_t * dst_w2_e = buf_w2_dst.data() + (size_t)e * w2_dst_exp_bytes;
        if (n_live > 0) {
            ggml_quantize_chunk(dst_w2_type, f_col_perm.data(), dst_w2_e, 0, n_live, M, imat.data());
        }
        if (n_live < K) {
            memset(dst_w2_e + (size_t)n_live * w2_col_bytes, 0, (size_t)(K - n_live) * w2_col_bytes);
        }
    }

    write_exact(out_w1, buf_w1_dst.data(), buf_w1_dst.size());
    write_exact(out_w2, buf_w2_dst.data(), buf_w2_dst.size());
    printf("{\"blk\": %d, \"w2_type\": \"%s\", \"dead_cols\": %lld, \"w1_bytes\": %zu, \"w2_bytes\": %zu}\n",
           il, qname, (long long)total_dead, buf_w1_dst.size(), buf_w2_dst.size());
    return 0;
}
