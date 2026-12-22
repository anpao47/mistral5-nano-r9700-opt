// Track 11B-1: Compare MXFP4 -> col-major (IQ2_S / IQ2_XS / IQ3_XXS / Q3_K) with real M=768 imatrix variants.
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

static std::vector<float> load_f32_tensor(const char * path, const char * name) {
    TensorLoc l = find_tensor(path, name);
    std::vector<float> v(l.n_bytes / sizeof(float));
    FILE * f = fopen(path, "rb");
    read_exact(f, l.abs_offset, v.data(), l.n_bytes);
    fclose(f);
    return v;
}

static std::vector<float> compute_latent_up_col_norm2(const char * path, int il) {
    char nm[128];
    snprintf(nm, sizeof(nm), "blk.%d.ffn_latent_up.weight", il);
    TensorLoc l = find_tensor(path, nm); // [768, 3072]
    const int64_t M = l.ne[0], D = l.ne[1];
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
    return n2;
}

static void eval_quant(
        const char * label,
        ggml_type qtype,
        const std::vector<std::vector<float>> & live_cols,
        const std::vector<int> & n_lives,
        int64_t M,
        const std::vector<float> & imat,
        const std::vector<float> & lat_w) {
    const auto * tr_q = ggml_get_type_traits(qtype);
    const size_t col_b = ggml_row_size(qtype, M);
    double num = 0.0, den = 0.0, w_num = 0.0, w_den = 0.0;
    double bias_sum = 0.0, bias_cnt = 0.0;
    for (size_t i = 0; i < live_cols.size(); ++i) {
        int nl = n_lives[i];
        if (nl == 0) continue;
        std::vector<uint8_t> qbuf((size_t)nl * col_b);
        std::vector<float> deq((size_t)nl * M);
        ggml_quantize_chunk(qtype, live_cols[i].data(), qbuf.data(), 0, nl, M, imat.data());
        tr_q->to_float(qbuf.data(), deq.data(), (int64_t)nl * M);
        for (int k = 0; k < nl; ++k) {
            const float * r = live_cols[i].data() + (size_t)k * M;
            const float * q = deq.data() + (size_t)k * M;
            for (int64_t m = 0; m < M; ++m) {
                double d = (double)q[m] - (double)r[m];
                double rr = (double)r[m];
                num += d * d;
                den += rr * rr;
                double w = (double)lat_w[m];
                w_num += w * d * d;
                w_den += w * rr * rr;
                bias_sum += d;
                bias_cnt += 1.0;
            }
        }
    }
    double rel_l2 = std::sqrt(num / den);
    double w_rel_l2 = std::sqrt(w_num / w_den);
    double cos_sim = 1.0 - 0.5 * (num / den);
    double mean_bias = bias_sum / bias_cnt;
    printf("  %-16s %-8s rel_l2=%.5f  w_rel_l2=%.5f  cos~=%.5f  mean_bias=%+.6f\n",
           label, ggml_type_name(qtype), rel_l2, w_rel_l2, cos_sim, mean_bias);
}

int main(int argc, char ** argv) {
    const char * mxfp4 = "/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf";
    const char * base  = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf";
    const char * imf   = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/nemochonk_mxfp4_imatrix.gguf";
    int il = (argc > 1) ? std::atoi(argv[1]) : 3;
    int E_sample = (argc > 2) ? std::atoi(argv[2]) : 16;

    char nm_w2[128], nm_s2[128], nm_cnt[128];
    snprintf(nm_w2, sizeof(nm_w2), "blk.%d.ffn_down_exps.weight", il);
    snprintf(nm_s2, sizeof(nm_s2), "blk.%d.ffn_latent_up.weight.in_sum2", il);
    snprintf(nm_cnt, sizeof(nm_cnt), "blk.%d.ffn_latent_up.weight.counts", il);

    TensorLoc lw2 = find_tensor(mxfp4, nm_w2);
    const int64_t K = lw2.ne[0], M = lw2.ne[1], E = lw2.ne[2];
    const size_t e_bytes = lw2.n_bytes / E;

    auto s2 = load_f32_tensor(imf, nm_s2);
    auto cnt = load_f32_tensor(imf, nm_cnt);
    std::vector<float> imat_ones(M, 1.0f);
    std::vector<float> imat_in(M);
    for (int64_t m = 0; m < M; ++m) imat_in[m] = s2[m] / std::max(cnt[0], 1e-12f);
    auto imat_cn2 = compute_latent_up_col_norm2(base, il);
    std::vector<float> imat_prod(M);
    for (int64_t m = 0; m < M; ++m) imat_prod[m] = imat_in[m] * imat_cn2[m];
    auto norm_mean = [](std::vector<float> & v) {
        double s = 0.0; for (float x : v) s += x;
        float inv = (float)(v.size() / std::max(s, 1e-12));
        for (float & x : v) x *= inv;
    };
    norm_mean(imat_in);
    norm_mean(imat_cn2);
    norm_mean(imat_prod);

    FILE * f = fopen(mxfp4, "rb");
    std::vector<uint8_t> raw(e_bytes);
    std::vector<float> f_row((size_t)M * K);
    const auto * tr_mx = ggml_get_type_traits(lw2.type);
    std::vector<std::vector<float>> live_cols(E_sample);
    std::vector<int> n_lives(E_sample);

    int64_t dead_tot = 0;
    for (int i = 0; i < E_sample; ++i) {
        int e = (int)((int64_t)i * E / E_sample);
        read_exact(f, lw2.abs_offset + (size_t)e * e_bytes, raw.data(), e_bytes);
        tr_mx->to_float(raw.data(), f_row.data(), M * K);
        uint32_t rng = 0x9e3779b9u ^ ((uint32_t)il * 2654435761u) ^ ((uint32_t)e * 2246822519u);
        if (rng == 0u) rng = 1u;
        int nl = 0;
        live_cols[i].reserve((size_t)K * M);
        for (int64_t k = 0; k < K; ++k) {
            bool dead = true;
            for (int64_t m = 0; m < M; ++m) if (f_row[(size_t)m * K + k] != 0.0f) { dead = false; break; }
            if (dead) { dead_tot++; continue; }
            for (int64_t m = 0; m < M; ++m) {
                float v = f_row[(size_t)m * K + k];
                if (v == 0.0f) {
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    v = (rng & 1u) ? -1e-7f : 1e-7f;
                }
                live_cols[i].push_back(v);
            }
            nl++;
        }
        n_lives[i] = nl;
    }
    fclose(f);

    printf("=== blk.%d (%d/%lld experts, dead=%lld) ===\n", il, E_sample, (long long)E, (long long)dead_tot);
    for (ggml_type qt : { GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_Q3_K }) {
        eval_quant("ones",        qt, live_cols, n_lives, M, imat_ones, imat_cn2);
        eval_quant("in_sum2",     qt, live_cols, n_lives, M, imat_in,   imat_cn2);
        eval_quant("col_norm2",   qt, live_cols, n_lives, M, imat_cn2,  imat_cn2);
        eval_quant("in_sum2*cn2", qt, live_cols, n_lives, M, imat_prod, imat_cn2);
    }
    return 0;
}
