// Track 11A-1: Simulate 1-bit vs 2-bit (affine g=128, sym g=128, affine g=64) row-level top-M screening
// on actual 245 BF16NoIQ1S decode hidden states against exact output.weight (Q5_K, 262144 x 3072).
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <omp.h>

struct StepRec {
    int32_t top64_ids[64];
    float   top64_vals[64];
    float   kl_denom_t06;
    float   kl_denom_t07;
};

static void read_exact(FILE * f, size_t off, void * dst, size_t n) {
    fseeko(f, (off_t)off, SEEK_SET);
    size_t got = fread(dst, 1, n, f);
    if (got != n) { fprintf(stderr, "short read %zu/%zu\n", got, n); exit(1); }
}

static void eval_scheme(
        const char * name,
        int mode, // 0=1bit-g128, 1=2bit-affine-g128, 2=2bit-sym-g128, 3=2bit-affine-g64
        const std::vector<float> & W_full, // [R, K]
        const std::vector<float> & X,      // [N, K]
        const std::vector<StepRec> & ref,  // [N]
        const std::vector<int> & Ms,
        int64_t R, int64_t K, int N) {

    const int64_t G = (mode == 3) ? 64 : 128;
    const int64_t n_g = K / G;
    const int nM = (int)Ms.size();

    // Per-step accumulators for each M
    std::vector<double> t1(nM, 0), r40(nM, 0), r64(nM, 0);
    std::vector<double> kl06_64(nM, 0), kl07_64(nM, 0), kl06_40(nM, 0), kl07_40(nM, 0);
    std::vector<double> max_kl07_64(nM, 0);
    // For each row, we can compute all N scores in parallel over rows, accumulating into a [N, R] float?
    // 245 * 262144 * 4 = 256 MiB! Fits easily in 59 GiB RAM!
    std::vector<float> scores((size_t)N * (size_t)R);

    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < R; ++r) {
        const float * w = W_full.data() + (size_t)r * K;
        std::vector<float> wq(K);
        for (int64_t g = 0; g < n_g; ++g) {
            const float * wg = w + g * G;
            float * qg = wq.data() + g * G;
            if (mode == 0) {
                double asum = 0.0;
                for (int64_t i = 0; i < G; ++i) asum += std::fabs(wg[i]);
                float sc = (float)(asum / (double)G);
                for (int64_t i = 0; i < G; ++i) qg[i] = (wg[i] >= 0.0f) ? sc : -sc;
            } else if (mode == 1 || mode == 3) {
                float wmin = 1e30f, wmax = -1e30f;
                for (int64_t i = 0; i < G; ++i) {
                    wmin = std::min(wmin, wg[i]);
                    wmax = std::max(wmax, wg[i]);
                }
                float span = wmax - wmin;
                float sc = (span > 0.0f) ? (span / 3.0f) : 0.0f;
                float inv = (span > 0.0f) ? (3.0f / span) : 0.0f;
                for (int64_t i = 0; i < G; ++i) {
                    int q = (int)std::round((wg[i] - wmin) * inv);
                    if (q < 0) q = 0; if (q > 3) q = 3;
                    qg[i] = wmin + sc * (float)q;
                }
            } else if (mode == 2) {
                float amax = 0.0f;
                for (int64_t i = 0; i < G; ++i) amax = std::max(amax, std::fabs(wg[i]));
                // 2-bit symmetric levels: {-1.5, -0.5, +0.5, +1.5} * sc
                // Minimize MSE approx with sc = amax / 1.75 or sum|w|/0.8*...
                // Optimal 4-level Lloyd-Max for Gaussian(0, sigma) is {-1.51, -0.453, +0.453, +1.51}*sigma
                // Simple linear 4-level symmetric: sc = amax / 1.5
                float sc = (amax > 0.0f) ? (amax / 1.5f) : 0.0f;
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                for (int64_t i = 0; i < G; ++i) {
                    float u = wg[i] * inv;
                    float q = (u < -1.0f) ? -1.5f : (u < 0.0f ? -0.5f : (u < 1.0f ? 0.5f : 1.5f));
                    qg[i] = q * sc;
                }
            }
        }
        for (int n = 0; n < N; ++n) {
            const float * x = X.data() + (size_t)n * K;
            float s = 0.0f;
            for (int64_t i = 0; i < K; ++i) s += wq[i] * x[i];
            scores[(size_t)n * R + r] = s;
        }
    }

    // Evaluate top-M recall & KL for each step
    const int Mmax = Ms.back();
    #pragma omp parallel
    {
        std::vector<std::pair<float, int32_t>> idx(R);
        std::vector<double> lt1(nM,0), lr40(nM,0), lr64(nM,0);
        std::vector<double> lk06_64(nM,0), lk07_64(nM,0), lk06_40(nM,0), lk07_40(nM,0), lmkl(nM,0);

        #pragma omp for schedule(static)
        for (int n = 0; n < N; ++n) {
            const float * sc = scores.data() + (size_t)n * R;
            for (int64_t r = 0; r < R; ++r) idx[r] = { sc[r], (int32_t)r };
            std::partial_sort(idx.begin(), idx.begin() + Mmax, idx.end(),
                [](const auto & a, const auto & b) { return a.first > b.first; });

            const auto & rr = ref[n];
            // Find rank of each exact top-64 token in coarse ranking
            std::vector<int> ranks(64, Mmax + 1);
            for (int k = 0; k < 64; ++k) {
                int32_t tid = rr.top64_ids[k];
                for (int m = 0; m < Mmax; ++m) {
                    if (idx[m].second == tid) { ranks[k] = m; break; }
                }
            }

            for (int mi = 0; mi < nM; ++mi) {
                int M = Ms[mi];
                if (ranks[0] < M) lt1[mi] += 1.0;
                int c40 = 0, c64 = 0;
                for (int k = 0; k < 64; ++k) {
                    if (ranks[k] < M) {
                        c64++;
                        if (k < 40) c40++;
                    }
                }
                lr40[mi] += c40;
                lr64[mi] += c64;

                // KL(p_exact || p_screened) assuming screened refines exact Q5_K on kept rows
                for (int mode_k = 0; mode_k < 4; ++mode_k) {
                    int K_cut = (mode_k < 2) ? 64 : 40;
                    double inv_t = (mode_k % 2 == 0) ? (1.0 / 0.6) : (1.0 / 0.7);
                    double mx = rr.top64_vals[0] * inv_t;
                    double zr = 0.0, zs = 0.0;
                    for (int k = 0; k < K_cut; ++k) {
                        double e = std::exp((double)rr.top64_vals[k] * inv_t - mx);
                        zr += e;
                        if (ranks[k] < M) zs += e;
                    }
                    double kl = 0.0;
                    for (int k = 0; k < K_cut; ++k) {
                        double e = std::exp((double)rr.top64_vals[k] * inv_t - mx);
                        double p = e / zr;
                        double q = (ranks[k] < M && zs > 0.0) ? (e / zs) : 1e-12;
                        if (p > 0.0) kl += p * std::log(p / std::max(q, 1e-12));
                    }
                    kl = std::max(0.0, kl);
                    if (mode_k == 0) lk06_64[mi] += kl;
                    else if (mode_k == 1) { lk07_64[mi] += kl; lmkl[mi] = std::max(lmkl[mi], kl); }
                    else if (mode_k == 2) lk06_40[mi] += kl;
                    else lk07_40[mi] += kl;
                }
            }
        }
        #pragma omp critical
        {
            for (int mi = 0; mi < nM; ++mi) {
                t1[mi] += lt1[mi]; r40[mi] += lr40[mi]; r64[mi] += lr64[mi];
                kl06_64[mi] += lk06_64[mi]; kl07_64[mi] += lk07_64[mi];
                kl06_40[mi] += lk06_40[mi]; kl07_40[mi] += lk07_40[mi];
                max_kl07_64[mi] = std::max(max_kl07_64[mi], lmkl[mi]);
            }
        }
    }

    printf("\n=== %s ===\n", name);
    for (int mi = 0; mi < nM; ++mi) {
        int M = Ms[mi];
        printf("  M=%5d: top1=%6.2f%%  top40=%6.2f%%  top64=%6.2f%% | KL_t06_k64=%.6f  KL_t07_k64=%.6f (max=%.4f) | KL_t06_k40=%.6f  KL_t07_k40=%.6f\n",
               M, 100.0*t1[mi]/N, 100.0*r40[mi]/(N*40.0), 100.0*r64[mi]/(N*64.0),
               kl06_64[mi]/N, kl07_64[mi]/N, max_kl07_64[mi],
               kl06_40[mi]/N, kl07_40[mi]/N);
    }
    fflush(stdout);
}

int main() {
    const char * model = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf";
    // Load X [245, 3072]
    FILE * fx = fopen("/tmp/p11a_x.bin", "rb");
    int32_t hdr[2]; size_t nr = fread(hdr, 4, 2, fx); (void)nr;
    int N = hdr[0], K = hdr[1];
    std::vector<float> X((size_t)N * K);
    nr = fread(X.data(), 4, (size_t)N * K, fx); (void)nr;
    fclose(fx);

    // Load decode-only refs (skip step 0 of each prompt of 50)
    FILE * fr = fopen("/tmp/p11a_ref.bin", "rb");
    std::vector<StepRec> all_ref(250);
    nr = fread(all_ref.data(), sizeof(StepRec), 250, fr); (void)nr;
    fclose(fr);
    std::vector<StepRec> ref;
    for (int i = 0; i < 250; ++i) if (i % 50 != 0) ref.push_back(all_ref[i]);
    if ((int)ref.size() != N) { fprintf(stderr, "mismatch %zu vs %d\n", ref.size(), N); return 1; }

    // Load output.weight (Q5_K [3072, 262144]) and dequant to F32
    gguf_init_params gp = { true, nullptr };
    gguf_context * ctx = gguf_init_from_file(model, gp);
    int64_t tid = gguf_find_tensor(ctx, "output.weight");
    ggml_type tt = gguf_get_tensor_type(ctx, tid);
    const int64_t * ne = gguf_get_tensor_ne(ctx, tid);
    size_t off = gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, tid);
    size_t sz = gguf_get_tensor_size(ctx, tid);
    int64_t R = ne[1];
    printf("output.weight: type=%s ne=[%lld,%lld] bytes=%.1f MiB\n", ggml_type_name(tt), (long long)ne[0], (long long)R, sz/1048576.0);
    gguf_free(ctx);

    std::vector<uint8_t> raw(sz);
    FILE * fm = fopen(model, "rb");
    read_exact(fm, off, raw.data(), sz);
    fclose(fm);

    std::vector<float> W((size_t)R * K);
    ggml_get_type_traits(tt)->to_float(raw.data(), W.data(), R * K);
    raw.clear(); raw.shrink_to_fit();

    // Sanity check exact logits match p11a_ref.bin on step 0!
    {
        float dot0 = 0.0f;
        int32_t id0 = ref[0].top64_ids[0];
        for (int k = 0; k < K; ++k) dot0 += W[(size_t)id0 * K + k] * X[k];
        printf("Sanity step0 tok=%d: ref=%.5f sim_exact=%.5f (diff=%.6f)\n", id0, ref[0].top64_vals[0], dot0, dot0 - ref[0].top64_vals[0]);
    }

    eval_scheme("1-bit sign g=128 (108 MiB)", 0, W, X, ref, {512, 1024, 2048, 4096, 8192}, R, K, N);
    eval_scheme("2-bit affine g=128 (216 MiB)", 1, W, X, ref, {256, 512, 1024, 2048, 4096, 8192}, R, K, N);
    eval_scheme("2-bit sym g=128 (204 MiB)", 2, W, X, ref, {256, 512, 1024, 2048, 4096, 8192}, R, K, N);
    eval_scheme("2-bit affine g=64 (228 MiB)", 3, W, X, ref, {256, 512, 1024, 2048, 4096, 8192}, R, K, N);
    return 0;
}
