// Standalone end-to-end Track 11A recall & softmax KL divergence probe on live Vulkan LMHEAD_SCREEN_TOPK.
// Usage: phase11_11a_kl_probe <model.gguf> <n_steps_per_prompt> <mode: ref|screen> <out.bin>
#include "llama.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct StepRec {
    int32_t top64_ids[64];
    float   top64_vals[64];
    float   kl_denom_t06; // logsumexp over full vocab at T=0.6 (ref only)
    float   kl_denom_t07; // logsumexp over full vocab at T=0.7 (ref only)
};

static const char * PROMPTS[] = {
    "Write a concise Python function to compute the longest increasing subsequence in O(n log n) time, with a brief explanation.",
    "Explain how RDNA 4 Infinity Cache interacts with memory-bound MoE token decoding in large language models.",
    "Compare B-trees and LSM-trees for write-heavy time-series workloads, listing concrete trade-offs.",
    "Given an array of intervals, outline an algorithm to merge overlapping intervals and prove its correctness.",
    "Summarize the difference between speculative decoding with MTP heads and n-gram suffix drafting."
};

static float compute_lse(const float * logits, int32_t n, float inv_t) {
    float mx = -1e30f;
    for (int32_t i = 0; i < n; ++i) {
        float v = logits[i] * inv_t;
        if (v > mx) mx = v;
    }
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        sum += std::exp((double)(logits[i] * inv_t - mx));
    }
    return mx + (float)std::log(sum);
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <model.gguf> <n_steps> <ref|screen> <out.bin> [tokens_in.bin]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const int n_steps = std::atoi(argv[2]);
    const bool is_ref = (std::strcmp(argv[3], "ref") == 0);
    const char * out_path = argv[4];
    const char * tok_path = (argc >= 6) ? argv[5] : nullptr;

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("Vulkan1");
    if (!dev) { fprintf(stderr, "Vulkan1 not found\n"); return 1; }
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mparams.devices = devs;

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "Failed to load model\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 4096;
    cparams.n_batch = 1024;
    cparams.n_ubatch = 1024;
    cparams.n_seq_max = 1;
    cparams.type_k = GGML_TYPE_Q8_0;
    cparams.type_v = GGML_TYPE_Q8_0;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "Failed to init context\n"); return 1; }

    llama_sampler * chain = nullptr;
    if (!is_ref) {
        chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(64));
        if (!llama_set_sampler(ctx, 0, chain)) {
            fprintf(stderr, "llama_set_sampler failed\n");
            return 1;
        }
        llama_set_sampler_lmhead_screen_ok(ctx, 0, true);
    }

    // Load pre-generated greedy tokens for teacher-forcing in screen mode.
    std::vector<int32_t> forced_toks;
    if (!is_ref && tok_path) {
        FILE * ft = fopen(tok_path, "rb");
        if (!ft) { fprintf(stderr, "Failed to open tok_path\n"); return 1; }
        fseek(ft, 0, SEEK_END);
        long sz = ftell(ft);
        fseek(ft, 0, SEEK_SET);
        forced_toks.resize(sz / sizeof(int32_t));
        size_t nr = fread(forced_toks.data(), sizeof(int32_t), forced_toks.size(), ft);
        (void)nr;
        fclose(ft);
    }

    std::vector<int32_t> gen_toks;
    FILE * fout = fopen(out_path, "wb");
    if (!fout) { fprintf(stderr, "Failed to open out_path\n"); return 1; }

    std::vector<std::pair<float, int32_t>> tmp(n_vocab);
    int total_steps = 0;

    for (int p = 0; p < 5; ++p) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::string prompt = PROMPTS[p];
        std::vector<llama_token> ptoks(prompt.size() + 32);
        int nt = llama_tokenize(vocab, prompt.c_str(), prompt.size(), ptoks.data(), ptoks.size(), true, true);
        if (nt < 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
        ptoks.resize(nt);

        llama_batch batch = llama_batch_get_one(ptoks.data(), ptoks.size());
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "prefill failed\n"); return 1; }
        llama_synchronize(ctx);

        for (int s = 0; s < n_steps; ++s) {
            StepRec rec {};
            int32_t next_tok = 0;

            if (is_ref) {
                const float * logits = llama_get_logits_ith(ctx, -1);
                if (!logits) { fprintf(stderr, "null logits\n"); return 1; }
                for (int32_t i = 0; i < n_vocab; ++i) {
                    tmp[i] = { logits[i], i };
                }
                std::partial_sort(tmp.begin(), tmp.begin() + 64, tmp.end(),
                    [](const auto & a, const auto & b) {
                        return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                    });
                for (int k = 0; k < 64; ++k) {
                    rec.top64_vals[k] = tmp[k].first;
                    rec.top64_ids[k]  = tmp[k].second;
                }
                rec.kl_denom_t06 = compute_lse(logits, n_vocab, 1.0f / 0.6f);
                rec.kl_denom_t07 = compute_lse(logits, n_vocab, 1.0f / 0.7f);
                next_tok = rec.top64_ids[0];
                gen_toks.push_back(next_tok);
            } else {
                const int32_t * cands = llama_get_sampled_candidates_ith(ctx, -1);
                const float   * vals  = llama_get_sampled_logits_ith(ctx, -1);
                const uint32_t  nc    = llama_get_sampled_candidates_count_ith(ctx, -1);
                const uint32_t  nl    = llama_get_sampled_logits_count_ith(ctx, -1);
                if (!cands || !vals || nc != 64 || nl != 64) {
                    fprintf(stderr, "Bad sampled counts: cands=%p vals=%p nc=%u nl=%u\n", (void*)cands, (void*)vals, nc, nl);
                    return 1;
                }
                for (int k = 0; k < 64; ++k) {
                    rec.top64_ids[k]  = cands[k];
                    rec.top64_vals[k] = vals[k];
                }
                next_tok = forced_toks[p * n_steps + s];
            }

            fwrite(&rec, sizeof(rec), 1, fout);
            total_steps++;

            if (s + 1 < n_steps) {
                llama_token t1 = next_tok;
                llama_batch b1 = llama_batch_get_one(&t1, 1);
                if (llama_decode(ctx, b1) != 0) { fprintf(stderr, "decode step %d failed\n", s); return 1; }
                llama_synchronize(ctx);
            }
        }
    }

    fclose(fout);
    if (is_ref && tok_path) {
        FILE * ft = fopen(tok_path, "wb");
        if (ft) {
            fwrite(gen_toks.data(), sizeof(int32_t), gen_toks.size(), ft);
            fclose(ft);
        }
    }
    fprintf(stderr, "DONE mode=%s steps=%d\n", is_ref ? "ref" : "screen", total_steps);
    if (chain) {
        llama_set_sampler(ctx, 0, nullptr);
        llama_sampler_free(chain);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
