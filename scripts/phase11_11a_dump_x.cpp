#include "llama.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <vector>

static const char * PROMPTS[] = {
    "Write a concise Python function to compute the longest increasing subsequence in O(n log n) time, with a brief explanation.",
    "Explain how RDNA 4 Infinity Cache interacts with memory-bound MoE token decoding in large language models.",
    "Compare B-trees and LSM-trees for write-heavy time-series workloads, listing concrete trade-offs.",
    "Given an array of intervals, outline an algorithm to merge overlapping intervals and prove its correctness.",
    "Summarize the difference between speculative decoding with MTP heads and n-gram suffix drafting."
};

int main() {
    const char * model_path = "/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf";
    FILE * ft = fopen("/tmp/p11a_toks.bin", "rb");
    if (!ft) { fprintf(stderr, "missing /tmp/p11a_toks.bin\n"); return 1; }
    std::vector<int32_t> toks(250);
    size_t nr = fread(toks.data(), sizeof(int32_t), 250, ft);
    fclose(ft);
    if (nr != 250) { fprintf(stderr, "bad toks count %zu\n", nr); return 1; }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("Vulkan1");
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mparams.devices = devs;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd = llama_model_n_embd_out(model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 4096; cparams.n_batch = 1024; cparams.n_ubatch = 1024;
    cparams.n_seq_max = 1; cparams.type_k = GGML_TYPE_Q8_0; cparams.type_v = GGML_TYPE_Q8_0;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.embeddings = true;
    llama_context * ctx = llama_init_from_model(model, cparams);

    FILE * fx = fopen("/tmp/p11a_x.bin", "wb");
    int32_t hdr[2] = { 245, n_embd };
    fwrite(hdr, sizeof(int32_t), 2, fx);

    int saved = 0;
    for (int p = 0; p < 5; ++p) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::string prompt = PROMPTS[p];
        std::vector<llama_token> ptoks(prompt.size() + 32);
        int nt = llama_tokenize(vocab, prompt.c_str(), prompt.size(), ptoks.data(), ptoks.size(), true, true);
        ptoks.resize(nt);
        llama_batch batch = llama_batch_get_one(ptoks.data(), ptoks.size());
        if (llama_decode(ctx, batch) != 0) return 1;
        llama_synchronize(ctx);

        for (int s = 0; s < 49; ++s) {
            llama_token t1 = toks[p * 50 + s];
            llama_batch b1 = llama_batch_get_one(&t1, 1);
            if (llama_decode(ctx, b1) != 0) return 1;
            llama_synchronize(ctx);
            const float * emb = llama_get_embeddings_ith(ctx, -1);
            if (!emb) { fprintf(stderr, "null emb\n"); return 1; }
            fwrite(emb, sizeof(float), n_embd, fx);
            saved++;
        }
    }
    fclose(fx);
    fprintf(stderr, "DUMPED %d x %d hidden states\n", saved, n_embd);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
