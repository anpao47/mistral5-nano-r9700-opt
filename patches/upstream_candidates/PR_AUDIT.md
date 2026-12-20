# Upstream Patch Audit — `mistral5-nano-opt2-rc1` (`0001..0024`) vs `ggml-org/llama.cpp` `master`

- **Audit date:** 2026-12-20
- **Upstream base SHA:** `a5377922fc65d365f423e58a6999dbbfddbda2bd`
- **Latest upstream `origin/master` SHA (read-only fetch):** `18e1bd7e513971330432b4d0f5b217cf5237dbc1` (+16 commits; none touch `argmax`, `reasoning-budget`, `gated_delta_net`, `nemochonk`, `lightning_indexer`, or `hc_*`).
- **Branch audited:** `mistral5-nano-opt2` @ `510856e28` (24 patches, tree `8ea67d90ecef2e60658c70b2532e35802d8a89e3`).
- **Cross-reference (read-only):** `/home/<user>/Projects/Qwen4_35B_A3B Optimization/patches/upstream_candidates/` (`01..09`).
- **Hard policy:** **NO GitHub PRs and NO GitHub Draft PRs** opened by automation. `ggml-org/llama.cpp` enforces a **1-open-PR-at-a-time limit that counts drafts**. Submit strictly sequentially from this queue after operator review.

---

## Complete Patch Inventory (`0001..0024` + Track 4A Finding)

| Patch | Commit | Title | Diff Size | Upstream `master` (`18e1bd7e51`) | Qwen4 Pack Overlap | Generality | Risk | PR Queue |
|---|---|---|---|---|---|---|---|---|
| `0001` | `b52f967b5` | `vulkan: add a mul_mat path for very small K` | 7 files, +179 | **Already upstream** (`PR #35102 @ 254503ec4d`) | — | High | — | Done |
| `0002` | `7c25efc38` | `model: pass indexer_top_k as n_kv_max for NemoChonk` | 3 files, +7/-5 | **Already upstream** (`PR #35176 @ 8874766a40`) | — | Medium | — | Done |
| `0003` | `c57921f39` | `loader: evict Linux page cache with POSIX_FADV_DONTNEED under --load-mode none` | 1 file, +57 | Missing | **Covered by Qwen4 `01`** | High (all Linux large GGUFs) | Low | Do not duplicate (use Qwen4 `01`) |
| `0004` | `f90604b5a` | `vulkan: add RDNA4 zero-spill midbatch q8_1 matvec path` | 6 files, +345 | Missing | **Covered by Qwen4 `05`** | High (all Vulkan Wave32 models) | Medium | Do not duplicate (use Qwen4 `05`) |
| `0005` | `eda90109a` | `server: add busy-aware prefill ITL cap for concurrent slots` | 3 files, +94/-5 | Missing | **Covered by Qwen4 `07`** | High (all concurrent servers) | Low | Do not duplicate (use Qwen4 `07`) |
| `0006` | `2fbfc3369` | `spec-mtp: add batch-aware auto-backoff flags` | 3 files, +35/-1 | Missing | **Covered by Qwen4 `08`** | High (all MTP servers) | Low | Do not duplicate (use Qwen4 `08`) |
| `0007` | `4719bded7` | `nemochonk: borrow target token_embd and output for external MTP` | 6 files, +24/-3 | Missing | Related pattern (distinct arch) | Low (NemoChonk MTP) | Low | Queue #8 (model-specific) |
| `0008` | `b58d71a58` | `nemochonk: KV-only MTP catch-up and host-bubble trims` | 6 files, +124/-18 | Missing | Adapted from **Qwen4 `09`** | Low–Med (host trims general) | Medium | Queue #9 (split host trims if upstreamed) |
| `0009` | `6250159e1` | `mtp: port 3-tier nested DVM3 (32K/64K/128K) draft LM-head for NemoChonk` | 10 files, +354/-12 | Missing | NemoChonk port of Qwen4 DVM3 | Medium (large-vocab MTP) | Medium | Queue #7 |
| `0010` | `b7dcbd7ac` | `vulkan: fuse 3-stream hyper-connection read+RMSNorm and write+mix` | 7 files, +380/-3 | Missing | None | Low–Med (HC archs) | Medium | Queue #10 (combine with `0024`) |
| `0011` | `27b8b087c` | `vulkan: support rectangular 128x64 gated delta net state for NemoChonk` | 13 files, +129/-96 | Missing | None | **High (op correctness)** | Medium | **Queue #3** |
| `0012` | `3fc8a1390` | `vulkan: Wave32 IQ1_S/IQ2_* MoE down-sum and fused clamped ReLU-sqr up kernels` | 6 files, +536/-2 | Missing | None | Medium (IQ MoE Wave32) | Medium | Queue #5 (must include `0018` guard!) |
| `0013` | `8622441cc` | `vulkan: Wave32 decode LIGHTNING_INDEXER for F16/F32 keys` | 5 files, +155/-1 | Missing | None | Medium (sparse-attn archs) | Low–Med | Queue #4 |
| `0014` | `1f651ac95` | `vulkan: fused single-WG probabilistic sampler` | 5 files, +582/-17 | Missing | None | High (all Vulkan `--backend-sampling`) | High (diff size) | Queue #6 |
| `0015` | `e768057fc` | `speculative: port strict prompt-lookup fast-path and adaptive longctx cap for draft-mtp` | 3 files, +221/-3 | Missing | **Covered by Qwen4 `06`** | High (all code-edit MTP) | Low | Do not duplicate (use Qwen4 `06`) |
| `0016` | `31728b5ce` | `sampling: port GPU-assisted lossless grammar sampling with lazy single-row D2H` | 5 files, +251/-18 | Missing | None (Mistral-campaign) | High (all structured JSON) | Medium | Queue #2b (prerequisite for `0021`) |
| `0017` | `86eda0cdb` | `server: port Hermes >=4K static system-prefix anchor and short-turn checkpoint gate` | 1 file, +93/-17 | Missing | None | Medium (agentic caching) | Medium | Queue #11 (needs upstream design discussion) |
| `0018` | `90c8609f0` | `vulkan: guard mmid_iq_w32 fast-path against active multi-op fusions` | 1 file, +1/-1 | Missing | None | Fold into `0012` | Low | Fold into Queue #5 |
| `0019` | `10a402f96` | `vulkan: fuse NemoChonk GDP QKV concat + conv state + SSM_CONV + SiLU + v_in` | 5 files, +631 | Missing | None | Low (NemoChonk GDP) | High | Queue #12 (combine with `0023`) |
| `0020` | `f994fd6a2` | `vulkan: add Wave32 fused Householder r=3 GDP_GDN_R3 kernel` | 5 files, +596 | Missing | None | Low (NemoChonk GDP) | High | **Hold** (did not fire in `opt2-rc1`; Track 4A unlock was net negative) |
| `0021` | `66aa6c52b` | `sampling: keep --backend-sampling active with --reasoning-budget until FORCING` | 1 file, +8/-8 | Missing | None | **High (all reasoning models)** | Low (tiny) | **Queue #2** (rebase clean without `0016` dependency, or submit right after `0016`) |
| **`0022`** | **`bdd318305`** | **`vulkan: 2-pass parallel argmax_f32 for large vocab rows`** | **6 files, +196** | **Missing** | **None** | **Very High (every large-vocab Vulkan model)** | **Very Low** | **Queue #1 (READY LOCAL DRAFT)** |
| `0023` | `40a7243ce` | `vulkan: unlock 32/32 GDP_QKV_CONV_SILU on live MTP replay p=3/p=4` | 1 file, +31/-24 | Missing | None | Fold into `0019` | Medium | Fold into Queue #12 |
| `0024` | `510856e28` | `vulkan: unroll HC_READ_RMS_NORM for n_embd=3072` | 4 files, +98/-1 | Missing | None | Fold into `0010` | Low | Fold into Queue #10 |
| *(4A exp)* | *(reverted)* | `vulkan: unlock 32/32 GDP_GDN_R3 on live MTP replay p=3/p=4` | — | — | — | — | — | **Reverted** (32/32 fired & 105/105 ops passed, but warm ABBA `dmax=2`: `-0.25%`, `dmax=3`: `-0.76%`, `0/5` greedy parity) |

---

## Why `0022` (`01-vulkan-parallel-argmax-f32.patch`) Is Ranked PR #1

1. **Zero upstream overlap:** `origin/master` (`18e1bd7e51`) still runs single-workgroup `argmax.comp` (`BLOCK_SIZE = 32` threads looping sequentially `K / 32` times — `8,192` sequential iterations per row on a `262K` vocab!).
2. **Zero Qwen4 pack overlap:** Not in Qwen4 `01..09`.
3. **100% general-purpose:** Zero model-specific constants, zero NemoChonk coupling. Accelerates greedy decode / `--backend-sampling` on *every* large-vocab model on Vulkan (Gemma, Qwen, Mistral, NemoChonk, Llama 3+).
4. **Tiny, self-contained, reviewable diff:** ~196 insertions across 6 Vulkan-only files (`ggml-vulkan-push-constants.h`, `ggml-vulkan-types.h`, `ggml-vulkan.cpp`, `argmax_p1.comp`, `argmax_p2.comp`, `vulkan-shaders-gen.cpp`).
5. **Massive measured win & bug fix:** ~105× kernel speedup on `262K` vocab rows (and Track 4C includes an `-inf`-row initialization fix: `acol == 0xFFFFFFFFu || v > amax` matching upstream `argmax.comp`).

## Why `0021` Is Ranked PR #2 (Not PR #1)

In our branch, `0021` sits directly on top of `0016` (GPU-assisted lossless grammar sampling with `sample_greedy_grammar_topk` lazy D2H fallback in `common/sampling.cpp`). It is an awesome universal PR (+tiny 16-line diff!), but upstreaming it cleanly either requires (a) dropping the `0016` dependency and adding a simple fallback when `rbudget_forcing` triggers, or (b) landing `0016` first. `0022` has zero dependencies and stands completely on its own today.
