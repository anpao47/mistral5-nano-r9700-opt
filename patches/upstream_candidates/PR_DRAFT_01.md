# Local Upstream PR Draft #1 — DO NOT OPEN AUTOMATICALLY

> **Policy Reminder:** `ggml-org/llama.cpp` enforces a **1-open-PR-at-a-time limit (including drafts)**.
> This file is a **local review draft only**. Operator should paste/submit manually only when no other PR or draft PR is open against `ggml-org/llama.cpp`.

- **Base commit (`origin/master`):** `18e1bd7e513971330432b4d0f5b217cf5237dbc1`
- **Verified patch file:** `patches/upstream_candidates/01-vulkan-parallel-argmax-f32.patch` (`git apply --check` clean, 6 files, +194 lines)
- **Tested commit:** `0324c59a2` (verified in isolated detached worktree `/tmp/upstream_pr_verify`, since removed)

---

## Suggested GitHub PR Title

```
vulkan: add 2-pass parallel argmax_f32 for large rows
```

## Summary

Upstream `ggml-vulkan` currently implements `GGML_OP_ARGMAX` (`argmax.comp`) using a single workgroup of `subgroup_size` threads (32 threads on RDNA4 / Wave32 GPUs) per output row. When decoding large-vocabulary models (`K >= 128K..262K`) with small batch sizes (`nr = 1..4`) and `--backend-sampling`, a single workgroup loops sequentially `K / 32` times (8,192 iterations/row for `K = 262,144`), leaving >98% of the GPU idle.

This patch adds a 2-pass parallel `F32 -> I32` `ARGMAX` fast path (`argmax_p1.comp` + `argmax_p2.comp`) for contiguous large rows (`K > 4096`, `1 <= nr <= 512`), cutting `K = 262,144` decode-row `ARGMAX` latency by **~97×** (`711.84 us → 7.34 us` per row on AMD Radeon AI PRO R9700 / `gfx1201`) with **100% `test-backend-ops` parity** and **exact greedy token parity**.

## Motivation

On large-vocab models (e.g., `262,144` vocab), `argmax_f32` under `--backend-sampling` with greedy decoding (`top_k=0`) runs one Wave32 workgroup per row:

- `K = 262,144`, `nr = 2` (2 rows): **`2 × 711.84 us = 1,423.68 us`** (only 2 workgroups launched across 64 CUs!)
- With 2-pass parallel reduction (`min(256, ceil_div(K, 1024))` = 256 workgroups × 256 threads in pass 1, 1 workgroup × 256 threads in pass 2): **`2 × 7.34 us = 14.68 us`** (**96.98× faster**).

All large-vocab models using Vulkan `--backend-sampling` benefit (Mistral/NemoChonk, Gemma, Qwen, Llama 3+). No model-specific logic is introduced.

## Design

- **Dispatch guard (`ggml_vk_argmax` in `ggml-vulkan.cpp`):**
  - Activates only when `src0->type == GGML_TYPE_F32`, `dst->type == GGML_TYPE_I32`, `ne[2] == ne[3] == 1`, `nb[0] == sizeof(float)`, `dst->nb[0] == dst->nb[1] == sizeof(int32_t)`, `K > 4096`, `1 <= nr <= 512`, aligned offsets/row stride.
  - Falls back to the existing `argmax_f32` pipeline for small rows, non-contiguous cases, or when `GGML_VK_DISABLE_ARGMAX_MP` is set.
- **Pass 1 (`argmax_p1.comp`):**
  - `local_size_x = 256`, `grid = (n_chunks, nr, 1)` where `n_chunks = min(256, ceil_div(K, 1024))`.
  - Each workgroup reduces its contiguous chunk into a `(max_val, uintBitsToFloat(min_idx))` pair written to `ctx->prealloc_x` (`nr * n_chunks * 8` bytes, reused and synced via `prealloc_x_need_sync`).
- **Pass 2 (`argmax_p2.comp`):**
  - `local_size_x = 256`, `grid = (nr, 1, 1)`.
  - Reduces `n_chunks` partial pairs per row into `dst[row]`.
- **`-inf` & tie-breaking correctness:**
  - Initializes with `-inf` (`-uintBitsToFloat(0x7F800000u)`) and tracks sentinel `0xFFFFFFFFu`, selecting valid values even when an entire row is `-inf` and deterministically breaking ties toward the lowest column index (matching CPU reference & upstream `test_argmax(..., neg_inf=true)`).

## Files Changed (`6 files, +194 insertions`)

- `ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h` (+10)
- `ggml/src/ggml-vulkan/ggml-vulkan-types.h` (+2)
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (+46)
- `ggml/src/ggml-vulkan/vulkan-shaders/argmax_p1.comp` (+70, new)
- `ggml/src/ggml-vulkan/vulkan-shaders/argmax_p2.comp` (+64, new)
- `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp` (+2)

## Verification (Strictly on Upstream `master` `18e1bd7e51`)

Hardware: AMD Radeon AI PRO R9700 (`gfx1201`, RADV, Vulkan SDK `1.4.363.0`, Linux, `CMAKE_BUILD_TYPE=Release`, `-DGGML_VULKAN=ON`).

### 1. Correctness (`test-backend-ops -b Vulkan1 -o ARGMAX`)

Both ON (default) and OFF (`GGML_VK_DISABLE_ARGMAX_MP=1`) pass **`10/10`** (including `ne=[5438,3,1,1], neg_inf=1`, exercising the 2-pass parallel shader; the 2 `non_cont=1` cases are `not supported [Vulkan1]` in upstream baseline as well):

```
ARGMAX(type=f32,ne=[5438,3,1,1],neg_inf=0,non_cont=0): OK
ARGMAX(type=f32,ne=[5438,3,1,1],neg_inf=1,non_cont=0): OK
10/10 tests passed
Backend Vulkan1: OK
```

### 2. `test-backend-ops perf -b Vulkan1 -o ARGMAX` (ABBA)

| Shape | `A1_OFF` | `B1_ON` | `B2_ON` | `A2_OFF` | Note |
|---|---:|---:|---:|---:|---|
| `[32, 10, 1, 1]` | `1.31 us` | `1.03 us` | `1.02 us` | `1.04 us` | Fallback (`K <= 4096`) |
| `[1024, 10, 1, 1]` | `3.52 us` | `3.43 us` | `3.42 us` | `3.43 us` | Fallback (`K <= 4096`) |
| `[32000, 512, 1, 1]` | `89.09 us` (`685.15 GB/s`) | `88.66 us` (`688.46 GB/s`) | `88.63 us` (`688.68 GB/s`) | `88.73 us` (`687.90 GB/s`) | Already bandwidth-saturated at `nr=512` |

### 3. Real Large-Vocab Decode-Row Benchmark (`K = 262,144`, `llama-server --backend-sampling --top-k 0 --temp 0.0`, `GGML_VK_PERF_LOGGER=1`)

Model: `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`n_vocab = 262,144`), upstream `master` (`18e1bd7e51`) binary:

| Metric | Upstream Single-WG (`GGML_VK_DISABLE_ARGMAX_MP=1`) | 2-Pass Parallel (`ON`) | Speedup / Δ |
|---|---:|---:|---:|
| `ARGMAX` kernel (`2 rows × 262,144`, steady-state) | `2 × 711.84 us = 1,423.68 us` (`690.1–711.84 us/row`) | **`2 × 7.34 us = 14.68 us`** | **`96.98×` faster (`-98.97%`)** |
| First-dispatch note | — | `2 × 22,676.2 us` (one-time shader/driver warmup) | — |
| Greedy parity (`A1_OFF / B1_ON / B2_ON / A2_OFF`, 256 tok) | 1,104 chars | 1,104 chars | **Bit-for-bit identical** |
| Upstream non-MTP `llama-server` ABBA `tg` | `83.45 t/s` (`83.35 / 83.55`) | `83.50 t/s` (`83.33 / 83.66`) | `+0.06%` (non-MTP bottlenecked elsewhere; on our full GPU MTP `dmax=2` stack, cutting `3 × 818 → 3 × 7.76 us` yielded **`+3.74%` live MTP**) |

*(Note: When `top_k=40` is active by default, `ARGMAX` runs on `K=40 <= 4096` and correctly falls back to the single-WG kernel with zero overhead.)*

## Testing & Disclosure Checklist (`llama.cpp` Guidelines)

- [x] Verified clean `git apply --check` against latest `origin/master` (`18e1bd7e513971330432b4d0f5b217cf5237dbc1`).
- [x] Built cleanly in Release mode with `-DGGML_VULKAN=ON` and zero compiler warnings.
- [x] Passed `test-backend-ops -b Vulkan1 -o ARGMAX` (`10/10`) both ON and OFF, including `neg_inf=1` at `K=5438`.
- [x] Verified exact greedy token parity across `A1_OFF / B1_ON / B2_ON / A2_OFF`.
- [x] AI assistance disclosure: developed and verified with AI coding-assistant support; all code reviewed, compiled, and benchmarked on real hardware (`AMD Radeon AI PRO R9700`, `gfx1201`).
- [ ] Optional reviewer preference: confirm whether to keep the `GGML_VK_DISABLE_ARGMAX_MP` env toggle or remove it before merge.
