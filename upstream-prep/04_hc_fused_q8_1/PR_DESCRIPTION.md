# ggml-vulkan: fuse 3-stream hyper-connection read+RMSNorm, write+mix, and decode Q8_1_x4 quantization

## Summary
- Consolidates the 3-stream hyper-connection (HC) fusion shaders and host wiring from campaign commits `b7dcbd7ac` (`2C-1`), `510856e28` (`3C-1`), `8e3fa5737` (`5C-1`), `8b811aa5f` (`7B-1`), and `18c2bdfe9` (`7B-1b`) into a standalone unified patch against `a5377922`.
- Adds 4 GLSL compute shaders: `hc_write_mix.comp`, `hc_read_rms_norm.comp`, `hc_read_rms_norm_1024.comp` (unrolled `n_embd=3072`), and `hc_write_mix_read_rms_norm.comp`.
- For decode (`n_tokens in [1, 4]`) when the downstream consumer uses `Q8_1_x4` matvec, fuses bit-exact `subgroupClustered` `Q8_1_x4` quantization into the dead shared-memory region of `hc_write_mix_read_rms_norm.comp` and `hc_read_rms_norm_1024.comp`, populating `ctx->prealloc_y` and skipping `quantize_q8_1_x4` plus its barrier.
- Extends HC consumer lookahead and guards `prealloc_y` eviction (`7B-1b`).
- Runtime kill switch: `GGML_VK_DISABLE_FUSED_Q8_1=1` (disables fused `Q8_1_x4` quant while keeping HC fusions active).

## Testing (AMD Radeon AI PRO R9700, `gfx1201`, Vulkan1)
- Base commit: `a5377922fc65d365f423e58a6999dbbfddbda2bd`.
- Patch: `0001-ggml-vulkan-hc-fused-q8-1.patch` (`56,858` bytes, SHA-256 `02c362a3cdacd4659cbb6c32403408e28dd87af1c7016d9e5fead0c916156ae2`).
- `git apply --check`: **PASS** (`rc=0`) standalone on `a5377922`, combined with `01+02`, and standalone on latest fetched `origin/master` (`6a72ead8115d17ffe8d37bd32d49cd1135548f96`).
- `test-backend-ops -b Vulkan1 -o RMS_NORM,MUL_MAT`: **PASS** (from campaign Track `7B-1`).
- Bit-exact greedy parity: `5/5` at `dmax=0` and `5/5` at `dmax=2` (stock and `BF16NoIQ1S`).
- Warm ABBA (`-r 5`, stock, `7B-1` delta): `tg128 +0.88% (116.94->117.97)`, `pp1 +2.86% (87.53->90.03)`, `pp2 +1.34% (159.26->161.40)`, `pp3 +1.28% (210.00->212.69)`, `pp1024 +0.55% (2934.5->2950.7)`.
- Warm `canon5` ABBA (`7B-1` delta): `dmax=0` `116.83->118.02 (+1.02%)`, stock `dmax=2` `155.90->157.04 (+0.73%)`, `BF16NoIQ1S dmax=2` `158.31->159.19 (+0.56%)`.
- Perf-logger (`7B-1`): `tg16 10,715.4 -> 10,520.4 us (-195 us/tok, -1.82%)`, `pp1 16,574.4 -> 15,371.3 us (-1.20 ms)`.

## Files Changed
- `ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h` (`+40`)
- `ggml/src/ggml-vulkan/ggml-vulkan-types.h` (`+9`)
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`+521`)
- `ggml/src/ggml-vulkan/vulkan-shaders/hc_read_rms_norm.comp` (`+71`)
- `ggml/src/ggml-vulkan/vulkan-shaders/hc_read_rms_norm_1024.comp` (`+152`)
- `ggml/src/ggml-vulkan/vulkan-shaders/hc_write_mix.comp` (`+38`)
- `ggml/src/ggml-vulkan/vulkan-shaders/hc_write_mix_read_rms_norm.comp` (`+298`)
- `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp` (`+4`)
- `src/models/nemochonk.cpp` (`+10`)
Total: `9 files changed, 1140 insertions(+), 3 deletions(-)`.

> **Note:** Prepared strictly locally in `upstream-prep/`. Not pushed upstream; no PR or Draft PR opened. If submitting separately from `03_mmid_act_epilogue`, both apply cleanly onto `a5377922` with `01+02`; combining `03` and `04` requires resolving a trivial 2-line adjacent context overlap in `ggml-vulkan-types.h` and `ggml_backend_vk_graph_compute`.
