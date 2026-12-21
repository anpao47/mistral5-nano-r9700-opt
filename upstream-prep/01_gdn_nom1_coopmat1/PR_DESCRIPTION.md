# ggml-vulkan: add chunked BF16 coopmat1 GDN prefill path without maintenance1

## Summary
- Enables the chunked BF16-accumulate `coopmat1` `gated_delta_net` prefill kernel (`V=32`) on Vulkan devices that support `VK_KHR_cooperative_matrix` with BF16 accumulation (`coopmat_bf16_acc_support`) but do **not** expose `VK_EXT_cooperative_matrix_maintenance1` per-element operations (`coopmat_m1_per_element_ops == false`).
- Adds a `NO_M1` shader compile-time variant (`gated_delta_net_f32_cm1_bf16acc_nom1_v32`) that stages `coopmat` tiles through subgroup-private shared memory (`sh_pe[NSUB * 256]`) synchronized with `controlBarrier(gl_ScopeSubgroup, ...)` instead of `coopMatPerElementEXT`.
- Updates `ggml_vk_gated_delta_net_shmem_size` with an optional `extra_pe_bytes` parameter (`16 * 256 * sizeof(float)` = 16 KiB) to verify shared-memory capacity before pipeline creation.
- Provides a runtime kill switch `GGML_VK_DISABLE_GDN_PREFILL_OPT=1` for A/B verification.

## Motivation
On AMD RDNA4 (`gfx1201`) and other Vulkan drivers without `VK_EXT_cooperative_matrix_maintenance1`, chunked `gated_delta_net` prefill was completely disabled, forcing a much slower scalar fallback during prompt processing for hybrid linear-attention models.

## Testing (AMD Radeon AI PRO R9700, `gfx1201`, Vulkan1)
- Base commit: `a5377922fc65d365f423e58a6999dbbfddbda2bd`
- Patch verification: `git apply --check` passes cleanly on detached base commit (individually and combined with `02_mmid_small_n_selector`).
- `test-backend-ops -b Vulkan1 -o GATED_DELTA_NET`: PASS (from campaign Track 6B-3).
- Kernel timing (`pp1024`): `51.0 ms -> 28.7 ms` (`-43.7%`).
- End-to-end `llama-bench pp1024`: `+4.98%`.
- Numerical parity: verified unchanged vs baseline across downstream campaign quality/KLD gates.

## Files Changed
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
- `ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net_cm.comp`
- `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp`

> **Note:** Prepared strictly locally in `upstream-prep/`. Not pushed upstream; no PR or Draft PR opened.
