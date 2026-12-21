# ggml-vulkan: add Wave32 128x32x32 narrow-N MUL_MAT_ID tile and avg token selector

## Summary
- Enables narrow-N `coopmat1` tile generation for `MUL_MAT_ID` (`is_id == true`) on RDNA3/4 Wave32 Vulkan devices for IQ/MXFP4/Q2_K quantized weights (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `Q2_K`), adding a `128x32x32` tile (`wm=32, wn=32, narrow_n_max=64, tk=16`).
- Updates `ggml_vk_mul_mat_id_q_f16` pipeline alignment and tile selection to use average tokens per expert `ceil(nei0 * nei1 / n_as)` instead of raw `nei1`.
- Preserves existing non-ID narrow-N configs (`32x16` and `32x32`) and adds optional `force_wm`, `force_wn`, `narrow_n_max`, and `tk_override` parameters to `add_narrow_n_cm1_tile`.
- Provides a runtime kill switch `GGML_VK_DISABLE_MMID_SMALL_N=1` for A/B verification.

## Motivation
During prefill of high-expert-count sparse MoE models (e.g., 128+ experts with small top-k), `nei1` (batch tokens) can be 512–1024 while each active expert only processes ~16–32 tokens on average. Selecting wide `N` tiles wastes significant compute and memory traffic on padded columns.

## Testing (AMD Radeon AI PRO R9700, `gfx1201`, Vulkan1)
- Base commit: `a5377922fc65d365f423e58a6999dbbfddbda2bd`
- Patch verification: `git apply --check` passes cleanly on detached base commit (individually and combined with `01_gdn_nom1_coopmat1`).
- `test-backend-ops -b Vulkan1 -o MUL_MAT_ID`: PASS (from campaign Track 6B-1).
- End-to-end `llama-bench`: `pp512 +14.0%`, `pp1024 +7.05%`.

## Files Changed
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp`

> **Note:** Prepared strictly locally in `upstream-prep/`. Not pushed upstream; no PR or Draft PR opened.
