# ggml-vulkan: fuse SCALE+TANH+SCALE+RELU+SQR epilogue into MUL_MAT_ID coopmat1 prefill

## Summary
- Fuses the 5-op MoE up-projection activation chain (`SCALE + TANH + SCALE + RELU + SQR`) directly into the `mul_mm.comp` `MUL_MAT_ID` `coopmat1` store epilogue (`act_mode == 1u`).
- Reuses three unused trailing FP8 push-constant slots when `fp8.a_index_size == 0u`, keeping `vk_mat_mat_id_push_constants` size unchanged (zero ABI/struct bloat).
- Uses the exact `unary_ops.glsl` `op_tanh` formula clamped to `[-40, 40]` for bit-exact parity.
- Adds `ggml_vk_can_fuse_mmid_prefill_relu_sqr` plus `moe_chain` graph-optimize preservation and a runtime kill switch `GGML_VK_DISABLE_MMID_ACT_FUSE=1`.

## Motivation
On hybrid MoE models such as NemoChonk-Nano-95B-A7B, standalone `SCALE+TANH+SCALE+RELU+SQR` launches after MoE up-projections consumed `16.36 ms` at `pp1024` on RDNA4 (`gfx1201`). Fusing the activation into the `MUL_MAT_ID` store epilogue eliminates the intermediate global-memory write/read round-trip and 4 kernel launches per layer.

## Testing (AMD Radeon AI PRO R9700, `gfx1201`, Vulkan1)
- Base commit: `a5377922fc65d365f423e58a6999dbbfddbda2bd` (cleanly extracted from Phase 7 `7C-2b`, commit `1265cdce0`).
- Patch: `0001-ggml-vulkan-mmid-act-epilogue.patch` (`16,733` bytes, SHA-256 `19e541a5441f356c57b9244626f706c049066702cc9f1d29c61b5dd80298c068`).
- `git apply --check`: **PASS** (`rc=0`) standalone on `a5377922`, combined with `01+02`, and standalone on latest fetched `origin/master` (`6a72ead8115d17ffe8d37bd32d49cd1135548f96`).
- `test-backend-ops -b Vulkan1 -o MUL_MAT_ID`: **PASS** (from campaign Track `7C-2b`).
- Perf-logger (`-p 1024`, warm): `SCALE+TANH+SCALE+RELU+SQR` `60x (16.36 ms) -> 32x (1.49 ms, -14.88 ms / -90.9%)`.
- Warm ABBA (`-r 5`): stock `pp512 +2.45% (2433->2492)`, `pp1024 +3.62% (2932->3039)`, `pp2048 +3.53% (2912->3015)`, `tg128 -0.08%`; `BF16NoIQ1S` `pp512 +4.50% (2318->2422)`, `pp1024 +3.85% (2850->2960)`, `pp2048 +3.63% (2833->2936)`, `tg128 +0.06%`.
- Numerical parity: KLD 99.9% = `0.000000`, RMS dp = `0.000%`, same top-p = `100.000%`, `6/6` exact greedy parity.

## Files Changed
- `ggml/src/ggml-vulkan/ggml-vulkan-types.h` (`+1`)
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`+91/-10` est.)
- `ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp` (`+22/-3` est.)
Total: `3 files changed, 116 insertions(+), 11 deletions(-)`.

> **Note:** Prepared strictly locally in `upstream-prep/`. Not pushed upstream; no PR or Draft PR opened. When combining `03` and `04` on `a5377922`, both add adjacent bool fields to `ggml_backend_vk_context` right after `fused_hc_post_gate` and adjacent checks inside `ggml_backend_vk_graph_compute` — trivial 2-line context merge.
