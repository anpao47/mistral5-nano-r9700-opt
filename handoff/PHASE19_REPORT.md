# Phase 19 Report — Concurrent & Long-Context Optimization (`mistral5-nano-opt17-rc1`)

**Date:** 2026-12-26  
**Host:** DISIRI (`AMD Radeon AI PRO R9700`, `Vulkan1` / `RADV GFX1201`, `32,624 MiB` VRAM)  
**Model:** `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf` (`31.38 GiB`, `95.19 B`)  
**Status:** **CERTIFIED — `mistral5-nano-opt17-rc1`** (live `:8000` `fleet-inference.service` and `/home/<user>/.config/llama-swap/config.yaml` left **UNMODIFIED**; proposed config diff below is **UNAPPLIED**).

---

## 1. Executive Summary

Phase 19 started from frozen `builds/mistral5-nano-opt16-rc1/bin/` (`a08983334`, build `13706`) with zero-build diagnostics and executed Tracks 19A, 19B, 19C, and 19D end-to-end:

- **Track 19A (Concurrent `c=2` / `n=2` Decode) — Closed, no patches kept:**
  - `19A-1` (`IQ3_S TPB=16 ROWS=2` + `Q8_0 ROWS=2` + `F32 ROWS=2` at `i==1`) passed TBO but regressed greedy warm ABBA (`-0.72%`, `IQ3_S` `+67.9 us` slower in `PERF_LOGGER_CONCURRENT=1`); reverted.
  - `19A-2a` (`s=1..8` `GDP_QKV_CONV_SILU` + non-replay `GDP_GDN_R3`) passed `180/180` TBO and sanity math checks, but showed `c2_sampled_agg -0.14%`, `c1_greedy -0.16%`, and premature EOS `s0_n=48` on `B1 p1_math_eq`; reverted.
  - `19A-2b` confirmed `LMHEAD_SCREEN` already supports `t = 1..8` (`pipeline_lmhead_screen_coarse[t - 1]`).
- **Track 19B-1 (Small-Chunk `n=32..256` Prefill Kernels) — Closed, roofline proven:**
  - Tested `BN=16` Wave32 narrow-N `MUL_MAT_ID` tile (`128x16x32`, `narrow_max=8`) + `max_tokens=16`: `1,780/1,780` TBO passed, but `BN=16` regressed `d=0` `pp32..pp256` by `-4.2%` to `-11.1%` (`pp512/1024` flat). Isolated `max_tokens=16` with `BN=32` was `0.0%` delta. Root cause: `ctx->fused_mmid_prefill_act` / `ctx->fused_mmid_prefill_mul` already dispatch expert-grouped tiled `ggml_vk_mul_mat_id_q_f16` (`128x32x32`), hitting ~`87%` HBM bandwidth at `b=64` (`41.5 ms` vs `36.1 ms` floor). Reverted.
- **Track 19B-2 (Busy-Aware Prefill ITL Scheduler) — KEPT (Patch `0069`):**
  - Added busy-only `ewma_busy_prefill_tok_s`, `16`-token alignment, `target_eff_ms = target - 6.0`, cold-start cap `80`, and faster downward `alpha = 0.5` behind `LLAMA_SERVER_DISABLE_ITL_OPT=1`.
  - In Gate 3 `itl.json` vs `opt16-rc1`, `concurrent_16k` max ITL dropped **`147.1 → 84.87 ms`** (`-62.2 ms`), p99 dropped **`78.73 → 65.74 ms`**, `slot0_tg` rose **`92.23 → 97.03 t/s`**, and `slot1_pp` rose **`886.78 → 903.88 t/s`** (`+1.9%`). `concurrent_32k` max ITL dropped **`93.83 → 68.47 ms`** (`-25.3 ms`), p99 **`78.27 → 65.53 ms`**, `slot0_tg` **`93.52 → 97.76 t/s`**, `slot1_pp` **`1302.62 → 1317.91 t/s`** (`+1.2%`).
- **Track 19C (Long-Context 16K–64K Sparse Attention & Indexer) — KEPT (Patches `0070`–`0072`):**
  - Replaced single-WG `TOP_K` / `TOP_K_MASK` / `fa_sparse_compact` (leaving 63/64 CUs idle) with multi-WG kernels, added 4-key tiled decode `LIGHTNING_INDEXER`, merged `topk_multiwg.comp` to 4 stages, bypassed `TOP_K_MASK` + `fa_sparse_compact` via a 3-barrier `8 KiB` LDS bitset (`KV <= 65536`, `q->ne[1] <= 8`), and set `min_ratio = 8` for quantized KV when bypassing `TOP_K`.
  - In `PERF_LOGGER_CONCURRENT=1`, combined `TOP_K + TOP_K_MASK + FLASH_ATTN_EXT` fell **`573.60 → 384.56 us/step` (`-33.0%`)** at `d=32768` and **`708.48 → 406.40 us/step` (`-42.6%`)** at `d=49152`.
  - In uninstrumented warm ABBA (`-n 128 -r 5`), decode improved **`+0.86%`** at `d=16384`, **`+1.55%`** at `d=32768`, **`+2.78%`** at `d=49152`, and **`+3.71%`** at `d=61440` (beating the **`>= +3.0%` Track 19C certification bar**), with `d=0` (`-0.14%`) and `d=8192` (`-0.10%`) flat.
- **Track 19D Certification (`mistral5-nano-opt17-rc1`) — ALL GATES PASSED:**
  - Gate 1 VRAM (`2x64K` `32,031.0 MiB`, vision `1x64K` `30,136.4 MiB`, `VmSwap = 0.0 MiB`).
  - Gate 2 Full TBO (`28,574/28,574 PASS`, `3/3 backends passed`), all 3 new + 13 inherited `opt16` kill switches **100% PASS**.
  - Gate 3 `ΔPPL = 0.0000` (`6.5940 ± 0.2081`), `canon5_d0` greedy `148.36` (vs `148.34`), `step1b_16k` `18/20`, `spb40` `39/40`, `qwen4_q10` `10/10`, `hermes` `aux_retained=True`, `qualify10` `8/10 @ 1024` + `2/2 @ 4096`, `c=2` warm ABBA greedy agg `+1.74%` / sampled agg `+0.19%`, prefill sweep `b=64..1024` flat within `±0.4%`.
  - Gate 4 60-min mixed `c=1 + c=2` soak: `3,604.3 s`, `2,426` requests, `485` `c=2` waves, `0` errors, `drift = +0.047%`, `peak_vram = 32,233.8 MiB`, `max_proc_vmswap = 0.0 MiB`.

---

## 2. Build Identity & Freeze Manifest

Source: [opt17_freeze_manifest.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/opt17_freeze_manifest.json), [opt17_version.txt](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/opt17_version.txt).

| Field | Value |
| --- | --- |
| Tag | `mistral5-nano-opt17-rc1` |
| Version string | `version: 1.2.0-dev (build 13710, commit 9660514ea)` (GNU 15.2.0, Linux x86_64, clean) |
| `base_commit` | `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4` |
| `head_commit` | `9660514eac00c1d83c816c64133575ab7516089c` |
| `tree_sha` | `1ceb73efcbfc813c501e08d0f94a2d83f40a1928` |
| `replay_tree_sha` | `1ceb73efcbfc813c501e08d0f94a2d83f40a1928` (`replay_verified: true`) |
| Patch count | `72` (`0001`–`0068` from `opt16`, `0069`–`0072` new in `opt17`) |
| Freeze dir (DISIRI) | `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt17-rc1/bin` (`66M`) |

| Binary | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `llama-server` | `30,752` | `36d4791b922ca459f3bb81db3b26ff371e5482dd1f3915978b80c80d936ed00c` |
| `llama-bench` | `17,872` | `8bcf2e49385288555f1d00d49fdbb3c9b2119c8b672f20703e703fe17ac578b7` |
| `llama-perplexity` | `15,960` | `cb9c7bdb9191cdad44c2d30f6bec8762b0cac68ffbcfb8a85f140bd437fe4dcb` |
| `llama-cli` | `1,417,800` | `7d097c7080efd1b3b691a68555408ddd163080317c62f8a817903e5d8ae3ebfe` |
| `test-backend-ops` | `2,651,968` | `52019cd4acf03899886a3e0bed5858a758a4827e0b4720b03e67acf0752fb6c0` |
| `libggml-vulkan.so.1.3.0` | `15,908,464` | `3e50c9b0bf69062bd8f0787bfc303c6d09e69b98de87a63b3e3fe8f8d03eb9d5` |

---

## 3. Step 0 Zero-Build Diagnostics (`opt16-rc1`)

Sources: [bench_longctx_decode.txt](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/diag_opt16/bench_longctx_decode.txt), [bench_smallchunk_prefill.txt](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/diag_opt16/bench_smallchunk_prefill.txt).

**Decode sweep (`-ctk q8_0 -ctv q8_0 -fa 1 -p 0 -n 128 -r 3`):**

| Depth | `opt16-rc1` (t/s) |
| ---: | ---: |
| `d=0` | `135.18 ± 4.68` |
| `d=8192` | `127.75 ± 8.84` |
| `d=16384` | `124.75 ± 8.58` |
| `d=32768` | `121.14 ± 8.35` |
| `d=49152` | `117.43 ± 7.95` |

**Small-chunk prefill sweep (`-p 2048 -n 0 -r 3`):**

| `b/ub` | `d=0` (t/s) | `d=16384` (t/s) |
| ---: | ---: | ---: |
| `64` | `1009.75 ± 2.07` | `924.13 ± 1.97` |
| `128` | `1432.46 ± 3.09` | `1289.25 ± 2.82` |
| `256` | `1948.72 ± 5.53` | `1700.43 ± 1.05` |
| `512` | `2494.46 ± 10.92` | `2149.99 ± 5.18` |
| `1024` | `2953.87 ± 6.90` | `2496.45 ± 0.95` |

All three tracks cleared Step 0 gating thresholds and were evaluated.

---

## 4. Kept Patches & Kill Switches

| Patch | Commit | Track | Summary | Kill Switch |
| --- | --- | --- | --- | --- |
| [0069](file:///home/<user>/workspace/mistral5-nano-opt/patches/opt17/0069-server-track-busy-only-prefill-EWMA-with-cold-start-.patch) | `8b13a9b7d` | 19B-2 | `tools/server/server-context.cpp` (`+29/-6`): busy-only `ewma_busy_prefill_tok_s` (updated only on mixed busy steps, never idle `metrics_flush_prompt()`), `align_chunk=16`, `target_eff_ms = target - 6.0`, cold-start cap `80`, downward `alpha=0.5` when `dt_us > target`. | `LLAMA_SERVER_DISABLE_ITL_OPT=1` |
| [0070](file:///home/<user>/workspace/mistral5-nano-opt/patches/opt17/0070-vulkan-multi-WG-TOP_K-TOP_K_MASK-and-tiled-decode-LI.patch) | `c6ff096b1` | 19C-1 | `lightning_indexer_decode_tiled.comp` (4-key register tiling + 16-head LDS `q`/`w` tile), `top_k_mask_multiwg.comp` (2-pass fill+scatter), `topk_multiwg.comp` (multi-WG 12-bit histogram + deterministic invocation-order tie-breaking). | `GGML_VK_DISABLE_INDEXER_LONGCTX_OPT=1` |
| [0071](file:///home/<user>/workspace/mistral5-nano-opt/patches/opt17/0071-vulkan-multi-WG-sparse-flash-attention-mask-compacti.patch) | `2f44bb52b` | 19C-2 | `flash_attn_sparse_compact_multiwg.comp` (2-pass 32-WG/row subgroup ballot compaction). | `GGML_VK_DISABLE_FA_LONGCTX_OPT=1` |
| [0072](file:///home/<user>/workspace/mistral5-nano-opt/patches/opt17/0072-vulkan-4-stage-topk_multiwg-8-KiB-LDS-bitset-TOP_K-F.patch) | `9660514ea` | 19C polish | Merged `topk_multiwg.comp` Stages 2+3 into 4-stage kernel (`ncols >= 24576`); replaced 66-barrier bitonic sort in `flash_attn_sparse_from_topk.comp` with 3-barrier `8 KiB` LDS bitset (`KV <= 65536`, ascending + auto-dedup); `ggml_vk_build_tkm_fa_bypass_plan` (`q->ne[1] <= 8`) bypassing `TOP_K_MASK` + `fa_sparse_compact`; `min_ratio = 8` for quantized KV when bypassing `TOP_K`. | `GGML_VK_DISABLE_INDEXER_LONGCTX_OPT=1` / `GGML_VK_DISABLE_FA_LONGCTX_OPT=1` |

**Note on `GGML_VK_FA_SPARSE_MAX_SPLIT_K`:** Swept `{16, 24, 32, 64}`; `16`/`24` regressed to `123.2 t/s`, `32`/`64` tied at `124.9 t/s`, so uncapped `64` was kept.

---

## 5. Performance Results

### 5.1 Track 19C `GGML_VK_PERF_LOGGER_CONCURRENT=1` (`opt16` vs `opt17` final `0072`)

Sources: [conc_d32768_tg16.txt](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/diag_opt16/conc_d32768_tg16.txt), [19c4_conc_d32768_on.txt](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/track19c/19c4_conc_d32768_on.txt), [conc_d49152_tg16.txt](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/diag_opt16/conc_d49152_tg16.txt), [19c4_conc_d49152_on.txt](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/track19c/19c4_conc_d49152_on.txt).

| Metric | `d=32768` `opt16` | `d=32768` `opt17` | Delta | `d=49152` `opt16` | `d=49152` `opt17` | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LIGHTNING_INDEXER` (8x) | `345.72 us` | `344.04 us` | `-1.68 us` (`-0.5%`) | `465.80 us` | `466.84 us` | `+1.04 us` (`+0.2%`) |
| `TOP_K` (8x) | `201.72 us` | *(fused/bypass)* | — | `274.52 us` | *(fused/bypass)* | — |
| `TOP_K_MASK` (8x) | `80.64 us` | *(bypassed)* | — | `96.28 us` | *(bypassed)* | — |
| `FLASH_ATTN_EXT` (8x) | `291.24 us` | *(fused/bypass)* | — | `337.68 us` | *(fused/bypass)* | — |
| **Combined `TOP_K + TOP_K_MASK + FA`** | **`573.60 us`** | **`384.56 us`** | **`-189.04 us` (`-33.0%`)** | **`708.48 us`** | **`406.40 us`** | **`-302.08 us` (`-42.6%`)** |
| **Total step time** | **`7,853.96 us`** | **`7,624.64 us`** | **`-229.32 us` (`-2.92%`)** | **`8,123.88 us`** | **`7,821.12 us`** | **`-302.76 us` (`-3.73%`)** |

### 5.2 Uninstrumented Warm ABBA Long-Context Decode (`-n 128 -r 5`)

Source: [19c_final_abba_opt16_vs_opt17.txt](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/track19c/19c_final_abba_opt16_vs_opt17.txt).

| Depth | `A1 opt16` | `A2 opt16` | `opt16` Mean | `B1 opt17` | `B2 opt17` | `opt17` Mean | Delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d=0` | `135.71` | `135.40` | `135.56` | `135.32` | `135.41` | `135.37` | `-0.14%` |
| `d=8192` | `129.14` | `129.10` | `129.12` | `128.93` | `129.04` | `128.99` | `-0.10%` |
| `d=16384` | `128.35` | `128.54` | `128.45` | `129.46` | `129.63` | `129.55` | **`+0.86%`** |
| `d=32768` | `125.05` | `125.21` | `125.13` | `127.01` | `127.14` | `127.08` | **`+1.55%`** |
| `d=49152` | `121.40` | `121.50` | `121.45` | `124.84` | `124.81` | `124.83` | **`+2.78%`** |
| `d=61440` | `118.97` | `119.05` | `119.01` | `123.39` | `123.45` | `123.42` | **`+3.71%`** |

### 5.3 Track 19B-2 Isolated A/B (`LLAMA_SERVER_DISABLE_ITL_OPT`) & Gate 3 `itl.json`

Sources: [19b2_itl_off_run1.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/track19b/19b2_itl_off_run1.json), [19b2_itl_on_run1.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/track19b/19b2_itl_on_run1.json), [19b2_itl_on_run2.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/track19b/19b2_itl_on_run2.json), [itl.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate3/itl.json), Phase 18 [itl.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase18/gate3/itl.json).

**Isolated 19B-2 (`LLAMA_SERVER_DISABLE_ITL_OPT=1` vs enabled):**

| Case | OFF (`run1`) | ON (`run1`) | ON (`run2`) |
| --- | ---: | ---: | ---: |
| `idle_32k` `pp` (t/s) | `2399.3` | `2405.6` | `2397.8` |
| `concurrent_16k` `s1_pp` / `s0_tg` / `p99` / `max` | `854.9 / 88.0 / 83.75 / 184.24` | `869.6 / 91.6 / 72.10 / 147.99` | `867.9 / 91.5 / 72.09 / 148.47` |
| `concurrent_32k` `s1_pp` / `s0_tg` / `p99` / `max` | `1275.5 / 91.2 / 75.39 / 99.79` | `1285.4 / 92.9 / 71.84 / 74.95` | `1282.7 / 92.7 / 71.96 / 74.85` |

**Gate 3 `itl.json` (`opt16-rc1` Phase 18 vs `opt17-rc1` Phase 19):**

| Scenario | Metric | `opt16-rc1` | `opt17-rc1` | Delta |
| --- | --- | ---: | ---: | ---: |
| `idle_32k` | `pp` / `tg` (t/s) | `2466.54 / 132.53` | `2459.24 / 135.32` | `-0.3% / +2.1%` |
| `concurrent_16k` | `overlap p99` / `max` (ms) | `78.73 / 147.10` | **`65.74 / 84.87`** | **`-12.99 / -62.23 ms`** |
| `concurrent_16k` | `s0_tg` / `s1_pp` (t/s) | `92.23 / 886.78` | **`97.03 / 903.88`** | **`+5.2% / +1.9%`** |
| `concurrent_16k` | `stalls > 200 ms` | `0` | `0` | `0` |
| `concurrent_32k` | `overlap p99` / `max` (ms) | `78.27 / 93.83` | **`65.53 / 68.47`** | **`-12.74 / -25.36 ms`** |
| `concurrent_32k` | `s0_tg` / `s1_pp` (t/s) | `93.52 / 1302.62` | **`97.76 / 1317.91`** | **`+4.5% / +1.2%`** |
| `concurrent_32k` | `stalls > 200 ms` | `0` | `0` | `0` |
| `dual_32k` | wall time / pass | `24.201 s / True` | `24.149 s / True` | `-0.052 s` |

Peak telemetry during `itl.json`: `32,210.8 MiB` VRAM, `0.88 GiB` RSS, `0.0 MiB` swap delta.

### 5.4 Extended Prefill Sweep & `c=2` Warm ABBA

Sources: [prefill_sweep_opt16_vs_opt17.txt](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate3/prefill_sweep_opt16_vs_opt17.txt), [c2_abba.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate3/c2_abba.json).

- **Prefill sweep (`pp2048`, `b/ub = 64..1024` at `d=0` and `d=16384`):** All 10 cells flat within `±0.4%`:
  - `d=0`: `1007.60→1007.42`, `1425.16→1425.26`, `1936.75→1943.24`, `2487.73→2491.02`, `2949.48→2953.30 t/s`
  - `d=16384`: `922.43→922.39`, `1288.94→1283.84`, `1704.62→1701.58`, `2148.38→2148.95`, `2496.90→2496.58 t/s`
- **`c=2` warm ABBA (`opt16_rc1` vs `opt17_rc1`):**
  - `c2_greedy`: stream `107.74 → 108.84 t/s` (`+1.02%`), aggregate `212.31 → 216.00 t/s` (`+1.74%`), SHA match `2/6`
  - `c2_sampled`: stream `106.12 → 106.35 t/s` (`+0.22%`), aggregate `212.10 → 212.51 t/s` (`+0.19%`)
  - `c1_greedy`: `147.79 → 148.36 t/s` (`+0.39%`), SHA match `4/5`
  - `max_peak_vram_mib = 32,077.8`, `max_proc_vmswap_mib = 0.0`

---

## 6. Certification Gates 1–4 Summary

### Gate 1 — Max VRAM & Vision (`all_passed: true`)
Source: [gate1_vram.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate1/gate1_vram.json).

| Case | Ctx / `np` | Peak VRAM | RSS | `proc_vmswap` | Swap Δ | Idle After | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `iq2s_trim_r1_2x64k_d0` | `131072 / 2` | `32,031.0 MiB` | `0.88 GiB` | `0.0 MiB` | `0.0 MiB` | `57.1 MiB` | PASS |
| `vision_1x64k_d0` (`UD-IQ2_XXS` + `mmproj-F16`) | `65536 / 1` | `30,136.4 MiB` | `0.75 GiB` | `0.0 MiB` | `0.0 MiB` | `57.1 MiB` | PASS |

### Gate 2 — Backend Ops & Kill Switches (`all_passed: true`)
Source: [gate2_ops.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate2/gate2_ops.json).

- **Full `test-backend-ops`:** **`28,574/28,574` tests passed**, `3/3` backends passed.
- **New Phase 19 kill switches (all PASS):**
  - `GGML_VK_DISABLE_INDEXER_LONGCTX_OPT=1` (`TOP_K,TOP_K_MASK,LIGHTNING_INDEXER`): `865/865` passed
  - `GGML_VK_DISABLE_FA_LONGCTX_OPT=1` (`FLASH_ATTN_EXT`): `6,420/6,420` passed
  - `LLAMA_SERVER_DISABLE_ITL_OPT=1` live server smoke: `itl_opt_on` (`'391'` / `'Red and blue.'`, `32,040.4 MiB`), `itl_opt_off` (`'391'` / `'Red and blue.'`, `32,017.1 MiB`)
- **All 13 inherited `opt16` kill switches (13/13 PASS):** `PREALLOC_Y_RING`, `MMID_W32_IQ3_NOLDS`, `MOE_ROUTER_OPT` (`MUL_MAT` + `ARGSORT`), `IQ3_MATVEC_TPB16`, `Q8_MATVEC_R2`, `LMHEAD_SCREEN_IQ4_XS`, `MOE_DOWN_IQ3`, `MMID_W32_OPT`, `FUSED_Q8_1`, `GDN_WAB_FUSE`, `GDN_EPILOGUE_FUSE`, `TOPK_MOE_FAST` (`MUL_MAT` `3,698/3,698`, `MUL_MAT_ID` `1,780/1,780`, `ARGSORT` `101/101`, `GATED_DELTA_NET` `105/105`).

### Gate 3 — Quality & Functional Suite
Sources: [ppl.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate3/ppl.json), [llama_bench.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate3/llama_bench.json), [canon5_d0.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate3/canon5_d0.json), [suite_2x64k_summary.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate3/suite_2x64k_summary.json), [step1b_16k.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate3/step1b_16k.json), [spb40.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate3/spb40.json), [qwen4_q10.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate3/qwen4_q10.json), [hermes.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate3/hermes.json), [qualify10.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate3/qualify10.json), [qualify10_4096_diag.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate3/qualify10_4096_diag.json).

| Check | `opt17-rc1` | `opt16-rc1` Ref | Notes |
| --- | --- | --- | --- |
| `PPL` (`-c 512 --chunks 25`) | `6.5940 ± 0.20806` | `6.5940 ± 0.20806` | **`ΔPPL = 0.0000`** (`-0.7612` vs `bf16noiq1s 7.3552`) |
| `llama_bench` `d0` (`pp512/1024/2048/tg128`) | `2543.64 / 2951.43 / 2976.16 / 138.84` | `2540.69 / 2956.20 / 2979.28 / 138.73` | Flat |
| `llama_bench` `d8192` (`pp512/1024/2048/tg128`) | `2356.41 / 2738.70 / 2694.01 / 130.65` | `2362.40 / 2735.69 / 2695.42 / 130.24` | Flat |
| `canon5_d0` greedy / sampled | `148.36` / `143.60` t/s | `148.34` / `143.99` t/s | `peak_swap_delta = 0.0` |
| `step1b_16k` | `18/20` (`med=6/6, hard=4/6, hefix=8/8, trunc=0, mean_tg=145.42`) | — | `peak_vram = 32,105.1 MiB` |
| `spb40` (`c=2`) | `39/40` (`planner=20/20, hefix=19/20, trunc=0, mean_tok_s=103.83`) | — | `peak_vram = 32,181.0 MiB` |
| `qwen4_q10` | `10/10` (`mean_decode=146.95`, `agg=147.42`) | — | `peak_vram = 32,181.0 MiB` |
| `hermes` | `cold=2871.26 ms`, `a_warm=83.75 ms`, `b_warm=66.59 ms`, `sys_mut=7168/7500`, `aux_retained=True` | — | `peak_vram = 32,210.8 MiB` |
| `qualify10` | `8/10 @ 1024` (`mean_tg=146.59`) + `2/2 @ 4096` | `8/10 @ 1024` (`mean_tg=146.58`) | Identical |

### Gate 4 — 60-Minute Mixed `c=1 + c=2` Guarded Soak (`passed: true`)
Source: [gate4_soak.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase19/gate4/gate4_soak.json).

- **Duration:** `3,604.3 s` | **Requests:** `2,426` | **`c=2` waves:** `485` | **Errors:** `0` | **Aborted:** `false`
- **Throughput stability:** `probe_first10 = 148.37 t/s` → `probe_last10 = 148.44 t/s` (**`drift = +0.047%`**)
- **Memory & thermals:** `peak_vram = 32,233.8 MiB` (< `32,300 MiB`), `peak_rss = 1.12 GiB`, `max_proc_vmswap = 0.0 MiB`, `peak_swap_delta = 0.0 MiB`, `idle_vram_after = 57.1 MiB`, `max_hwmon = {edge: 66.0°C, junction: 88.0°C, mem: 86.0°C, PPT: 300.0 W}`
- **Per-workload mean `tg` (t/s):** `probe_mergesort=148.42 (n=292)`, `code_lookup=147.47 (n=291)`, `json_structured=142.38 (n=291)`, `sampled_reason=144.38 (n=291)`, `sampled_code=143.45 (n=291)`, `c2_code_lookup=124.09 (n=194)`, `c2_probe_mergesort=115.47 (n=194)`, `c2_sampled_code=111.64 (n=194)`, `c2_sampled_reason=108.20 (n=194)`, `c2_json_structured=102.45 (n=194)`.

---

## 7. Freeze, Replay, Cleanup & Preservation Verification

- Frozen `builds/mistral5-nano-opt17-rc1/bin/` (`66M`) on DISIRI; `ldd` verified clean (no `build-vk` references, no missing libraries).
- Exported all `72` patches to `patches/opt17/` and verified exact `git am --3way` replay tree SHA match (`1ceb73efcbfc813c501e08d0f94a2d83f40a1928`).
- Removed temporary `llama.cpp/`, `build-vk/`, `.venv-build/`, and `/tmp/p19_*` directories on DISIRI.
- Post-cleanup smoke passed (`version: 1.2.0-dev (build 13710, commit 9660514ea)`, `content='391'`, `card1 idle = 57.1 MiB`).
- Preserved intact: `builds/mistral5-nano-opt15-rc1/`, `builds/mistral5-nano-opt16-rc1/`, `/home/<user>/Models/mistral5-nano/`, live `/home/<user>/.config/llama-swap/config.yaml` and all `.bak-*` backups, active `:8000` `fleet-inference.service`, and `/home/<user>/Projects/Qwen4_35B_A3B Optimization/`.

---

## 8. UNAPPLIED Proposed `/home/<user>/.config/llama-swap/config.yaml` Diff

> [!IMPORTANT]
> **NOT APPLIED.** Live `/home/<user>/.config/llama-swap/config.yaml` and `:8000` `fleet-inference.service` were left completely untouched per policy. Apply only after explicit user sign-off.

```diff
   mistral5-nano-max:
     ttl: 600
     aliases:
+    - mistral5_nano_opt17_iq2s_2x64k
     - mistral5_nano_opt16_iq2s_2x64k
     - mistral5_nano_opt15_iq2s_2x64k
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt16-rc1/bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt16-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf --alias mistral5-nano-max --device Vulkan1 --split-mode none -ngl 999 --fit off -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 16384 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt17-rc1/bin
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt17-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf --alias mistral5-nano-max --device Vulkan1 --split-mode none -ngl 999 --fit off -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 16384 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
```

Rollback is switching both paths back from `opt17-rc1` to `opt16-rc1` (preserved in place).
