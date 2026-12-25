# Phase 17 Report — Dense `IQ3_S`/`IQ3_XXS` `MUL_MAT_VEC` Investigation & Paired Hard Coding/Reasoning Shootout

**Date:** 2026-12-25  
**Target host:** DISIRI (`AMD Radeon AI PRO R9700`, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `warp size: 64`, `65,536 B` LDS/CU)  
**Active certified release (unchanged):** **`mistral5-nano-opt15-rc1`** (`llama.cpp` branch `mistral5-nano-opt15` @ `e7258b480e3a59ff51a9f3f305d2d97b4c04cf63`, tree `4fbae0b5b8e97d2b591959ac7a9214cba3f27926`, 64 patches off `cbe12fcef`; `builds/mistral5-nano-opt15-rc1/bin/` untouched)  
**Track 17A kernel decision:** **NO-KEEP** (cleanly reverted all Track 17A experiments; deleted temporary branch `mistral5-nano-opt16`; `opt15-rc1` remains the certified release)  
**Track 17B alias decision:** **Promote `mistral5-nano-max` as default `deep-coder` alias** (tied `80/90` accuracy with `0` vs `1` truncations, `-0.7612` lower WT-2 PPL, **-109.0 s (-3.64%) faster total wall-clock TTS** at `c=2` via `-10.5%` mean / `-32.1%` median shorter thinking traces), while retaining **`mistral5-nano-coder`** as the fast `195.47 t/s` single-stream `d=2` MTP alias  
**Live config modified:** `false` (`/home/<user>/.config/llama-swap/config.yaml` mtime `2026-12-23 14:56:36`, SHA-256 `9ceb6ad03d25da31b3e70e13e8325d5ef334aee53993077a57bd27cce1e2356f`; **PROPOSED, UNAPPLIED** diff in Section 4)  
**External `llama.cpp` pushes / PRs:** `0 / 0`

---

## Executive Summary

1. **Track 17A (Dense `IQ3_S`/`IQ3_XXS` `MUL_MAT_VEC` — NO-KEEP, 50+ configs swept):**
   - Confirmed the `opt15` serialized `GGML_VK_PERF_LOGGER=1` baseline on `GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf`: dense `IQ3_S` (`2,349.04 us`, 125 calls) + `IQ3_XXS` (`386.16 us`, 20 calls) totaled `2,735.20 us` (`25.34%` of `10,795.8 us` serialized).
   - **17A-1 (Zero-LDS L1-cached `iq_grid` + `TPB`/`ROWS`/WG sweep, 14 configs + 23 LDS-kept F32 variants):** Passed `3,698/3,698` TBO `MUL_MAT`, but pure zero-LDS (`w64_t8_r4`) **regressed `+151.1 us/step`** (`2,762.5 → 2,913.6 us`) because RDNA4's 32 KiB L1 data cache per CU thrashes between streaming weight loads and random grid lookups, whereas dedicated 64 KiB LDS isolates the 2 KiB / 1 KiB tables cleanly. Best zero-LDS (`w64_t16_r2`) saved only `-47.5 us` (`-0.44%`), and best LDS-kept bit-exact tuning (`2 KiB LDS, TPB=16, ROWS=2, WG=64`) reached `+0.56%` avg / `+0.61%` warm (`134.65 → 135.48 t/s`) — well below the `>= +1.5%` keep bar.
   - **17A-2 (`mul_mat_vecq` `Q8_1` `dotPacked4x8EXT` for `IQ3_S`/`IQ3_XXS`, 19 configs):** Passed `3,698/3,698` TBO `MUL_MAT` across all configs (using branchless SWAR 4-byte sign negation), and reduced serialized `m=9216` from `42.66 → 30.97 us` (`-27.4%`) and total serialized time by `-83.8 us`. **However, true wall-clock `llama-bench d0_tg128` regressed `-1.24%` to `-4.41%` on every single configuration** (`131.82` vs `133.47 t/s`; warm `132.81` vs `134.44 t/s`), even when restricted to `m >= 9216` (`-1.79%`).
   - **Root cause proven via `GGML_VK_PERF_LOGGER_CONCURRENT=1`:** `ggml_vk_quantize_q8_1` uses a single shared `ctx->prealloc_y` buffer and emits `ggml_vk_sync_buffers` pipeline drains before and after quantization. In `opt15`, F32 `IQ3_S`/`IQ3_XXS` sibling projections (`m=3072`, `m=9216`, `m=4608` = `22.30 MiB` weights + conv/silu) execute **concurrently in `62.36 us` total**, and MoE/shared-expert projections overlap without barriers. Inserting `Q8_1` quantization breaks that GPU concurrency.
   - **Bonus discovery for future work:** Even on unmodified `opt15-rc1`, setting `GGML_VK_DISABLE_MMVQ=1` (moving dense `IQ4_XS` off `Q8_1` MMVQ onto concurrent F32) jumped `canon5 d0` greedy by **`+2.01 t/s` (`+1.41%`: `142.46 → 144.47 t/s`)** and warm `d0_tg128` by **`+1.77 t/s` (`+1.32%`: `134.49 → 136.26 t/s`)** — still below the non-bit-exact `+2.5%` (`+3.5 t/s`) bar (`0/5` greedy SHA parity due to `IQ4_XS` shifting `Q8_1 → F32`), and recorded as a clean lead for Phase 18 (e.g., RDNA4 `n == 1` MMVQ policy or multi-slot `prealloc_y`).
   - **17A-3 (`IQ2_S`/`IQ2_XS`/`IQ2_XXS` dense `MUL_MAT_VEC` audit):** Total `376.04 us` serialized across 19 calls, with `< 40 us/step` concurrent delta recoverable (`< 60 us/step` threshold) → skipped per gate rule.
2. **Track 17B (Paired Hard Eval — `mistral5-nano-max` vs `mistral5-nano-coder` on `opt15-rc1`, `n=90`):**
   - Evaluated **AIME 2025 (`n=30`)** + **LiveCodeBench v6 (`n=60`: 20 easy / 20 medium / 20 hard)** serially on `:18080` with production `2×64K` flags (`temp=0.6`, `top_p=0.95`, `top_k=20`, deterministic per-problem seeds, `max_tokens=16384`, `--reasoning-budget 12288`, `concurrency=2`).
   - **Exact accuracy tie:** **`80/90` (`88.89%`)** on both arms — AIME 2025 **`27/30` (`90.0%`)**, LCB v6 **`53/60` (`88.33%`: `20/20` Easy, `19/20` Medium, `14/20` Hard)**, McNemar `3` vs `3` discordant (`p = 1.0000`).
   - **`mistral5-nano-max` won wall-clock time-to-solution & completion cleanliness:**
     - **Total wall-clock TTS (`c=2`):** **`2,889.4 s` (`48m 09s`)** vs **`2,998.4 s` (`49m 58s`)** (**`-109.0 s` / `-3.64%` faster**; `sum_wall_s` `5,721.8 s` vs `5,952.9 s`, `-3.88%`).
     - **Thinking efficiency:** **`5,774.1` mean / `4,101.0` median** thinking tokens vs `6,449.4` mean / `6,039.0` median (**`-10.47%` mean / `-32.09%` median shorter traces**, peaking at **`-25.1%` mean / `-37.8%` median** on LCB Medium!).
     - **Truncations:** **`0`** (`max`) vs **`1`** (`coder`, `arc194_c` hit 16,384-token limit).
     - **Hardware invariants:** `max` peak VRAM **`32,167.9 MiB`** (`+132.1 MiB` headroom `< 32,300`), `coder` peak VRAM **`31,446.4 MiB`** (`+853.6 MiB` headroom), both **`0.0 MiB` per-process `VmSwap`** and **`57.1 MiB` idle VRAM** after exit.

---

## 1. Track 17A — Dense `IQ3_S` / `IQ3_XXS` `MUL_MAT_VEC` Investigation

### 1.1 Verified `opt15` Baseline (`runs/phase17/opt15_baseline_perf_logger.txt`)
Running `builds/mistral5-nano-opt15-rc1/bin/llama-bench -p 0 -n 16 -r 1` with `GGML_VK_PERF_LOGGER=1` on `IQ2_S-TrimR1-WabQ8.gguf`:

| Op Category | Calls/Step | Serialized Total (`us`) | Share of `10,795.8 us` |
| :--- | ---: | ---: | ---: |
| `IQ3_S` dense `MUL_MAT_VEC` (plain + `SILU` + `TANH/RELU/SQR`) | `125` | `2,349.04` | `21.76%` |
| `IQ3_XXS` dense `MUL_MAT_VEC` (plain + `SILU` + `TANH/RELU/SQR`) | `20` | `386.16` | `3.58%` |
| **Combined `IQ3_S` + `IQ3_XXS` dense target** | **`145`** | **`2,735.20`** | **`25.34%`** |
| `IQ2_S` + `IQ2_XS` + `IQ2_XXS` dense `MUL_MAT_VEC` (Track 17A-3 audit) | `19` | `376.04` | `3.48%` |

*(Key observation: serialized `PERF_LOGGER` summed `10,795.8 us/tok`, whereas real uninstrumented `llama-bench d0_tg128` ran at `133.47 t/s` avg / `134.88 t/s` warm = **`7,414 us/tok`** — a `3,382 us/tok` concurrency overlap factor exposed by `GGML_VK_PERF_LOGGER_CONCURRENT=1`.)*

### 1.2 Track 17A-1 — Zero-LDS `iq_grid` & LDS-Kept Bit-Exact Tuning (`runs/phase17/track17a/17a1_sweep.json`)
All variants passed `test-backend-ops test -b Vulkan1 -o MUL_MAT` (`3,698/3,698` PASS ON/OFF).

| Experiment / Variant | Metric Mode | Baseline | Candidate | Delta | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Pure zero-LDS (`w64_t8_r4`, `iq_grid` L1) | `PERF_LOGGER` IQ3 / Total | `2,762.5 / 10,872.7 us` | `2,913.6 / 10,987.4 us` | **`+151.1 / +114.7 us`** (`+1.05%` slower) | Reject (L1 thrash) |
| Best zero-LDS (`w64_t16_r2`, 14-pt sweep) | `PERF_LOGGER` IQ3 / Total | `2,762.5 / 10,872.7 us` | `2,756.6 / 10,825.2 us` | `-5.9 / -47.5 us` (`-0.44%`) | Fail `< 1.5%` bar |
| 4 KiB LDS `f16`-packed grid + SWAR sign-XOR (`w64_t16_r4`, best of 12) | Wall-clock `d0_tg128` avg / warm | `133.41 / 134.88 t/s` | `133.20 / 134.64 t/s` | `-0.16% / -0.17%` | Reject (4 KiB LDS occupancy) |
| 2 KiB LDS `TPB=16, ROWS=4` hoisted-B + sign-XOR | Wall-clock `d0_tg128` avg / warm | `133.19 / 134.65 t/s` | `132.65 / 134.04 t/s` | `-0.41% / -0.45%` | Reject (VGPR occupancy) |
| 2 KiB LDS `f16vec2` packed FMA (best of 3) | Wall-clock `d0_tg128` avg / warm | `133.19 / 134.65 t/s` | `131.18 / 132.67 t/s` | `-1.51% / -1.47%` | Reject (unpack overhead) |
| **2 KiB LDS `TPB=16, ROWS=2, WG=64` (best bit-exact F32)** | **Wall-clock `d0_tg128` avg / warm** | **`133.19 / 134.65 t/s`** | **`133.94 / 135.48 t/s`** | **`+0.56% / +0.61%`** (`-45.3 us/tok`) | **Fail `< 1.5%` bar** |

### 1.3 Track 17A-2 — `mul_mat_vecq` `Q8_1` `dotPacked4x8EXT` (`runs/phase17/track17a/17a2_sweep_*.json`)
Implemented `DATA_A_IQ3_S` and `DATA_A_IQ3_XXS` in `mul_mat_vecq.comp` / `mul_mat_vecq_funcs.glsl` with branchless SWAR 4-byte two's-complement sign negation (`iq3_apply_sign4`, exact because all grid bytes lie strictly in `[1, 62]`) behind `GGML_VK_DISABLE_MMVQ_IQ3=1`. All configs passed `3,698/3,698` TBO `MUL_MAT`.

| Variant | Serialized `PERF_LOGGER` (`iq3` / `total`) | Real Wall-Clock `llama-bench d0_tg128` (`r=5`) | Wall-Clock Delta vs `OFF` |
| :--- | :---: | :---: | :---: |
| `OFF` (`GGML_VK_DISABLE_MMVQ_IQ3=1`) | `2,739.2 / 10,796.3 us` | `133.47 t/s` (`134.44` warm) | baseline |
| `K_PER_ITER=16`, LDS (`w64_r1` best of 9) | `2,647.5 / 10,712.5 us` (`-83.8 us`; `m9216`: `42.66→30.97 us`) | *(superseded by K32 & no-LDS wall-clock checks)* | — |
| `K_PER_ITER=16`, zero-LDS (`w64_r1/r2/r4`, `w32_r1`, `k1536`) | `2,674.7 / 10,775.8 us` (`-78.4 us`) | `129.25 – 130.77 t/s` (vs `133.03` OFF) | **`-1.69%` to `-2.84%`** |
| `K_PER_ITER=32`, LDS (`w64_r1/r2/r4`, `w32_r1/r2/r4`) | — | `127.59 – 131.82 t/s` (`132.81` warm best) | **`-1.24%` to `-4.41%`** |
| `K_PER_ITER=32`, LDS `m >= 4608` / `m >= 9216` only | — | `130.84 – 131.08 t/s` | **`-1.79%` to `-1.97%`** |

**Concurrency Root Cause (`GGML_VK_PERF_LOGGER_CONCURRENT=1`) & `IQ4_XS` Bonus Discovery:**
- Under `GGML_VK_PERF_LOGGER_CONCURRENT=1`, the 3 GDN projections (`m=3072`, `m=9216`, `m=4608`) execute as **one concurrent wave** (`62.36 us` total when all three are F32 `IQ3_S`), and `ffn_up_shexp` overlaps with `MOE_DOWN_SUM`. Whenever any projection in that wave uses `Q8_1` MMVQ (`IQ4_XS` in `opt15`, or `IQ3_S`/`IQ3_XXS` in 17A-2), `ggml_vk_quantize_q8_1` + `ggml_vk_sync_buffers` on the shared `ctx->prealloc_y` buffer stalls the wave (`65.55 – 68.48 us` when one sibling is `IQ4_XS` MMVQ, `+3.2 – +6.1 us/layer`!).
- Confirming this directly on unmodified `opt15-rc1`: setting `GGML_VK_DISABLE_MMVQ=1` jumped `d0_tg128` warm from `134.49 → 136.26 t/s` (`+1.32%`) and `canon5 d0` greedy from `142.46 → 144.47 t/s` (`+2.01 t/s`, `+1.41%`, `0/5` greedy SHA parity since `IQ4_XS` moves from `Q8_1` to F32). Combined with `2 KiB LDS TPB=16` `IQ3_S`, warm `d0_tg128` reached `136.59 t/s` (`+1.56%`), still short of the `+2.5%` (`+3.5 t/s`) non-bit-exact bar.

### 1.4 Track 17A-3 — `IQ2_S`/`IQ2_XS`/`IQ2_XXS` Dense `MUL_MAT_VEC` Audit
Total serialized cost is `376.04 us` across 19 calls (`iq2_s`: `205.16 us`, `iq2_xs`: `134.04 us`, `iq2_xxs`: `36.84 us`). Under `PERF_LOGGER_CONCURRENT=1`, these projections already run at `1,500–1,900 GFLOPS/s` (`29.86 us` on `iq2_s m=9216`) with at most `~35–40 us/step` concurrent delta vs `iq3_s` — below the `>= 60 us/step` audit trigger, so skipped per handoff rule.

---

## 2. Track 17B — Paired Hard Coding & Reasoning Shootout (`mistral5-nano-max` vs `mistral5-nano-coder`)

Harness: [phase17_17b_hard_eval.py](file:///home/<user>/workspace/mistral5-nano-opt/scripts/phase17_17b_hard_eval.py) reusing Qwen4's read-only `bench_lcb_aime_paired.py` graders (`sys.dont_write_bytecode = True`, zero files touched under `Qwen4_35B_A3B Optimization/`).  
Artifact: [hard_eval_summary.json](file:///home/<user>/workspace/mistral5-nano-opt/runs/phase17/track17b/hard_eval_summary.json) (binary: `builds/mistral5-nano-opt15-rc1/bin/`, `:18080` serial, `2×64K`, `-b 1024 -ub 1024`, `--load-mode none --cache-ram 0`, `temp=0.6`, `top_p=0.95`, `top_k=20`, `max_tokens=16384`, `--reasoning-budget 12288`, `concurrency=2`).

### 2.1 Slice-by-Slice Accuracy, Thinking Efficiency & Wall-Clock TTS

| Slice (`n`) | `max` Pass | `coder` Pass | McNemar (`max_only` / `coder_only` / `p`) | `max` Think Tok (Mean / Med) | `coder` Think Tok (Mean / Med) | `max` Agg `t/s` | `coder` Agg `t/s` (`acc`) | `max` Sum Wall | `coder` Sum Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **Overall (`90`)** | **`80/90` (`88.89%`)** | **`80/90` (`88.89%`)** | `3 / 3` (`p = 1.0000`) | **`5,774.1 / 4,101.0`** | `6,449.4 / 6,039.0` | `99.43` | `108.57` (`0.5809`) | **`5,721.8 s`** | `5,952.9 s` |
| **AIME 2025 (`30`)** | **`27/30` (`90.00%`)** | **`27/30` (`90.00%`)** | `1 / 1` (`p = 1.0000`) | **`6,330.0 / 4,208.0`** | `6,783.6 / 6,039.0` | `99.32` | `111.22` (`0.6111`) | `2,053.1 s` | **`1,975.9 s`** |
| **LCB v6 Total (`60`)** | **`53/60` (`88.33%`)** | **`53/60` (`88.33%`)** | `2 / 2` (`p = 1.0000`) | **`5,496.1 / 3,726.5`** | `6,282.2 / 6,175.0` | `99.50` | `107.21` (`0.5654`) | **`3,668.7 s`** | `3,977.0 s` |
| — LCB Easy (`20`) | `20/20` (`100.0%`) | `20/20` (`100.0%`) | `0 / 0` (`p = 1.0000`) | **`553.5 / 332.5`** | `825.5 / 368.5` | `99.29` | `113.08` (`0.6016`) | **`160.6 s`** | `216.5 s` |
| — LCB Medium (`20`) | `19/20` (`95.0%`) | `19/20` (`95.0%`) | `0 / 0` (`p = 1.0000`) | **`5,380.4 / 4,324.0`** | `7,180.8 / 6,952.0` | `99.75` | `107.80` (`0.5730`) | **`1,177.9 s`** | `1,470.9 s` |
| — LCB Hard (`20`) | `14/20` (`70.0%`) | `14/20` (`70.0%`) | `2 / 2` (`p = 1.0000`) | **`10,554.5 / 12,299.5`** | `10,840.4 / 12,300.0` | `99.39` | `106.40` (`0.5578`) | `2,330.2 s` | **`2,289.7 s`** |

### 2.2 End-to-End Telemetry, Truncations & Discordant Cases

| Arm | Wall-Clock TTS (`c=2`) | Truncations | Mean Pred Tok | Peak VRAM (`< 32,300`) | Peak RSS | `proc_vmswap` | `sys_swap_d` | Idle After |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mistral5-nano-max`** | **`2,889.4 s` (`-109.0 s`, `-3.64%`)** | **`0`** | **`6,132.4`** (`-10.35%`) | **`32,167.9 MiB`** (`+132.1`) | `0.87 GiB` | **`0.0 MiB`** | `0.0 MiB` | `57.1 MiB` |
| **`mistral5-nano-coder`** | `2,998.4 s` | `1` (`arc194_c`) | `6,840.1` | **`31,446.4 MiB`** (`+853.6`) | `1.46 GiB` | **`0.0 MiB`** | `0.0 MiB` | `57.1 MiB` |

- **6 Discordant problems (`both_pass = 77`, `both_fail = 7`):**
  - `max`-only passes (`3`): `aime2025_14` (`got=60` vs `coder got=86`), LCB Hard `3701` (`coder` `IndexError`), LCB Hard `3725` (`max` solved cleanly in `8,432` think tok vs `coder` exhausted `12,300` budget and WA).
  - `coder`-only passes (`3`): `aime2025_19` (`max` stopped early at `777` think tok, `got=215`), LCB Hard `abc394_g` (`max` DSU `IndexError`), LCB Hard `arc196_a` (`max` `IndexError`).
- **1 Truncation:** `coder` hit `16,384` tokens (`finish_reason="length"`) on LCB Hard `arc194_c`, leaving an unclosed markdown code block; `max` had `0` truncations across all `90` problems.

### 2.3 Default Coding Alias Decision
Applying the Phase 17 handoff decision rule:
> *"If `mistral5-nano-max` beats `coder` by `>= +4` problems OR matches/exceeds wall-clock time-to-solution due to shorter thinking traces → recommend promoting `mistral5-nano-max` as default `deep-coder` alias (while keeping `mistral5-nano-coder` as fast `195 t/s` MTP alias)."*

- **`mistral5-nano-max` directly satisfies the wall-clock TTS condition:** Under production `2×64K` `c=2` load, `max`'s `-10.47%` shorter mean (`-32.09%` shorter median) thinking traces saved `708` generated tokens per problem (`-10.35%`), completely overcoming `coder`'s `+9.2%` per-stream speed edge (`108.57` vs `99.43 t/s`) to finish **`109.0 s` (`-3.64%`) faster wall-clock** with `0` truncations and `-0.7612` better WT-2 PPL (`6.5940` vs `7.3552`).
- **Trade-off note for `c=1` single-stream interactive use:** At `concurrency=1`, `coder` (`195.47 t/s` greedy / `181.20 t/s` sampled) remains `+31–37%` faster per token than `max` (`142.67` / `138.46 t/s`), so retaining `mistral5-nano-coder` as a dedicated fast interactive alias gives users both tiers cleanly.
- **Recommendation:** Promote all 4 profiles to **`builds/mistral5-nano-opt15-rc1/bin/`**, add **`mistral5-nano-max`** carrying the **`deep-coder`** alias, and retain **`mistral5-nano-coder`** with `fast-coder` / `mistral5_nano_opt15_2x64k` aliases.

---

## 3. Track 17C — Certification Status, Cleanup & Invariant Verification

- **Conditional Certification (`opt16` skipped per rule):** Because Track 17A yielded no net winning kernel over `opt15-rc1`, all experimental changes were cleanly reverted, branch `mistral5-nano-opt16` was deleted, `llama.cpp` was restored to clean `mistral5-nano-opt15` @ `e7258b480e3a59ff51a9f3f305d2d97b4c04cf63` (exact tree `4fbae0b5b8e97d2b591959ac7a9214cba3f27926`), and `build-vk` was cleanly rebuilt from `e7258b480`. Already-certified `builds/mistral5-nano-opt15-rc1/bin/` (`Gates 1–4 PASS` in `PHASE16_REPORT.md`) remains untouched.
- **Preservation & cleanliness checks verified on DISIRI:**
  - `builds/mistral5-nano-opt14-rc1/` (`138` entries) and `builds/mistral5-nano-opt15-rc1/` (`31` entries including `28` files in `bin/`) untouched.
  - `/home/<user>/Models/mistral5-nano/` untouched.
  - `/home/<user>/Projects/Qwen4_35B_A3B Optimization/` strictly read-only (`0` modified or created files, `0` `__pycache__` artifacts).
  - `/home/<user>/.config/llama-swap/config.yaml` untouched (SHA-256 `9ceb6ad03d25da31b3e70e13e8325d5ef334aee53993077a57bd27cce1e2356f`, `:8000` undisturbed).
  - `/tmp/p17_*` cleaned (`0` leftovers), `0` stray `llama-server` processes, `card1` idle VRAM = **`57.1 MiB`** (`59,912,192` bytes `< 500 MiB`).

---

## 4. Proposed `llama-swap` `config.yaml` Diff (**UNAPPLIED**)

```diff
 models:
+  mistral5-nano-max:
+    ttl: 600
+    aliases:
+    - mistral5_nano_opt15_iq2s_2x64k
+    - deep-coder
+    - max-accuracy
+    env:
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf --alias mistral5-nano-max --device Vulkan1 --split-mode none -ngl 999 --fit off -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 8192 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
   mistral5-nano-coder:
     ttl: 600
     aliases:
-    - mistral5_nano_opt14_2x64k
-    - deep-coder
+    - mistral5_nano_opt15_2x64k
+    - fast-coder
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin
     - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf --alias mistral5-nano-coder --device Vulkan1 --split-mode none -ngl 999 --fit off -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50 -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 28 --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2 --spec-draft-batch-slots 1 --spec-draft-batch-n 2 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 8192 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf --alias mistral5-nano-coder --device Vulkan1 --split-mode none -ngl 999 --fit off -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50 -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 28 --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2 --spec-draft-batch-slots 1 --spec-draft-batch-n 2 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 8192 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
   mistral5-nano-256k:
     ttl: 600
     aliases:
-    - mistral5_nano_opt14_1x256k
+    - mistral5_nano_opt15_1x256k
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin
     - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --alias mistral5-nano-256k --device Vulkan1 --split-mode none -ngl 999 --fit off -c 262144 -np 1 -ctk q8_0 -ctv q8_0 --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 28 --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 8192 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --alias mistral5-nano-256k --device Vulkan1 --split-mode none -ngl 999 --fit off -c 262144 -np 1 -ctk q8_0 -ctv q8_0 --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 28 --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 8192 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
   mistral5-nano-vision:
     ttl: 600
     aliases:
-    - mistral5_nano_opt14_vision_1x64k
+    - mistral5_nano_opt15_vision_1x64k
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --mmproj /home/<user>/Models/mistral5-nano/mmproj/mmproj-F16.gguf --alias mistral5-nano-vision --device Vulkan1 --split-mode none -ngl 999 --fit off -c 65536 -np 1 -ctk q8_0 -ctv q8_0 --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --backend-sampling --reasoning-budget 8192 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --mmproj /home/<user>/Models/mistral5-nano/mmproj/mmproj-F16.gguf --alias mistral5-nano-vision --device Vulkan1 --split-mode none -ngl 999 --fit off -c 65536 -np 1 -ctk q8_0 -ctv q8_0 --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --backend-sampling --reasoning-budget 8192 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
```
