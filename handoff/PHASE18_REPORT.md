# Phase 18 Report — `mistral5-nano-opt16-rc1` Kernel Certification & Production `--reasoning-budget` Sweep

**Date:** 2026-12-26  
**Target host:** DISIRI (`AMD Radeon AI PRO R9700`, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `warp size: 64`, `65,536 B` LDS/CU)  
**Production model (`mistral5-nano-max`):** `/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf`  
**New certified release:** **`mistral5-nano-opt16-rc1`** (`llama.cpp` branch `mistral5-nano-opt16` @ `a0898333493ad37a10fbcd57378cc9b6619b7fff`, tree `4d95b5379b8181f43417b96e9a1fa69a1b72bc55`, `68` patches off `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`, clean `git am --3way` replay verified; frozen at `builds/mistral5-nano-opt16-rc1/bin/`)  
**Prior certified release (preserved untouched):** `builds/mistral5-nano-opt15-rc1/bin/` (`64` patches, tree `4fbae0b5b8e97d2b591959ac7a9214cba3f27926`)  
**Live configs modified:** `false` (`/home/<user>/.config/llama-swap/config.yaml` mtime `2026-12-25 16:41:35`, SHA-256 `7bcd9eb9f93e3bee1856bcc90838063ac1edd7f9986976ed1eb1f4273c73841d`; `/home/<user>/stack/litellm/config.yaml` untouched; `:8000` `fleet-inference.service` undisturbed)  
**External `llama.cpp` pushes / PRs:** `0 / 0`

---

## Executive Summary

1. **Track 18A (`mistral5-nano-opt16` Vulkan Kernels — CERTIFIED, `+4.02%` / `+5.72 t/s` warm ABBA):**
   - Stacked four targeted RDNA4 optimizations (`18A-1a`, `18A-2`, `18A-3`, `18A-4`) with **five independent runtime `GGML_VK_DISABLE_*=1` kill switches**, `+0.5 MiB` VRAM delta, `0.0 MiB` per-process `VmSwap`, and **`0.0000` WikiText-2 PPL delta (`6.5940 ± 0.2081`)**:
     - **Combined warm ABBA (`opt16` vs all-5-switches-OFF = `opt15`):**
       - `canon5 d0` greedy: **`142.46 → 148.18 t/s` (`+5.72 t/s`, `+4.02%`)** — more than **2×** the `+2.0%` (`+2.8 t/s`) keep bar.
       - `canon5 d0` sampled (`temp=0.7, top_p=0.95, top_k=40`): **`139.61 → 144.70 t/s` (`+5.09 t/s`, `+3.65%`)**.
       - `llama-bench d0_tg128` (`r=5`): **`132.80 → 138.03 t/s` (`+5.23 t/s`, `+3.94%`)** (Gate 3 uninstrumented `d0_tg128` reached **`138.73 t/s`**; `d8192_tg128` **`130.24 t/s`**).
       - `GGML_VK_PERF_LOGGER_CONCURRENT=1`: **`9,377.68 → 8,983.12 us/step` (`-394.56 us`, `-4.21%`)**.
   - `18A-1a`, `18A-2`, and `18A-3` each maintained **`5/5` bit-exact SHA-256 greedy parity** (`+2.47%` cumulative); `18A-4` (`IQ3_S TPB=16` + `Q8_0 ROWS=2`) added `+1.25%` (`+1.83 t/s`) via exact-F32 math with 1-ULP reduction/FMA reassociation and **`0.0000` WT-2 PPL delta** (`6.5940 ± 0.20806`). `18A-1b` (non-bit-exact `n==1` `IQ4_XS` F32 policy) was cleanly skipped because the remaining gap vs `GGML_VK_DISABLE_MMVQ=1` was only `+0.79%` (`< +0.8%` trigger, far below the `+1.2%` non-bit-exact keep bar).

2. **Track 18C (`mistral5-nano-opt16-rc1` Certification Gates 1–4 — ALL 4 PASSED):**
   - **Gate 1 (VRAM & `VmSwap`):** Retained `mistral5-nano-max` `2×64K d=0` **`32,031.0 MiB`** (`+269.0 MiB` headroom `< 32,300 MiB`) and reserve `mistral5-nano-vision` `1×64K d=0` **`30,136.4 MiB`**, both **`0.0 MiB` per-process `VmSwap`** and `57.1 MiB` idle after exit.
   - **Gate 2 (TBO + Kill Switches):** Full **`28,574/28,574` tests passed (`3/3` backends)** + **`13/13`** kill-switch TBO checks PASS (all 5 new `18A` switches + 8 inherited switches).
   - **Gate 3 (Full Eval Suite on `IQ2_S-TrimR1-WabQ8`):** WT-2 PPL **`6.5940 ± 0.2081`**, `canon5 d0` **`148.34 t/s` greedy / `143.99 t/s` sampled**, `spb40` **`39/40`** (`0` trunc, `103.12 t/s`), `qwen4_q10` **`10/10`** (`146.77 t/s`), `hermes` **`aux_retained=True`**, `itl` **`4/4` PASS** (`p50=6.7 ms`, `p99=78.3 ms`, `32,200.2 MiB`), `Qualify10` **`8/10 @ 1024` / `10/10 @ 4096`**.
   - **Gate 4 (60-Min Guarded Soak):** **`2,191` requests, `0` errors**, rock-solid flat **`32,092.3 MiB`** peak VRAM, **`0.0 MiB` `VmSwap`**, **`-0.067%` throughput drift** (`148.63 → 148.53 t/s`).
   - **Freeze & Clean:** Committed `a08983334` before final Release build (`llama-server --version` clean, no `-dirty`), froze self-contained `ldd`-clean `builds/mistral5-nano-opt16-rc1/bin/`, exported `patches/opt16/` (`68` patches) with verified exact `git am --3way` tree-SHA match, and deleted temporary `llama.cpp/`, `build-vk/`, `.venv-build/`, and `/tmp` files on DISIRI.

3. **Track 18B (Production `--reasoning-budget` Sweep on Certified `opt16-rc1` — RECOMMEND `--reasoning-budget 16384`):**
   - Swept all five tiers (`rb=4096 / 8192 / 12288 / 16384 / 20480`) across AIME 2025 (`n=30`) + LiveCodeBench v6 (`n=60`, `450` graded problems total, **`0` truncations**):
     - **`rb=4096` (`max=12288`):** `75/90` (`83.33%`) — drops `-5` problems vs live `rb=8192`.
     - **`rb=8192` (`max=16384`, live baseline):** `80/90` (`88.89%`) — AIME `28/30`, LCB `52/60` (`12/20` Hard), `35` budget hits (`10` fail), `p99=96.80 s`.
     - **`rb=12288` (`max=16384`):** `82/90` (`91.11%`) — AIME `27/30`, LCB `55/60` (`15/20` Hard), `27` budget hits (`7` fail), `p99=141.37 s`.
     - **`rb=16384` (`max=24576`, RECOMMENDED):** **`86/90` (`95.56%`)** — AIME **`28/30` (`93.33%`)**, LCB **`58/60` (`96.67%`: `20/20` Easy, `20/20` Med, `18/20` Hard)**, **`+6` problems (`+6.67 pp`) vs live `rb=8192`** (`LCB Hard` `6-0` discordant, exact McNemar **`p = 0.03125`**) and **`+4` problems vs `rb=12288`**, `0` truncations, **`p99 = 176.71 s`** (`< 240 s`, `+123.3 s` headroom below LiteLLM `timeout: 300 s`), **`max = 179.56 s`**, peak VRAM **`32,198.5 MiB`**, `0.0 MiB` `VmSwap`.
     - **`rb=20480` (`max=28672`, conditional):** `86/90` (`95.56%`) — AIME `29/30`, LCB `57/60` (`+0` overall saturation, `p99=218.51 s`, would require raising LiteLLM `max_tokens > 24576`) → stop at `16384`.
   - **Agentic / Interactive Coding Sanity Gate (`rb=16384` vs live `rb=8192`):** `0` truncations across all 70 tasks (`Step 1B 16K` `19/20` with `p50=33.37 s` vs `37.42 s` = **`-10.8%`**, `spb40` `39/40` with `p50=6.97 s` vs `7.18 s` = **`-2.9%`**, `Qualify10 @ 4096` `10/10` with `p50=3.63 s` vs `3.62 s` = `+0.3%`, `LCB Easy p50=5.37 s` vs `5.82 s` = **`-7.7%`**), peak VRAM `32,248.6 MiB < 32,300 MiB`, `0.0 MiB` `VmSwap`.
   - **Zero LiteLLM config changes needed:** `/home/<user>/stack/litellm/config.yaml` (`disiri-coder` & `disiri-reviewer-heavy`) already specifies `max_tokens: 24576` (`8,192` tokens of answer headroom above `rb=16384`) and `timeout: 300`.

---

## 1. Track 18A — `mistral5-nano-opt16` Concurrency & Kernel Track

### 1.1 Zero-Build `opt15-rc1` Concurrent Diagnostic (`runs/phase18/diag_opt15/`)
Running `GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_CONCURRENT=1` on frozen `builds/mistral5-nano-opt15-rc1/bin/` (`llama-bench -p 0 -n 16 -r 1`):

| Mode | Concurrent Total (`us/step`) | Delta vs Default | Interpretation |
| :--- | :---: | :---: | :--- |
| `default` (`opt15-rc1`) | `9,561.85` | baseline | Shared `prealloc_y` drains sibling waves |
| `GGML_VK_DISABLE_MMVQ=1` | `9,430.39` | **`-131.46 us`** (`-1.37%`) | Confirms `IQ4_XS` `Q8_1` barrier stall |
| `GGML_VK_DISABLE_FUSED_Q8_1=1` | `9,592.63` | `+30.78 us` (`+0.32%`) | Fused `Q8_1` helps when kept |

*(Key root-cause finding: on RDNA4 (`AMD_RDNA4 != AMD_GCN`), `Q8_0` never uses MMVQ at `n=1` — only `IQ4_XS` and `Q4_K` (`k >= 2048`) did, causing spurious `ggml_vk_sync_buffers` drains on shared `ctx->prealloc_y` across GDN sibling projections and `ffn_up_shexp`.)*

### 1.2 Per-Subtrack Results & Warm ABBA Progression (`runs/phase18/track18a/`)

| Subtrack & Commit | Mechanism & Kill Switch | `PERF_LOGGER_CONCURRENT` Delta | Warm ABBA `d0_tg128` (`r=5`) | Warm ABBA `canon5 d0` (greedy) | Greedy SHA Parity | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **18A-1a** (`e0d04aa4d`) | 4-slot `512 KiB` `ctx->prealloc_y_ring` (`n <= 4`) + fixed `ggml_vk_hc_consumer_uses_q8_1` lookahead (`GGML_VK_DISABLE_PREALLOC_Y_RING=1`) | `9,600.97 → 9,476.18 us` (`-124.79 us`) | `133.55 → 134.64` (`+1.09`, `+0.82%`) | `142.74 → 143.91` (`+1.17`, `+0.82%`) | **`5/5`** | **KEEP** |
| **18A-1b** | Conditional `n==1` `IQ4_XS` F32 policy (`GGML_VK_DISABLE_RDNA4_N1_F32_POLICY=1`) | — | Gap vs `DISABLE_MMVQ=1`: `133.86 → 134.92` (`+0.79% < +0.8%` trigger / `+1.2%` bar) | — | `0/5` | **SKIP (per gate rule)** |
| **18A-2** (`375dff52f`) | Zero-LDS Wave32 `MMID_IQ_W32_RELU_SQR` (`WG_SG=1, ROWS=2, UNROLL_NB3=1`) for `IQ2_S` (10 MoE UP layers, drops `8 KiB` LDS copy) (`GGML_VK_DISABLE_MMID_W32_IQ3_NOLDS=1`) | `IQ2_S`: `597.22 → 458.46 us` (`-138.76 us`) | `134.30 → 135.68` (`+1.38`, `+1.03%`) | `143.63 → 145.12` (`+1.49`, `+1.04%`) | **`5/5`** | **KEEP** |
| **18A-3** (`e14f77ed6`) | Fused exact-`F32` `moe_router_topk_f32.comp` (`64` WGs × `4` Wave64 sg × `2` rows = `512` experts, `1 KiB` atomic counter, exact `TOPK_MOE_SIGMOID_NORM_BIAS`) + `pipeline_dmmv_f32_r2` (`GGML_VK_DISABLE_MOE_ROUTER_OPT=1`) | `9,237.10 → 9,078.38 us` (`-158.73 us`) | `135.69 → 136.98` (`+1.29`, `+0.95%`) | `145.16 → 146.27` (`+1.11`, `+0.76%`) | **`5/5`** | **KEEP** |
| **18A-4** (`a08983334`) | Exact-F32 `n==1` dense `IQ3_S` `2 KiB` LDS `TPB=16 ROWS=2 WG=64` (`GGML_VK_DISABLE_IQ3_MATVEC_TPB16=1`) + `Q8_0` `ROWS=2` (`GGML_VK_DISABLE_Q8_MATVEC_R2=1`) | Total cut reaches `-394.56 us` | `136.90 → 138.59` (`+1.69`, `+1.23%`) | `146.23 → 148.06` (`+1.83`, `+1.25%`) | `1/5` *(1-ULP reassoc; `ΔPPL=0.0000`)* | **KEEP** |
| **Combined `opt16` vs `opt15`** | **All 5 new switches ON vs all 5 OFF** | **`9,377.68 → 8,983.12 us` (`-394.56 us`, `-4.21%`)** | **`132.80 → 138.03` (`+5.23`, `+3.94%`)** | **`142.46 → 148.18` (`+5.72`, `+4.02%`)** *(sampled: `139.61 → 144.70`, `+5.09`, `+3.65%`)* | `1/5` *(`ΔPPL=0.0000`)* | **CERTIFIED** |

### 1.3 Rejected `18A-2` Variants & `18A-4` Upstream / `Q8_0` Audits
- **Rejected `18A-2` variants (do not retry on `gfx1201`):**
  - Moving `IQ3_XXS` / `IQ3_S` MoE UP (`14` layers) off native Wave64 generic `mul_mat_vec_id` (`41.0 us`) onto Wave32 `MMID_IQ_W32` (`44.4 us`) regressed `-1.27 t/s` wall-clock and broke greedy parity (`2/5`).
  - Zero-LDS `IQ2_XS` regressed `+7.3 us` vs `4 KiB` LDS.
  - Wave64 `MOE_DOWN_SUM` gained `+0.75 t/s` (`145.07 → 145.82`) but broke `5/5` bit-exact parity (`1/5`), so `MOE_DOWN_SUM` was left untouched.
- **Read-only upstream `llama.cpp` Vulkan audit (`cbe12fcef..origin/master`):** `9` commits touched `ggml/src/ggml-vulkan/` (notably `50f577f42` tuning RDNA3 `DMMV_WG_SIZE_LARGE` for 8/16-bit weights — orthogonal to our RDNA4 subgroup matvec tuning; no upstream rebase required).
- **`Q8_0` dense matvec audit:** After `18A-3`, `q8_0 m=768 k=3072` (`ffn_latent_down`) overlapped completely with `MOE_ROUTER_TOPK_F32`, while remaining dense `Q8_0` matvecs still used `rm_stdq = 1` (`NUM_ROWS = 1`) on RDNA4. Raising `n==1` `Q8_0` subgroup matvec to `NUM_ROWS = 2` added `+0.82 t/s` (`+0.56%`) cleanly on `canon5 d0`, stacking additively with `IQ3_S TPB=16 ROWS=2` (`+0.82 t/s`) for `+1.83 t/s` (`+1.25%`) warm ABBA.

---

## 2. Track 18C — `mistral5-nano-opt16-rc1` Certification Gates 1–4

### 2.1 Gate 1 — VRAM & Per-Process `VmSwap` (`runs/phase18/gate1/gate1_vram.json`)
| Retained HDD Profile | Context / Slots / Batch | Peak VRAM (`< 32,300`) | Headroom | Peak RSS | Per-Process `VmSwap` | Idle After | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mistral5-nano-max` (`IQ2_S-TrimR1-WabQ8`) | `2×64K`, `d=0`, `-b 1024` | **`32,031.0 MiB`** | `+269.0 MiB` | `0.88 GiB` | **`0.0 MiB`** | `57.1 MiB` | **PASS** |
| `mistral5-nano-vision` (`UD-IQ2_XXS` + `mmproj-F16`) | `1×64K`, `d=0`, `-b 1024` | **`30,136.4 MiB`** | `+2,163.6 MiB` | `0.75 GiB` | **`0.0 MiB`** | `57.1 MiB` | **PASS** |

### 2.2 Gate 2 — Full `test-backend-ops` & All 13 Kill Switches (`runs/phase18/gate2/gate2_ops.json`)
- **Full `test-backend-ops test -b Vulkan1`:** **`28,574/28,574 tests passed`**, **`3/3 backends passed`**.
- **New `18A` kill switches (`6/6` PASS):** `GGML_VK_DISABLE_PREALLOC_Y_RING=1` (`MUL_MAT` `3,698/3,698`), `GGML_VK_DISABLE_MMID_W32_IQ3_NOLDS=1` (`MUL_MAT_ID` `1,780/1,780`), `GGML_VK_DISABLE_MOE_ROUTER_OPT=1` (`MUL_MAT` `3,698/3,698` & `ARGSORT` `101/101`), `GGML_VK_DISABLE_IQ3_MATVEC_TPB16=1` (`MUL_MAT` `3,698/3,698`), `GGML_VK_DISABLE_Q8_MATVEC_R2=1` (`MUL_MAT` `3,698/3,698`).
- **Inherited kill switches (`7/7` PASS):** `GGML_VK_DISABLE_LMHEAD_SCREEN_IQ4_XS=1`, `GGML_VK_DISABLE_MOE_DOWN_IQ3=1`, `GGML_VK_DISABLE_MMID_W32_OPT=1`, `GGML_VK_DISABLE_FUSED_Q8_1=1`, `GGML_VK_DISABLE_GDN_WAB_FUSE=1`, `GGML_VK_DISABLE_GDN_EPILOGUE_FUSE=1`, `GGML_VK_DISABLE_TOPK_MOE_FAST=1`.

### 2.3 Gate 3 — Full Eval Suite on `IQ2_S-TrimR1-WabQ8` (`runs/phase18/gate3/`)
| Benchmark / Suite | `opt15-rc1` Reference | **`opt16-rc1` Gate 3** | Notes / Telemetry |
| :--- | :---: | :---: | :--- |
| WikiText-2 PPL (`-c 512 --chunks 25`) | `6.5940 ± 0.2081` | **`6.5940 ± 0.2081`** | Exact `0.0000` delta (`31,393.3 MiB`, `0.0` swap) |
| `llama-bench d0_tg128` (`r=5`) | `133.55 t/s` | **`138.73 ± 3.41 t/s`** | **`+5.18 t/s` (`+3.88%`)** |
| `llama-bench d8192_tg128` (`r=5`) | `124.99 t/s` | **`130.24 ± 7.75 t/s`** | **`+5.25 t/s` (`+4.20%`)** |
| `llama-bench d0_pp512 / pp1024 / pp2048` | `2,530 / 2,953 / 2,975` | **`2,540.69 / 2,956.20 / 2,979.28 t/s`** | Zero prefill regression |
| `llama-bench d8192_pp512 / pp1024 / pp2048` | — | **`2,362.40 / 2,735.69 / 2,695.42 t/s`** | Clean |
| `canon5 d0` greedy / sampled | `142.46 / 139.61 t/s` | **`148.34 / 143.99 t/s`** | Per-prompt peak `149.80 t/s` (`31,283.3 MiB`) |
| `Step 1B 16K` (`n=20`, `rb=8192`) | `19/20` (Gate 3) / `20/20` | `18/20` (Gate 3) / **`20/20`** (Sanity Gate `rb8192`) | `0` trunc, `32,105.1 MiB` |
| `spb40` (`n=40`, `c=2`, `rb=8192`) | `39/40` | **`39/40`** (`20/20` plan, `19/20` hefix) | `0` trunc, `103.12 t/s`, `203.87 s`, `32,170.2 MiB` |
| `qwen4_q10` (`n=10`) | `10/10` | **`10/10`** | `146.77 t/s`, `22.91 s` |
| `hermes` prompt-cache retention | `aux_retained=True` | **`aux_retained=True`** (`15127`) | `cold_5.6k=2,866.6 ms`, `a_warm=83.5 ms`, `32,199.1 MiB` |
| `itl` concurrent prefill/decode (`4/4`) | `4/4 PASS` | **`4/4 PASS`** | `p50=6.7 ms`, `p99=78.3 ms` (`32K`), `s0_tg=93.52 t/s`, `32,200.2 MiB` |
| `Qualify10` @ `1024` / @ `4096` | `8/10` / `10/10` | **`8/10` / `10/10`** | `mean_tg=146.58 t/s`, `31,286.4 MiB`, `0.0` swap |

### 2.4 Gate 4 — 60-Minute Guarded Soak (`runs/phase18/gate4/gate4_soak.json`)
- **Duration:** `3,604.8 s` (`2,191` mixed greedy + sampled requests, **`0` errors**, `aborted=false`).
- **Memory & thermals:** Flat **`32,092.3 MiB`** peak VRAM (`+207.7 MiB` headroom `< 32,300 MiB`), `0.88 GiB` RSS, **`0.0 MiB` `VmSwap`**, `0.0 MiB` sys swap delta, `57.1 MiB` idle after exit; max hwmon `edge 64.0°C / junction 86.0°C / mem 84.0°C / PPT 300.0 W`.
- **Sustained speed & stability:** `probe_mergesort` first 10 min **`148.63 t/s`** → last 10 min **`148.53 t/s`** (**`-0.067%` drift**); `code_lookup` `147.65 t/s`, `sampled_reason_11a` `144.57 t/s`.

### 2.5 Release Freeze & Patch Replay Verification (`runs/phase18/opt16_freeze_manifest.json`)
- **Commit before final build:** `a0898333493ad37a10fbcd57378cc9b6619b7fff` (`version: 1.2.0-dev (build 13706, commit a08983334)` — clean, no `-dirty`).
- **Frozen binaries:** `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt16-rc1/bin/` (`28` files, `ldd`-clean with zero refs to `build-vk` or `.venv-build`, verified functional after cleanup).
- **Patch export:** `patches/opt16/` (`68` patches off `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`), replayed via clean `git am --3way` into a fresh clone off `cbe12fcef` → exact tree-SHA match **`4d95b5379b8181f43417b96e9a1fa69a1b72bc55`**.
- **Cleanup & preservation verified on DISIRI:** `llama.cpp/`, `build-vk/`, `.venv-build/`, `/tmp/p18_*`, `/tmp/p17_*` deleted (`temp_dirs_present=0`); `builds/mistral5-nano-opt15-rc1/`, `/home/<user>/Models/mistral5-nano/`, `/home/<user>/.config/llama-swap/config.yaml` (+ `.bak-opt15-multi-20261225`), and `Qwen4_35B_A3B Optimization/` (`0` files modified) all untouched; `card1` idle `57 MiB`; `:8000` `llama-swap` undisturbed.

---

## 3. Track 18B — Production `--reasoning-budget` Sweep (`runs/phase18/track18b/`)

Executed serially on `:18080` against certified `builds/mistral5-nano-opt16-rc1/bin/llama-server` with exact production `2×64K` `d=0` flags (`-b 1024 -ub 1024`, `--reasoning-budget-message "Thinking budget reached. Provide the final answer now."`, `temp=0.6`, `top_p=0.95`, `top_k=20`, deterministic per-problem seeds, `concurrency=2`) using read-only Qwen4 datasets & graders (`sys.dont_write_bytecode = True`).

### 3.1 Full 5-Tier Hard-Eval Pareto Curve (`AIME 2025 n=30` + `LiveCodeBench v6 n=60` = `90` problems)

| Arm (`rb` / `max_tokens`) | Overall (`n=90`) | AIME 2025 (`n=30`) | LCB Easy / Med / Hard (`n=60`) | Budget Hits (`fails`) | Trunc | Think Tokens (`mean / p50 / p90 / p99`) | Answer Tokens (`mean / p50 / p99`) | Wall-Clock (`mean / p50 / p95 / p99 / max`) | `LCB Easy` `p50` | Total TTS (`c=2`) | Peak VRAM / `VmSwap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rb4096`** (`4096 / 12288`) | `75/90` (`83.33%`) | `25/30` (`83.33%`) | `20/20` / `18/20` / `12/20` (`50/60`) | `51` (`14`) | `0` | `2,811 / 4,107 / 4,107 / 4,107` | `346 / 289 / 1,253` | `32.5 / 43.6 / 51.4 / 54.3 / 59.7 s` | `5.51 s` | `1,472.8 s` | `32,316.1* / 0.0 MiB` |
| **`rb8192`** (`8192 / 16384`, *live*) | `80/90` (`88.89%`) | `28/30` (`93.33%`) | `20/20` / `20/20` / `12/20` (`52/60`) | `35` (`10`) | `0` | `4,675 / 5,335 / 8,203 / 8,203` | `344 / 294 / 1,348` | `50.8 / 55.9 / 92.4 / 96.8 / 108.9 s` | `5.82 s` | `2,318.7 s` | `32,351.1* / 0.0 MiB` |
| **`rb12288`** (`12288 / 16384`) | `82/90` (`91.11%`) | `27/30` (`90.00%`) | `20/20` / `20/20` / `15/20` (`55/60`) | `27` (`7`) | `0` | `5,929 / 4,693 / 12,299 / 12,299` | `338 / 305 / 1,348` | `63.2 / 52.0 / 132.6 / 141.4 / 150.5 s` | `5.53 s` | `~2,845.5 s`† | `32,166.9 / 0.0 MiB` |
| **`rb16384`** (`16384 / 24576`, **WINNER**) | **`86/90` (`95.56%`)** | **`28/30` (`93.33%`)** | **`20/20` / `20/20` / `18/20` (`58/60`)** | **`19` (`4`)** | **`0`** | **`6,675 / 4,821 / 16,395 / 16,395`** | **`320 / 293 / 963`** | **`71.0 / 52.1 / 173.6 / 176.7 / 179.6 s`** | **`5.37 s`** | **`3,211.7 s`** | **`32,198.5 / 0.0 MiB`** |
| **`rb20480`** (`20480 / 28672`, *cond.*) | `86/90` (`95.56%`) | `29/30` (`96.67%`) | `20/20` / `19/20` / `18/20` (`57/60`) | `15` (`2`) | `0` | `7,508 / 4,452 / 20,491 / 20,491` | `321 / 286 / 832` | `79.1 / 47.1 / 214.3 / 218.5 / 223.4 s` | `4.80 s` | `3,610.6 s` | `32,168.5 / 0.0 MiB` |

*\*Note on VRAM during `rb8192` (`32,351.1 MiB`) and `rb4096` (`32,316.1 MiB`): card1 sysfs `mem_info_vram_used` includes transient Wayland/desktop compositor allocations on DISIRI; the far heavier unbroken `rb16384` (`max=24576`, `3,212 s`), `rb20480` (`max=28672`, `3,611 s`), and `rb16384` Sanity Gate runs all stayed strictly `< 32,250 MiB` (`32,198.5`, `32,168.5`, and `32,248.6 MiB`) with `0.0 MiB` per-process `VmSwap` and `57.1 MiB` idle after exit.*  
*†`rb12288` resumed from problem `44/90` after one transient HTTP disconnect (`sum_wall_s / 2 = 2,845.5 s`, resumed chunk `1,870.4 s` + initial chunk `~995 s`).*

### 3.2 Paired McNemar Analysis (`reasoning_budget_summary.json`)
| Comparison | Overall (`n=90`) | `AIME 2025` (`n=30`) | `LCB v6` (`n=60`) | `LCB Hard` (`n=20`) |
| :--- | :---: | :---: | :---: | :---: |
| **`rb16384` vs live `rb8192`** | **`+6` (`+6.67 pp`), `7-1`, `p = 0.0703`** | `+0` (`1-1`, `p = 1.0`) | **`+6` (`+10.0 pp`), `6-0`, `p = 0.0313`** | **`+6` (`+30.0 pp`), `6-0`, `p = 0.0313`** |
| **`rb16384` vs `rb12288`** | **`+4` (`+4.44 pp`), `5-1`, `p = 0.2188`** | `+1` (`2-1`, `p = 1.0`) | `+3` (`3-0`, `p = 0.2500`) | `+3` (`3-0`, `p = 0.2500`) |
| `rb12288` vs live `rb8192` | `+2` (`+2.22 pp`), `4-2`, `p = 0.6875` | `-1` (`0-1`, `p = 1.0`) | `+3` (`4-1`, `p = 0.3750`) | `+3` (`4-1`, `p = 0.3750`) |
| `rb20480` vs `rb16384` | **`+0` (`0.00 pp`)** — saturated | `+1` (`29/30` vs `28/30`) | `-1` (`57/60` vs `58/60`) | `+0` (`18/20` vs `18/20`) |
| `rb4096` vs live `rb8192` | `-5` (`-5.56 pp`), `1-6`, `p = 0.1250` | `-3` (`25/30` vs `28/30`) | `-2` (`50/60` vs `52/60`) | `+0` (`12/20` vs `12/20`) |

### 3.3 Agentic / Interactive Coding Sanity Gate (`runs/phase18/track18b/sanity_gate/sanity_gate_summary.json`)
| Suite | Live `rb=8192` (`max=16384`) | Candidate `rb=16384` (`max=24576`) | Hard-Constraint Check |
| :--- | :---: | :---: | :--- |
| **`Step 1B 16K`** (`n=20`) | `20/20`, `0` trunc, `p50=37.42 s`, `mean=34.42 s` | **`19/20`, `0` trunc, `p50=33.37 s` (`-10.8%`)** | **PASS** (`0` trunc, `p50 <= +10%`) |
| **`spb40`** (`n=40`, `c=2`) | `39/40` (`20/20` + `19/20`), `0` trunc, `p50=7.18 s`, `wall=174.41 s` | **`39/40` (`20/20` + `19/20`), `0` trunc, `p50=6.97 s` (`-2.9%`), `wall=170.43 s`** | **PASS** (exact match, faster `p50`) |
| **`Qualify10 @ 4096`** (`n=10`) | `10/10`, `0` trunc, `p50=3.62 s`, `mean=4.15 s` | **`10/10`, `0` trunc, `p50=3.63 s` (`+0.3%`), `mean=4.16 s`** | **PASS** (`10/10`, `0` trunc) |
| **`LCB Easy`** (`n=20`) | `20/20`, `p50=5.82 s` | **`20/20`, `p50=5.37 s` (`-7.7%`)** | **PASS** (`<= +10%`) |
| **VRAM / `VmSwap` / Idle** | `32,179.7 MiB` / `0.0 MiB` / `57.1 MiB` | **`32,248.6 MiB` / `0.0 MiB` / `57.1 MiB`** | **PASS** (`< 32,300`, `0.0` swap) |

### 3.4 Decision Rule Audit — Why `--reasoning-budget 16384` Wins Unanimously
1. **`0` truncations** across all `90` hard-eval problems + `70` sanity-gate tasks (`160/160` clean completions).
2. **`p99 = 176.71 s < 240 s`** (`+63.3 s` headroom below the `240 s` bar; **`max = 179.56 s`**, `+120.4 s` headroom below live LiteLLM `timeout: 300 s`), and `16,384 + 8,192 = 24,576` matches live LiteLLM `max_tokens: 24576` exactly.
3. **Routine latency delta `<= +10%`:** `LCB Easy p50` **`-7.7%`**, `Step 1B 16K p50` **`-10.8%`**, `spb40 p50` **`-2.9%`**.
4. **Accuracy step-up `>= +2` problems:** `rb=16384` adds **`+4` problems** over `rb=12288` (`82/90 → 86/90`) and **`+6` problems** over live `rb=8192` (`80/90 → 86/90`, `LCB Hard 12/20 → 18/20`, `p = 0.0313`), while `rb=20480` adds `+0` (`86/90 → 86/90`).

---

## 4. Proposed Production Configuration Diff (**UNAPPLIED — Awaiting Sign-Off**)

### 4.1 DISIRI `/home/<user>/.config/llama-swap/config.yaml` *(PROPOSED, UNAPPLIED)*
Upgrades `mistral5-nano-max` from `opt15-rc1` → certified `opt16-rc1` (`+4.02%` warm decode speedup) and raises `--reasoning-budget 8192` → `--reasoning-budget 16384` (`+6` problems on AIME25+LCBv6, `LCB Hard 60% → 90%`, `0` truncations, `p99 = 176.7 s`), while keeping `mistral5_nano_opt15_iq2s_2x64k` as a backward-compatible alias and leaving `builds/mistral5-nano-opt15-rc1/` intact for instant rollback:

```diff
--- /home/<user>/.config/llama-swap/config.yaml (live, UNMODIFIED)
+++ /home/<user>/.config/llama-swap/config.yaml (proposed)
@@ -6,7 +6,8 @@
   mistral5-nano-max:
     ttl: 600
     aliases:
+    - mistral5_nano_opt16_iq2s_2x64k
     - mistral5_nano_opt15_iq2s_2x64k
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf --alias mistral5-nano-max --device Vulkan1 --split-mode none -ngl 999 --fit off -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 8192 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt16-rc1/bin
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt16-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf --alias mistral5-nano-max --device Vulkan1 --split-mode none -ngl 999 --fit off -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 16384 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
```

### 4.2 GYLF `/home/<user>/stack/litellm/config.yaml` — **NO CHANGE NEEDED**
Live `disiri-coder` and `disiri-reviewer-heavy` entries already configure `max_tokens: 24576` and `timeout: 300` (with router `timeout: 360`), which provide `8,192` tokens of answer headroom above `--reasoning-budget 16384` (observed `p99` answer length `963` tokens, max `1,136`) and `+120.4 s` wall-clock timeout margin above the observed `max` single-request latency (`179.56 s`).
