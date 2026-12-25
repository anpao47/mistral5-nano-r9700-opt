# Phase 16 Certification Report — `mistral5-nano-opt15-rc1` & `GSQ-RCO-IQ2_S-TrimR1-WabQ8`

**Date:** 2026-12-25  
**Target host:** DISIRI (`AMD Radeon AI PRO R9700`, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6)  
**`llama.cpp` branch / commit:** `mistral5-nano-opt15` @ `e7258b480e3a59ff51a9f3f305d2d97b4c04cf63` (**64 patches** off upstream `cbe12fcef`, exact tree SHA `4fbae0b5b8e97d2b591959ac7a9214cba3f27926`; 61 from `opt14` + `16D-1`, `16D-2`, `16D-3`)  
**Previous release (live, untouched):** `mistral5-nano-opt14-rc1` (`3ef90f100`, 61 patches)  
**Frozen staged binaries:** `builds/mistral5-nano-opt15-rc1/bin/` (`28` files; note `build-info.cpp` string prints `version: 1.2.0-dev (build 170, commit 8e8b4d770)` because `16D-3` was compiled and verified immediately before committing `e7258b480` — exact source & tree match `e7258b480`)  
**Certified winner model:** `/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf` (`31.400 GiB` file, `30,599.4 MiB` GPU weights, `1,536.0 MiB` CPU `token_embd`, `1,048` tensors, `0 IQ1_S`)  
**Live config modified:** `false` (`config.yaml` mtime `2026-12-23 14:56:36`, SHA-256 `9ceb6ad03d25da31b3e70e13e8325d5ef334aee53993077a57bd27cce1e2356f`; **PROPOSED, UNAPPLIED** diff below)  
**External `llama.cpp` pushes / PRs:** `0 / 0`

---

## Executive Summary

Phase 16 achieved the primary goal (**maximum accuracy at `2×64K`** under `< 32,300 MiB` VRAM, `0.0 MiB` swap) via two breakthroughs:
1. **Eliminated `--load-mode none` Vulkan async upload `+2.67 GiB` transient VRAM spike (`16D-1`, `17ce7997b`):** `llama-model-loader.cpp` skipped `upload_backend` on Vulkan (where 1 MiB async chunk uploads accumulated ~28K command buffers on RADV until load finished), cutting peak VRAM by `-1,290.3 MiB` on `BF16NoIQ1S` (`2×64K d=0 -b 1024`: `30,151.9 → 28,859.1 MiB`, `spike = 0.0 MiB`; `2×64K d=2`: `31,720.2 → 31,274.8 MiB`) with `0.75 GiB` RSS and `0.0` swap.
2. **Unlocked ISTA-DASLab `GSQ-RCO-IQ2_S` at `2×64K d=0` + `opt15` Vulkan kernels (`16D-2`, `16D-3`):**
   - **WikiText-2 PPL** dropped from `7.3552 ± 0.2383` (`BF16NoIQ1S`) to **`6.5940 ± 0.2081`** (**`-0.7612` / `-10.35%`**) on **`IQ2_S-TrimR1-WabQ8`** (unmodified `IQ2_S-WabQ8`: `6.5793 ± 0.2073`).
   - **`opt15` decode speed** (`IQ2_S-TrimR1-WabQ8`, `d=0`) jumped to **`142.67 t/s` greedy / `138.46 t/s` sampled** on `canon5` (`+9.9%` / `+5.8%` vs `opt14-rc1` `129.64 / 130.81 t/s`, and **`+5.58 / +5.58..+6.19 t/s` faster than `BF16NoIQ1S d=0`** `137.09 / 132.27–132.88 t/s`).
   - **60-minute Gate 4 soak** ran `2,286` requests with **`0` errors**, **flat `32,084.1 MiB` VRAM** (`+215.9 MiB` headroom), **`0.0 MiB` `VmSwap`**, **`0.0 MiB` system swap delta**, and **`-0.014%` throughput drift** (`142.95 → 142.93 t/s`).

---

## 1. Track 16A — Remote Header Audit & `d=0` vs `d=2` VRAM Probe

- **Remote headers (`runs/phase16/gsq_rco_manifest.json`):** All 4 donors have `1,048` tensors, `data_start = 19,246,784`, CPU `token_embd = 1,536.0 MiB`:
  - `IQ2_S`: `30,919.9 MiB` | `iq2s_trim_r1`: `30,607.9 MiB` (`-312.0`) | `iq2s_trim_r2`: `30,319.9 MiB` (`-600.0`) | `iq2s_trim_r3`: `29,959.9 MiB` (`-960.0`)
  - `IQ2_XS`: `28,091.7 MiB` | `iq2xs_plus`: `28,247.7 MiB` (`+156.0`)
  - `IQ3_XXS`: `33,740.4 MiB` | `IQ2_XXS`: `25,283.3 MiB`
- **`mtp-diff` (`runs/phase16/mtp_header_diff.json`):** All 29 tensors match semantically in byte size and type (remote omits trailing `1` dims) except `blk.40.indexer.proj.weight` (`BF16` `24,576` B local vs `F32` `49,152` B remote), identical to Phase 15A-1. Remote `MTP_MXFP4` download skipped.
- **Root cause of `--load-mode none` `load_tensors` spike (`d0_vram_probe.json` vs `d0_vram_probe_mmap.json` vs `d0_vram_probe_check_tensors.json`):**
  - Under `opt14-rc1` `--load-mode none`, `2×64K d=0` peaked at `27,544.8 MiB` (`stock`, `oh=2,474.8`) and `30,167.5 MiB` (`promoted`, `oh=2,721.5`) due to transient `upload_backend` staging (~`+1,308..1,494 MiB` above steady state).
  - Exact `2×64K d=0` steady-state overhead (`excl_embd`, incl. `~113 MiB` `Q5_K` `LMHEAD_SCREEN` shadow) verified identical to `0.0 MiB` across `stock` and `promoted`: **`1,413.1 MiB` (`-b 1024`)** and **`1,173.1 MiB` (`-b 512`)**.
  - Without `Q5_K` `LMHEAD_SCREEN`, `GSQ-RCO-IQ2_S-WabQ8` measured exact `oh_excl_embd = 1,307.9 MiB` (`-b 1024`) and `1,067.9 MiB` (`-b 512`).
  - Passing `--check-tensors` returned `nullptr` for `upload_backend` in `llama-model-loader.cpp:1786`, eliminating the spike cleanly (`promoted 2×64K d=0 -b 1024`: `28,859.1 MiB`, `spike=0.0`, `rss=0.75 GiB`; `d=2`: `31,274.8 MiB`, `-445.4 MiB` vs `31,720.2 MiB`), motivating patch `16D-1`.

---

## 2. Tracks 16B & 16C — GSQ-RCO `IQ2_S` Evaluation (`opt14-rc1` Baseline)

Built strictly additively under `/home/<user>/Models/mistral5-nano/gsq-rco/`:
- **`IQ2_S-WabQ8`** (`30,911.4 MiB` GPU weights, `64` `ssm_alpha/beta` BF16→Q8_0, `verify` PASS: `1,048` tensors, `0 IQ1_S`, `4/4` SHA-256 exact).
- **`IQ2_S-TrimR1-WabQ8`** (`30,599.4 MiB` GPU weights, `-312.0 MiB` trimming the 3 non-monotonic RCO anomalies: `blk.25.up → IQ2_S`, `blk.36.up → IQ3_XXS`, `blk.12.down → IQ3_XXS`; `verify` PASS: `1,048` tensors, `0 IQ1_S`, `4/4` SHA-256 exact).

| Metric | `BF16NoIQ1S` (`opt14-rc1`, live `d=2` / `d=0`) | `IQ2_S` (raw) | `IQ2_S-WabQ8` (`opt14`, `-b 1024`) | **`IQ2_S-TrimR1-WabQ8` (`opt15`, `-b 1024`)** |
| :--- | :---: | :---: | :---: | :---: |
| **WikiText-2 PPL** (`-c 512 --chunks 25`) | `7.3552 ± 0.2383` | `6.5767 ± 0.2072` | `6.5793 ± 0.2073` (`+0.0026`) | **`6.5940 ± 0.2081`** (**`-0.7612` vs `BF16NoIQ1S`**) |
| **`llama-bench d0_tg128`** (`r=5`) | `124.70` (`d=0`) | `131.32` | `132.81` (`WabQ8 +1.49`) | **`133.29 t/s`** (`+6.9%` vs `BF16NoIQ1S`) |
| **`llama-bench d8192_tg128`** (`r=5`) | `119.23` (`d=0`) | — | `126.60` | **`127.29 t/s`** (`+6.8%` vs `BF16NoIQ1S`) |
| **`llama-bench d0_pp1024 / pp2048`** | `2,987.94 / —` | — | `2,933.50 / 2,957.13` | **`2,941.47 / 2,969.27 t/s`** |
| **`llama-bench d8192_pp1024`** | `2,730.96` | — | `2,721.70` | **`2,732.70 t/s`** |
| **`canon5 d0` greedy / sampled** | `137.09 / 132.27–132.88` (`d=2`: `194.32 / 181.20`) | — | `129.64 / 130.81` | **`142.67 / 138.46 t/s`** (`agg 142.88 / 138.60`) |
| **`Step 1B 16K`** (`20` hard coding) | `20/20` (`182.22`, `trunc=0`) | — | `20/20` (`130.68`, `trunc=0`) | **`19/20`** (`med 6/6, hard 5/6, hefix 8/8`, `trunc=0`, `140.02 t/s`) |
| **`spb40`** (`rb8192, c=2`) | `40/40` (`113.38`, `trunc=0`) | — | `39/40` (`93.62`, `trunc=0`) | **`39/40`** (`planner 20/20, hefix 19/20`, `trunc=0`, `99.80 t/s`) |
| **`qwen4_q10`** | `10/10` (`193.96 / 188.50 agg`) | — | `10/10` (`131.91 / 132.36 agg`) | **`10/10`** (`141.39 / 141.92 agg`) |
| **`hermes`** (`cold_5.6k` / `a_warm`) | `3,552.43 ms` (`opt13`) | — | `2,871.59 / 97.50 ms` | **`2,868.79 / 87.39 ms`** (`sys_mut 7168/7500`, `aux_retained=True`) |
| **`itl` `idle_32k`** (`pp / ttft / tg`) | `ttft=13.101s` (`opt13`) | — | `2,463 / 10.94s / 120.68` | **`2,465.7 / 10.93s / 128.30`** |
| **`itl` `conc_32k`** (`p50 / p99 / s0_tg`) | `11.63 / 82.20 / —` (`opt13`) | — | `7.5 / 78.9 / 87.26` | **`7.0 / 78.5 / 91.16`** (`dual_32k 24.24s`) |
| **`Qualify10 @ 1024` / `@ 4096`** | `8/10` (`t09 PASS @ 4096`) | — | `8/10` (`10/10 @ 4096`) | **`8/10`** (`141.04 t/s`; **`10/10 @ 4096`**, `t05` & `t07` PASS) |
| **Session Peak VRAM (`2×64K d=0`)** | `31,720.2` (`d=2` live) | — | `32,390.2` *(+90.2 over)* | **`32,199.2 MiB`** (`+100.8 MiB` headroom, `0.0` swap) |

*Regime B (`iq2xs_plus` with MTP) was skipped because `IQ2_XS` drops `-10.1` TB 2.1 / `-8.0` DeepSWE 1.1 relative to `IQ2_S`, while `opt15` + `IQ2_S-TrimR1-WabQ8` delivers both maximum accuracy (`-0.76` PPL) and `142.67 t/s` greedy decode.*

---

## 3. Track 16D — `mistral5-nano-opt15` Commits (Off `3ef90f100`)

1. **`17ce7997b` (`16D-1`) — `llama-model-loader`: skip Vulkan async `upload_backend` under `--load-mode none`**
   - Kill switch: `GGML_VK_ENABLE_ASYNC_UPLOAD=1` (restores old async behavior).
   - Verified on `BF16NoIQ1S` `2×64K d=0 -b 1024`: ON = `28,859.1 MiB` (`spike=0.0`, `rss=0.75G`, `swap_d=0.0`) vs OFF = `30,151.9 MiB` (`spike=1,290.3 MiB`).
2. **`8e8b4d770` (`16D-2`) — `ggml-vulkan`: extend `LMHEAD_SCREEN_ARGMAX` & `TOPK` to `IQ4_XS`**
   - Added `lmhead_screen_{pack,refine,refine_rows}_iq4_xs.comp` (zero LDS in pack, `init_iq_shmem` + `iq4nl_to_i8x8` + `dotPacked4x8EXT` in refine).
   - Kill switch: `GGML_VK_DISABLE_LMHEAD_SCREEN_IQ4_XS=1`.
   - Verified (`runs/phase16/track16d/16d2_verify.json`): TBO `MUL_MAT` `3,698/3,698` PASS ON/OFF; `canon5` greedy `133.32 → 141.90 t/s` (**`+6.44%`, `5/5` bit-exact SHA-256 parity**, `+110.6 MiB` shadow); sampled `130.80 → 137.44 t/s` (**`+5.08%`**).
3. **`e7258b480` (`16D-3`) — `ggml-vulkan`: Wave64 `ROWS=4` zero-LDS `IQ3_S`/`IQ3_XXS` `MOE_DOWN_SUM`**
   - Direct L1-cached `iq_grid[IQ3*_GRID_OFFSET/4u + ...]` (no LDS copy, skips `init_iq_shmem` when `IQ_UNROLL != 0u`), Wave64 (`SG=64`) matching `rows_dot_generic` multiply order.
   - Kill switch: `GGML_VK_DISABLE_MOE_DOWN_IQ3=1` (verified true fallback to `rows_dot_generic`).
   - Verified (`runs/phase16/track16d/16d3_verify.json`): TBO `MUL_MAT_ID` `1,780/1,780` PASS ON/OFF; `PERF_LOGGER` `iq3_s` **`61.84 → 43.68 us` (-29.4%)**, `iq3_xxs` **`246.40 → 164.00 us` (-33.4%)**, total **`-107.4 us/step`**; warm ABBA `llama-bench d0_tg128` `132.86 → 133.47 t/s` (`+0.46%`); warm ABBA `canon5` greedy `141.64 → 142.43 t/s` (`+0.55%`, **`5/5` bit-exact SHA-256 parity**).

### `opt15` Stress VRAM Comparison (`runs/phase16/track16d/vram_stress_compare.json`)
| Config | Load | `warmup` | `peak_vram` (post-ITL) | Headroom `< 32,300` | `rss` | `idle_32k` `pp/ttft/tg` | `dual_32k` | PPL |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| **`IQ2_S-TrimR1-WabQ8` (`-b 1024`)** *(Winner)* | `21.02s` | `32,030.5` | **`32,190.6 MiB`** | **`+109.4 MiB`** | `0.87G` | **`2,406 / 11.26s / 121.11`** | **`24.66s`** | `6.5940` |
| `IQ2_S-WabQ8` unmod (`-b 512`) | `19.09s` | `32,102.4` | `32,244.0 MiB` | `+56.0 MiB` | `0.87G` | `2,086 / 12.97s / 121.01` | `28.58s` | `6.5793` |

---

## 4. Track 16E — Certification Gates 1–4 (`mistral5-nano-opt15-rc1`)

| Gate | Result | Exact Measurements |
| :--- | :---: | :--- |
| **Gate 1 — VRAM & `VmSwap`** (`runs/phase16/gate1/gate1_vram.json`) | **PASS (`5/5`)** | `iq2s_trim_r1_2x64k_d0` `32,030.5 MiB` · `promoted_2x64k_d2` `31,274.8 MiB` (`-445.4` vs `opt14`) · `stock_2x64k_d2` `28,897.5 MiB` · `stock_1x256k_d2` `30,855.2 MiB` · `vision_1x64k_d0` `30,135.6 MiB`. All: `proc_vmswap=0.0`, `sys_swap_d=0.0`, `idle=57.1 MiB`. |
| **Gate 2 — TBO + Kill Switches + `BF16NoIQ1S` MTP** (`runs/phase16/gate2/gate2_ops.json`) | **PASS** | Full `test-backend-ops -b Vulkan1`: **`28,574/28,574` (`3/3` backends)**. `9/9` targeted kill switches PASS (`disable_lmhead_screen_iq4_xs` `3,698/3,698`, `disable_moe_down_iq3` `1,780/1,780`, plus 7 inherited switches). `BF16NoIQ1S` `canon5 d2` greedy: **`195.47 t/s`** (**`+0.59%`** vs `opt14-rc1` `194.32`, `acc=0.6750`, `0.0` swap). |
| **Gate 3 — Quality & Speed Suite** (`runs/phase16/gate3/`) | **PASS** | PPL **`6.5940 ± 0.2081`** · `Step 1B 16K` `19/20` (`140.02 t/s`, `trunc=0`) · `spb40` `39/40` (`99.80 t/s`, `trunc=0`) · `qwen4_q10` `10/10` (`141.39 t/s`) · `Qualify10` `8/10 @ 1024` / **`10/10 @ 4096`** · `hermes` & `itl` PASS · max session VRAM **`32,199.2 MiB`** (`0.0` swap). |
| **Gate 4 — 60-min Guarded Soak** (`runs/phase16/gate4/gate4_soak.json`) | **PASS** | `3,605.4s`, **`2,286` req, `0` err**, `aborted=false`, flat **`32,084.1 MiB`** VRAM (`+215.9` headroom), `rss=0.87G`, **`proc_vmswap=0.0`, `sys_swap_d=0.0`**, `idle=57.1 MiB`, `hwmon` max `edge 65°C / junction 87°C / mem 84°C / 300.0 W`, drift **`-0.014%`** (`142.95 → 142.93 t/s`). |

---

## 5. Cleanup & Preservation Verification
- **Removed temp files on DISIRI:** `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf`, `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-WabQ8.gguf`, `slices_none/`, `slices_iq2s_trim_r1/`, and `/tmp/{p16_*,diag*,16d*,s6_*}`. Disk free: `257G` (`41%` used).
- **Kept intact:** `/home/<user>/Models/mistral5-nano/{ud-iq2-xxs,mxfp4,custom-ud-iq2-plus,mmproj}/`, `builds/mistral5-nano-opt14-rc1/` (`135` files), live `llama-swap` (`:8000`), and `/home/<user>/.config/llama-swap/config.yaml`.
- **New artifacts:** `builds/mistral5-nano-opt15-rc1/bin/` (`28` files), `patches/opt15/` (`64` patches), and `/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf` (`32G`).
- **`card1` final idle VRAM:** `57.1 MiB` (`59,912,192` bytes).

---

## 6. Proposed `llama-swap` `config.yaml` Diff (**UNAPPLIED**)

```diff
 models:
+  mistral5-nano-max:
+    ttl: 600
+    aliases:
+    - mistral5_nano_opt15_iq2s_2x64k
+    - max-accuracy
+    env:
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf --alias mistral5-nano-max --device Vulkan1 --split-mode none -ngl 999 --fit off -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 8192 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
   mistral5-nano-coder:
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin/llama-server ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin/llama-server ...
   mistral5-nano-256k:
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin/llama-server ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin/llama-server ...
   mistral5-nano-vision:
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin/llama-server ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin/llama-server ...
```
