# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) Optimization on DISIRI

Optimization, heterogeneous MoE serving, and certification campaign for running **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** on **DISIRI** (AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`), combining lessons learned from [`qwen4-35b-a3b-r9700-opt`](https://github.com/anpao47/qwen4-35b-a3b-r9700-opt) and [`DISIRI_strata_qwen3.8-flash-next`](https://github.com/anpao47/DISIRI_strata_qwen3.8-flash-next).

## Current Live Release — `mistral5-nano-opt15-rc1` (LIVE — Production)

* **Status:** **LIVE** on DISIRI (`fleet-inference.service` @ `http://<DISIRI_HOST>:8000`, `config.yaml.bak-opt15-multi-20261225` archived) and wired into GYLF LiteLLM (`disiri-coder`, `disiri-reviewer-heavy`) and Hermes (`coder`, `reviewer-heavy`).
* **`llama.cpp` branch / patches:** `mistral5-nano-opt15` @ `e7258b480e3a59ff51a9f3f305d2d97b4c04cf63` — **64 patches** off upstream `origin/master @ cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4` (`patches/opt15/`, exact tree SHA: `4fbae0b5b8e97d2b591959ac7a9214cba3f27926`, **25 kill switches**, `28,574/28,574` `test-backend-ops -b Vulkan1` PASS across `3/3` backends).
* **Live endpoint (`llama-swap`):**
  * **`mistral5-nano-max`** (alias `mistral5_nano_opt15_iq2s_2x64k`): **`GSQ-RCO-IQ2_S-TrimR1-WabQ8`** `2×64K`, `d=0`, `-b 1024 -ub 1024`, `--load-mode none --cache-ram 0`, `--prefill-itl-target-ms 80 --prefill-itl-min-chunk 32`, `--backend-sampling`, `--reasoning-budget 8192` (live verified: **`32,032.4 MiB` VRAM**, **`0.0 MiB` swap**, `142.67 t/s` greedy / `138.46 t/s` sampled `canon5 d0`, `129.9 t/s` end-to-end through LiteLLM proxy).
* **Reserve on DISIRI HDD (unserved):** `UD-IQ2_XXS` (`24.9 GiB`) + `mmproj-F16.gguf` (`3.1 GiB`) kept on disk for `mistral5-nano-vision` (`1×64K`, `30,135.6 MiB` Gate 1); exact stanza archived in `config.yaml.bak-opt15-multi-20261225`.
* **Docs:** [PHASE17_REPORT.md](handoff/PHASE17_REPORT.md) · [PHASE16_REPORT.md](handoff/PHASE16_REPORT.md) · [PHASE18_MMVQ_MMID_REASONING_BUDGET_HANDOFF.md](handoff/PHASE18_MMVQ_MMID_REASONING_BUDGET_HANDOFF.md) · [PHASE15_REPORT.md](handoff/PHASE15_REPORT.md)

### Certified Phase 16 & Phase 17 Results (`mistral5-nano-max` on `opt15-rc1` vs Retired `mistral5-nano-coder`)

| Benchmark | `mistral5-nano-coder` (`BF16NoIQ1S`, `2×64K d=2` MTP) | **`mistral5-nano-max` (`GSQ-RCO-IQ2_S-TrimR1-WabQ8`, `2×64K d=0`, LIVE)** | Delta / Verdict |
| :--- | :---: | :---: | :---: |
| **WikiText-2 PPL** (`-c 512 --chunks 25`) | `7.3552 ± 0.2383` | **`6.5940 ± 0.2081`** | **`-0.7612` (`-10.35%`)** |
| **Paired AIME 2025 (`n=30`, `rb=12288`)** | `27/30` (`90.00%`) | **`27/30` (`90.00%`)** | Tie (`p = 1.0`), `-6.7%` think tok |
| **Paired LiveCodeBench v6 (`n=60`, `rb=12288`)** | `53/60` (`88.33%`: `20/19/14`, `1` trunc) | **`53/60` (`88.33%`: `20/19/14`, `0` trunc)** | Tie (`p = 1.0`), **`-12.5%` think tok** |
| **Combined Hard Eval (`n=90`, `c=2`) TTS** | `2,998.4 s` (`6,449` mean / `6,039` med think) | **`2,889.4 s` (`5,774` mean / `4,101` med think)** | **`-109.0 s` (`-3.64%` faster)**, **`0` trunc** |
| `llama-bench` `d0` `pp1024 / tg128` (`d=0`) | `2,987.94 / 124.70 t/s` | **`2,941.47 / 133.29 t/s`** | **`+6.9%` `d0_tg128`** |
| `llama-bench` `d8192` `pp1024 / tg128` (`d=0`) | `2,730.96 / 119.23 t/s` | **`2,732.70 / 127.29 t/s`** | **`+6.8%` `d8192_tg128`** |
| `canon5` greedy / sampled (`c=1`) | `195.47` (`d=2`) / `137.09` (`d=0`) | **`142.67 g / 138.46 s`** (`d=0`, `opt15`) | **`+9.9%` g / `+5.8%` s vs `opt14`** |
| `Step 1B 16K` / `spb40` (`c=2`) / `qwen4_q10` | `20/20` · `40/40` · `10/10` | **`19/20` · `39/40` · `10/10`** (`0` trunc) | PASS (`99.80 t/s` `c=2`) |
| `Qualify10 @ 1024` / `@ 4096` | `8/10` (`t09 PASS @ 4096`) | **`8/10` / `10/10 @ 4096`** | PASS (`141.04 t/s`) |
| `hermes` (`cold_5.6k` / `a_warm`) | `3,552.43 ms` (`opt13`) | **`2,868.79 ms` / `87.39 ms`** | PASS (`aux_retained=True`) |
| `itl` `conc_32k` (`p50 / p99 / s0_tg`) | `11.63 / 82.20 ms` (`opt13`) | **`7.0 / 78.5 ms` / `91.16 t/s`** | PASS (`dual_32k 24.24 s`) |
| `test-backend-ops -b Vulkan1` | `28,574/28,574` | **`28,574/28,574` (`3/3`, `0` fail)** | PASS (`25` kill switches) |
| Gate 1 / Gate 3 Peak VRAM (`< 32,300`) | `31,274.8 / 31,446.4 MiB` | **`32,030.5 / 32,199.2 MiB`** | PASS (`0.0` swap, idle `57.1 MiB`) |
| Gate 4 60-min guarded soak | `2,761 req, 0 err` (`opt14`) | **`2,286 req, 0 err, 32,084.1 MiB, -0.014%`** | PASS (`0.0` swap, idle `57.1 MiB`) |

## Target Hardware (`DISIRI`)

| Component | Spec |
|---|---|
| **GPU** | AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` / `~31.45 GiB` usable GDDR6 @ `640 GB/s`, `64 MiB` Infinity Cache) |
| **Interconnect** | PCIe 5.0 x16 (`32.0 GT/s`, `~55.3 GB/s` pinned H2D) |
| **CPU** | AMD Ryzen 9 9950X (16c/32t Zen 5, AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3) |
| **System RAM** | `64 GiB` DDR5-6000 EXPO I (`59.2 GiB` usable, `74.7 GB/s` CPU read / `80.8 GB/s` dual-bus IMC) |

## Target Model (`mistralai/NemoChonk-Nano-95B-A7B-Preview`)

| Spec | Value |
|---|---|
| **Parameters** | `95.2B` total trunk / `5.95B` active per token (`4.19B` dense+head + `1.76B` routed) |
| **Layer Mix** | `32` Gated DeltaProduct (`r=3` Householder) + `8` MQA-1 (`n_kv_heads=1`) with DSA Lightning Indexer (`topk=2048`) |
| **FFN / MoE** | `28` Latent Shortcut MoE (`768 -> 4096`, `512` exps, `top-10` + `1` shared, 2-matrix Squared-ReLU clamp `16.0`, native `MXFP4`), `4` dense FFN, `8` no-FFN |
| **Vocabulary / Context** | `262,144` (`tekken-num3`) / `1,048,576` native |
| **KV + Indexer (`Q8_0`)** | `~340 MiB` @ 64K, `~1.36 GiB` @ 256K, `~5.31 GiB` @ 1M |
| **GDP State / slot** | `~54.2 MiB` (FP32 padded `128×128`) |
| **Deployed Quant** | **`GSQ-RCO-IQ2_S-TrimR1-WabQ8`** (`2×64K d=0`, live `mistral5-nano-max`; `UD-IQ2_XXS` + `mmproj-F16.gguf` retained in reserve for vision) |

## Key Optimizations & Kill Switches (`25/25`)

All kept Vulkan fusions and runtime optimizations live in the 64-patch `mistral5-nano-opt15` series (`patches/opt15/`), each guarded by a runtime kill switch:
* **Phase 16 (`opt15-rc1`):** Skip Vulkan async `upload_backend` under `--load-mode none` (`GGML_VK_ENABLE_ASYNC_UPLOAD=1`, eliminates `+1.3 GiB` transient load VRAM spike), extend `LMHEAD_SCREEN_ARGMAX` & `TOPK` to `IQ4_XS` (`GGML_VK_DISABLE_LMHEAD_SCREEN_IQ4_XS=1`, `+6.44%` greedy / `+5.08%` sampled), and Wave64 `ROWS=4` zero-LDS `IQ3_S`/`IQ3_XXS` `MOE_DOWN_SUM` (`GGML_VK_DISABLE_MOE_DOWN_IQ3=1`, `-29.4%` / `-33.4%`).
* **Phase 15 (`opt14-rc1`):** Token-first `MOE_DOWN_SUM` dispatch for `n>1` L2 reuse.
* **Phase 14 (`opt13-rc1`):** Unrolled/branch-hoisted Wave64 `GDN_WAB_FUSED` with `NO_SHMEM` & early anchor (`GGML_VK_DISABLE_GDN_WAB_FUSE=1`), non-in-place scratch-buffered batched `n>1` `LMHEAD_SCREEN_TOPK_SEL` (`GGML_VK_DISABLE_TOPK_SEL_BATCH=1`), and 512-expert Wave64 `subgroupMax/Min` 1-row/WG `TOPK_MOE` (`GGML_VK_DISABLE_TOPK_MOE_OPT=1`).
* **Phase 13 (`opt12-rc1`):** Wave64 bit-exact `GDN_WAB_FUSED` (`q8_0` `w_a`+`w_b`, FP32 for `n=1` & `Q8_1_x4` `dp4a` for `n>1`) and Wave64 `GDN_POST_EPILOGUE` (`CONT+MUL+RMS_NORM+MUL`) with O(1) planner use-counts (`GGML_VK_DISABLE_GDN_EPILOGUE_FUSE=1`), rebased onto `origin/master @ cbe12fcef`.
* **Phases 2–12 (`opt2`–`opt11-rc1`):** 1-bit coarse-to-fine `Q5_K` `lm_head` argmax & sampled top-k screening, Infinity-Cache 2-bit proxy draft head, `GDN_PAD_FUSED`, `GDN_REPLAY_STORE`, Wave32 `mmid_iq_w32` + `MOE_DOWN_SUM`, triple QKV & dual Q5_K decode matvecs, fused `HC_WRITE_MIX_READ_RMS_NORM` + `Q8_1_x4`, chunked BF16 coopmat1 GDN prefill, prefill `GDP_PREFILL_CONV_SILU` no-copy, `SCALE+TANH+SCALE+RELU+SQR` epilogue, fine-grained hazard tracking, DVM3, busy-aware ITL chunking, Hermes prefix anchor, GPU lossless grammar sampling, and `--load-mode none` fadvise.

## Upstream `llama.cpp` Status

* **Rebased base:** `origin/master @ cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`
* **Merged upstream (included in base):**
  * [`#35028`](https://github.com/ggml-org/llama.cpp/pull/35028) — `model : add Mistral NemoChonk Nano and Flash support`
  * [`#35052`](https://github.com/ggml-org/llama.cpp/pull/35052) — `model : support built-in MTP for NemoChonk`
  * [`#35206`](https://github.com/ggml-org/llama.cpp/pull/35206) — `models : enable NemoChonk recurrent rollback`
  * [`#35025`](https://github.com/ggml-org/llama.cpp/pull/35025) — GDP recurrent replay for fast MTP
  * [`#35102`](https://github.com/ggml-org/llama.cpp/pull/35102) — Vulkan `mul_mat` path for very small `K` (3-stream HC mixes; local cherry-pick deduplicated during Phase 13 rebase)
  * [`#27332`](https://github.com/ggml-org/llama.cpp/pull/27332) — Vulkan density gate for `MUL_MAT_VEC_ID` on non-coopmat2 devices
  * [`#35377`](https://github.com/ggml-org/llama.cpp/pull/35377) — Vulkan FP8 KV Flash Attention
  * [`#35448`](https://github.com/ggml-org/llama.cpp/pull/35448) / [`#35202`](https://github.com/ggml-org/llama.cpp/pull/35202) / [`#34419`](https://github.com/ggml-org/llama.cpp/pull/34419) / [`#35044`](https://github.com/ggml-org/llama.cpp/pull/35044) / [`#35486`](https://github.com/ggml-org/llama.cpp/pull/35486) — Vulkan view placement, copy sync, short-row `get_rows`, flip FA partial KV tiles, and ggml meta compute views
* **Tracked open:**
  * [`#35129`](https://github.com/ggml-org/llama.cpp/issues/35129) — R9700 ROCm HIP Flash Attention tile bug after `ubatch 64` (campaign runs on Mesa RADV `Vulkan1`)
  * [`#35176`](https://github.com/ggml-org/llama.cpp/pull/35176) — Pass `indexer_top_k` as `n_kv_max` for NemoChonk (carried as patch `0001`)

## Release Tags

`mistral5-nano-opt2-rc1` · `opt4-rc1` · `opt5-rc1` · `opt6-rc1` · `opt7-rc1` · `opt8-rc1` · `opt9-rc1` · `opt10-rc1` · `opt11-rc1` · `opt12-rc1` · `opt13-rc1` · `opt14-rc1` · **`opt15-rc1` (LIVE)**

## Next Up — Phase 18 (`mistral5-nano-opt16` & Reasoning-Budget Quality Track)

See [PHASE18_MMVQ_MMID_REASONING_BUDGET_HANDOFF.md](handoff/PHASE18_MMVQ_MMID_REASONING_BUDGET_HANDOFF.md):
* **Track 18A (Kernel track, `0` extra VRAM, `>= +2.0%` warm ABBA keep bar):**
  * **18A-1:** Unlock GPU concurrency across dense `Q8_1` MMVQ (`2,324.4 us`, `23.0%` serialized) via bit-exact multi-slot `ctx->prealloc_y` ring + optional selective `n==1` F32 policy (`IQ4_XS`/`Q8_0`), building on Phase 17's `+2.01 t/s` (`+1.41%`) `GGML_VK_DISABLE_MMVQ=1` finding.
  * **18A-2:** Zero-LDS Wave32 `MMID_IQ_W32_RELU_SQR` for `24/28` MoE UP layers (`1,324.7 us`, `13.1%`): remove the 8 KiB `iq2s_grid[1024]` LDS copy on `10` `IQ2_S` layers (`K=768, nb=3`) and add zero-LDS Wave32 `IQ3_XXS` (`12` layers) + `IQ3_S` (`2` layers).
  * **18A-3:** Tune exact `F32` MoE router (`m=512, k=3072`) and/or fuse router + `TOPK_MOE_SIGMOID_NORM_BIAS` (`613.9 us` critical path).
* **Track 18B *(Optional Quality Track)*:** Sweep production `--reasoning-budget` (`8192` live vs `12288` vs `16384`, optional `4096` / conditional `20480`) on AIME 2025 (`n=30`) + LiveCodeBench v6 (`n=60`) + `Step 1B 16K` / `spb40` / `Qualify10 @ 4096`, enforcing `0` truncations and `p99 < 240 s` (safe margin under LiteLLM `timeout: 300 s`).
* **Track 18C (Conditional certification):** Gates 1–4 on retained `mistral5-nano-max` + reserve `vision` profiles, `opt16-rc1` freeze/tag/cleanup if 18A wins, and `handoff/PHASE18_REPORT.md` with unapplied `llama-swap` / LiteLLM diffs.

## Directory Layout

* `patches/` — Rebased `llama.cpp` patch series (`patches/opt15/` = 64 patches off `cbe12fcef`)
* `profiles/` — `EPF1` expert routing profiles and `262K` DVM draft vocab shortlists
* `scripts/` — Build, launcher, verification, and Gate 1–4 certification scripts
* `tools/` — Profiling, packing, and verification utilities
* `harness/` — Reproducible evaluation, parity, and soak harnesses
* `runs/` — Recorded JSON benchmark outputs, steady-state profiles, gate summaries, and `MANIFEST.json`
* `handoff/` — Phase handoff packages and final certification reports
