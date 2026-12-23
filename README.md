# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) Optimization on DISIRI

Optimization, heterogeneous MoE serving, and certification campaign for running **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** on **DISIRI** (AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`), combining lessons learned from [`qwen4-35b-a3b-r9700-opt`](https://github.com/anpao47/qwen4-35b-a3b-r9700-opt) and [`DISIRI_strata_qwen3.8-flash-next`](https://github.com/anpao47/DISIRI_strata_qwen3.8-flash-next).

## Current Live Release — `mistral5-nano-opt12-rc1` (LIVE)

* **Status:** **LIVE** on DISIRI (`fleet-inference.service` @ `http://<DISIRI_HOST>:8000`, `config.yaml.bak-pre-opt12-rc1` intact)
* **`llama.cpp` branch / patches:** `mistral5-nano-opt12` @ `0da4e9859` — **57 patches** off upstream `origin/master @ cbe12fcef` (`patches/mistral5-nano-opt12/`, verified **57/57 clean `git am --3way` tree-SHA match**: `89ac47d5c9e6ade87e897aa65137a845f3cdd3c5`)
* **Fallback branch:** `mistral5-nano-opt11` @ `52722ff12` (off `3d945ca5d`)
* **Live endpoints (`llama-swap`):**
  * `mistral5-nano-coder` (alias `mistral5_nano_opt12_2x64k`, `deep-coder`): `BF16NoIQ1S` `2×64K`, `MXFP4` MTP `d=2`, DVM3, `--prefill-itl-target-ms 80 --prefill-itl-min-chunk 32` (`31,375.3 MiB` live VRAM, `0.0 MiB` swap)
  * `mistral5-nano-256k` (alias `mistral5_nano_opt12_1x256k`): `stock UD-IQ2_XXS` `1×256K`, `MXFP4` MTP `d=2`, DVM3 (`29,854.3 MiB` live VRAM, `0.0 MiB` swap)
* **Docs:** [PHASE13_REPORT.md](handoff/PHASE13_REPORT.md) · [MANIFEST.json](runs/phase13/MANIFEST.json) · [PHASE14_HANDOFF.md](handoff/phase14-wab-cache-f16-router-adaptive-d3-handoff/PHASE14_HANDOFF.md)

### Certified Phase 13 Results (`opt12-rc1` vs `opt11-rc1`)

| Benchmark | `opt11-rc1` (Phase 12) | `opt12-rc1` (Phase 13, LIVE) | Delta |
| :--- | :---: | :---: | :---: |
| `d0_greedy` steady-state | `10,506.99 us` | **`10,018.02 us`** | **`-4.65%`** |
| `d2_greedy` `target_verify(n=3)` | `15,319.10 us` | **`14,600.55 us`** | **`-4.69%`** |
| `d2_sampled` `target_verify(n=3)` | `15,799.59 us` | **`15,138.62 us`** | **`-4.18%`** |
| `llama-bench` `d0` `tg128` (stock / `BF16NoIQ1S`) | `122.91 / 122.17` | **`125.60 / 124.46`** | **`+2.19% / +1.87%`** |
| `llama-bench` `d0` `pp1124` (stock / `BF16NoIQ1S`) | `3,052.36 / 2,961.36` | **`3,052.16 / 2,991.11`** | **`-0.01% / +1.00%`** |
| `canon5 d2` greedy (stock / `BF16NoIQ1S`) | `183.07 / 190.90 t/s` | **`186.85 / 193.75 t/s`** (`acc 0.6590 / 0.6782`) | **`+2.06% / +1.49%`** |
| `canon5` sampled `d2` (stock / `BF16NoIQ1S`) | `172.01 / 177.45 t/s` | **`174.52 / 179.86 t/s`** (`acc 0.6217 / 0.6432`) | **`+1.46% / +1.36%`** |
| Gate 2b warm ABBA vs `opt11-rc1` (8 cells) | — | **`+0.83%` to `+2.03%`** | **`8/8` (`5/5` bit-exact, `0.0` swap)** |
| `code_edit_spec` (stock / `BF16NoIQ1S`) | `422.24 / 369.93 t/s` | **`422.44 / 370.48 t/s`** | **`12/12` SHA-256 bit-exact** |
| `stock_q10` / `qwen4_q10` | `10/10 (187.28)` / `10/10 (190.22)` | **`10/10 (190.66)` / `10/10 (192.72)`** | PASS (`+1.80% / +1.31%`) |
| `Step 1B 16K` | `20/20 (178.75, trunc=0)` | **`20/20 (181.56, trunc=0)`** | **`+1.57%`** |
| `spb40` (`rb8192, c=2`) | `39/40 (113.21, trunc=0)` | **`40/40 (113.25, trunc=0)`** | **first `40/40`** |
| `Qualify10 @ 1024` | `8/10 (187.52)` | **`8/10 (191.58)`** (`t09 PASS @ 4096`) | **`+2.17%`** |
| `test-backend-ops -b Vulkan1` | `28,382/28,382` | **`28,574/28,574` (`3/3`, `0` fail)** | PASS (`19/19` kill switches) |
| Gate 1 max required VRAM | `31,720.5 MiB / 0.0 swap` | **`31,720.2 MiB / 0.0 swap`** | PASS (`< 32,300 MiB`) |
| Gate 4 60-min soak | `2,711 req, 0 err, -0.224%` | **`2,749 req, 0 err, -0.216%, 31,488.3 MiB`** | PASS (`0.0` swap, idle `57.1 MiB`) |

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
| **Parameters** | `95.2B` total trunk (`+3.3B` MTP) / `5.95B` active per token (`4.19B` dense+head + `1.76B` routed) |
| **Layer Mix** | `32` Gated DeltaProduct (`r=3` Householder) + `8` MQA-1 (`n_kv_heads=1`) with DSA Lightning Indexer (`topk=2048`) |
| **FFN / MoE** | `28` Latent Shortcut MoE (`768 -> 4096`, `512` exps, `top-10` + `1` shared, 2-matrix Squared-ReLU clamp `16.0`, native `MXFP4`), `4` dense FFN, `8` no-FFN |
| **Vocabulary / Context** | `262,144` (`tekken-num3`) / `1,048,576` native |
| **KV + Indexer (`Q8_0`)** | `~340 MiB` @ 64K, `~1.36 GiB` @ 256K, `~5.31 GiB` @ 1M |
| **GDP State / slot** | `~54.2 MiB` (FP32 padded `128×128`) |
| **Deployed Quants** | `UD-IQ2_XXS` (`stock`, `1×256K`) and `UD-IQ2_XXS-BF16NoIQ1S` (`2×64K`, promoted coder model) |

## Key Optimizations & Kill Switches (`19/19`)

All kept Vulkan fusions and runtime optimizations live in the 57-patch `mistral5-nano-opt12` series, each guarded by a runtime kill switch:
* **Phase 13 (`opt12-rc1`):** Wave64 bit-exact `GDN_WAB_FUSED` (`q8_0` `w_a`+`w_b`, FP32 for `n=1` & `Q8_1_x4` `dp4a` for `n>1`, `GGML_VK_DISABLE_GDN_WAB_FUSE=1`) and Wave64 `GDN_POST_EPILOGUE` (`CONT+MUL+RMS_NORM+MUL`) with O(1) planner use-counts (`GGML_VK_DISABLE_GDN_EPILOGUE_FUSE=1`), rebased onto `origin/master @ cbe12fcef`.
* **Phase 12 (`opt11-rc1`):** `GDN_REPLAY_STORE` fusion (`GGML_VK_DISABLE_GDN_REPLAY_FUSE=1`), split draft `LMHEAD_SCREEN_TOPK` cap + `TOPK_SEL` opt (`GGML_VK_DISABLE_LMHEAD_SCREEN_TOPK_OPT=1`, `GGML_VK_LMHEAD_SCREEN_DRAFT_ROWS`), widened triple/dual QKV planner lookback.
* **Phases 2–11 (`opt2`–`opt10-rc1`):** 1-bit coarse-to-fine `Q5_K` `lm_head` argmax & sampled top-k screening, Infinity-Cache 2-bit proxy draft head, `GDN_PAD_FUSED`, Wave32 `mmid_iq_w32` + `MOE_DOWN_SUM`, triple QKV & dual Q5_K decode matvecs, fused `HC_WRITE_MIX_READ_RMS_NORM` + `Q8_1_x4`, chunked BF16 coopmat1 GDN prefill, prefill `GDP_PREFILL_CONV_SILU` no-copy, `SCALE+TANH+SCALE+RELU+SQR` epilogue, fine-grained hazard tracking, DVM3, busy-aware ITL chunking, Hermes prefix anchor, GPU lossless grammar sampling, and `--load-mode none` fadvise.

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

`mistral5-nano-opt2-rc1` · `opt4-rc1` · `opt5-rc1` · `opt6-rc1` · `opt7-rc1` · `opt8-rc1` · `opt9-rc1` · `opt10-rc1` · `opt11-rc1` · **`opt12-rc1` (LIVE)**

## Next Up — Phase 14 (`mistral5-nano-opt13`)

See [PHASE14_HANDOFF.md](handoff/phase14-wab-cache-f16-router-adaptive-d3-handoff/PHASE14_HANDOFF.md):
* **14A (bit-exact):** Fix `GDN_WAB_FUSED` `d2` `Q8_1` `prealloc_y` cache reuse/occupancy (`292 → ~120–150 us`), dual Q+K `RMS_NORM+SCALE` fusion, and scratch-buffered `LMHEAD_SCREEN_TOPK_SEL` batching.
* **14B (quality-gated new GGUF):** `F16` MoE router storage (`-88 MiB`, `~170–190 us`) + selective dense `q6_K/q5_K → q4_K/iq4_xs` & middle-layer `IQ2_S` audit (unlocking `BF16NoIQ1S 1×256K < 32,300 MiB`).
* **14C (speculative):** DVM3 `proxy → 262K_screen` policy audit + confidence-gated adaptive speculative depth `d=2 → d=3`.
* **14D/14E:** Upstream delta check/rebase (`cbe12fcef+`) + Gates 1–4 certification & `mistral5-nano-opt13-rc1` release.

## Directory Layout

* `patches/` — Rebased `llama.cpp` patch series (`patches/mistral5-nano-opt12/` = 57 patches off `cbe12fcef`)
* `profiles/` — `EPF1` expert routing profiles and `262K` DVM draft vocab shortlists
* `scripts/` — Build, launcher, verification, and Gate 1–4 certification scripts
* `tools/` — Profiling, packing, and verification utilities
* `harness/` — Reproducible evaluation, parity, and soak harnesses
* `runs/` — Recorded JSON benchmark outputs, steady-state profiles, gate summaries, and `MANIFEST.json`
* `handoff/` — Phase handoff packages and final certification reports
