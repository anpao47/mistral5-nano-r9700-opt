# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) Optimization on DISIRI

Optimization, heterogeneous MoE serving, and certification campaign for running **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** on **DISIRI** (AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`), combining lessons learned from [`qwen4-35b-a3b-r9700-opt`](https://github.com/anpao47/qwen4-35b-a3b-r9700-opt) and [`DISIRI_strata_qwen3.8-flash-next`](https://github.com/anpao47/DISIRI_strata_qwen3.8-flash-next).

## Current Live Release — `mistral5-nano-opt13-rc1` (LIVE)

* **Status:** **LIVE** on DISIRI (`fleet-inference.service` @ `http://<DISIRI_HOST>:8000`, `config.yaml.bak-pre-opt13-rc1` intact)
* **`llama.cpp` branch / patches:** `mistral5-nano-opt13` @ `3c756a2a3` — **60 patches** off upstream `origin/master @ cbe12fcef` (`patches/mistral5-nano-opt13/`, verified **60/60 clean `git am --3way` tree-SHA match**: `0d8b91b8a7e7073d722adae360b04c1db9eb6d46`)
* **Fallback branch:** `mistral5-nano-opt12` @ `0da4e9859` (off `cbe12fcef`)
* **Live endpoints (`llama-swap`):**
  * `mistral5-nano-coder` (alias `mistral5_nano_opt13_2x64k`, `deep-coder`): `BF16NoIQ1S` `2×64K`, `MXFP4` MTP `d=2`, DVM3, `--prefill-itl-target-ms 80 --prefill-itl-min-chunk 32` (`31,371.0 MiB` live VRAM, `0.0 MiB` swap)
  * `mistral5-nano-256k` (alias `mistral5_nano_opt13_1x256k`): `stock UD-IQ2_XXS` `1×256K`, `MXFP4` MTP `d=2`, DVM3 (`29,881.0 MiB` live VRAM, `0.0 MiB` swap)
* **Docs:** [PHASE14_REPORT.md](handoff/PHASE14_REPORT.md) · [MANIFEST.json](runs/phase14/MANIFEST.json) · [PHASE15_HANDOFF.md](handoff/phase15-unsloth-mtp-iq3-graft-q8-gdn-moe-handoff/PHASE15_HANDOFF.md)

### Certified Phase 14 Results (`opt13-rc1` vs `opt12-rc1`)

| Benchmark | `opt12-rc1` (Phase 13) | `opt13-rc1` (Phase 14, LIVE) | Delta |
| :--- | :---: | :---: | :---: |
| `GDN_WAB_FUSED` (`d0` / `d2_greedy` / `d2_sampled`) | `216.54 / 292.21 / 319.88 us` | **`122.77 / 179.61 / 177.90 us`** | **`-43.3% / -38.5% / -44.4%`** |
| `TOPK_MOE_SIGMOID_NORM_BIAS` (`d0` / `d2_greedy`) | `225.80 / 308.05 us` | **`183.58 / 268.72 us`** | **`-18.7% / -12.8%`** |
| `LMHEAD_SCREEN_TOPK` + `TOPK_SEL` (`d2_sampled` A/B) | `649.36 us` | **`546.44 us`** | **`-102.92 us (-15.8%)`** |
| `llama-bench` `d0` `tg128` (stock / `BF16NoIQ1S`) | `125.60 / 124.46` | **`125.49 / 124.71`** | **`-0.09% / +0.20%`** |
| `llama-bench` `d0` `pp1124` (stock / `BF16NoIQ1S`) | `3,052.16 / 2,991.11` | **`3,049.35 / 2,985.64`** | Neutral |
| `canon5 d2` greedy (stock / `BF16NoIQ1S`) | `186.85 / 193.75 t/s` | **`187.83 / 193.75 t/s`** (`acc 0.6590 / 0.6782`) | **`+0.52%` stock / parity** |
| `canon5` sampled `d2` (stock / `BF16NoIQ1S`) | `174.52 / 179.86 t/s` | **`175.75 / 180.76 t/s`** (`acc 0.6217 / 0.6432`) | **`+0.70% / +0.50%`** |
| Gate 2b warm ABBA vs `opt12-rc1` (8 cells) | — | **`+0.10%` to `+0.53%` on `4/4` `d2`** | **`8/8` (`5/5` bit-exact, `0.0` swap)** |
| `code_edit_spec` (stock / `BF16NoIQ1S`) | `422.44 / 370.48 t/s` | **`422.76 / 371.16 t/s`** | **`12/12` SHA-256 bit-exact** |
| `stock_q10` / `qwen4_q10` | `10/10 (190.66)` / `10/10 (192.72)` | **`10/10 (191.30)` / `10/10 (193.67)`** | PASS (`+0.34% / +0.49%`) |
| `Step 1B 16K` | `20/20 (181.56, trunc=0)` | **`20/20 (181.92, trunc=0)`** | PASS (`+0.20%`) |
| `spb40` (`rb8192, c=2`) | `40/40 (113.25, trunc=0)` | **`39/40 (113.70, trunc=0)`** | PASS (`+0.40%`) |
| `Qualify10 @ 1024` | `8/10 (191.58)` | **`8/10 (191.86)`** (`t09 PASS @ 4096`) | PASS (`+0.15%`) |
| `test-backend-ops -b Vulkan1` | `28,574/28,574` | **`28,574/28,574` (`3/3`, `0` fail)** | PASS (`21/21` kill switches) |
| Gate 1 max required VRAM | `31,720.2 MiB / 0.0 swap` | **`31,275.7 MiB / 0.0 swap`** | PASS (`-444.5 MiB`, `< 32,300 MiB`) |
| Gate 4 60-min soak | `2,749 req, 0 err, -0.216%` | **`2,760 req, 0 err, -0.092%, 31,645.3 MiB`** | PASS (`0.0` swap, idle `57.1 MiB`) |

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

## Key Optimizations & Kill Switches (`21/21`)

All kept Vulkan fusions and runtime optimizations live in the 60-patch `mistral5-nano-opt13` series, each guarded by a runtime kill switch:
* **Phase 14 (`opt13-rc1`):** Unrolled/branch-hoisted Wave64 `GDN_WAB_FUSED` with `NO_SHMEM` & early anchor (`GGML_VK_DISABLE_GDN_WAB_FUSE=1`), non-in-place scratch-buffered batched `n>1` `LMHEAD_SCREEN_TOPK_SEL` (`GGML_VK_DISABLE_TOPK_SEL_BATCH=1`), and 512-expert Wave64 `subgroupMax/Min` 1-row/WG `TOPK_MOE` (`GGML_VK_DISABLE_TOPK_MOE_OPT=1`).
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

`mistral5-nano-opt2-rc1` · `opt4-rc1` · `opt5-rc1` · `opt6-rc1` · `opt7-rc1` · `opt8-rc1` · `opt9-rc1` · `opt10-rc1` · `opt11-rc1` · `opt12-rc1` · **`opt13-rc1` (LIVE)**

## Next Up — Phase 15 (`mistral5-nano-opt14`)

See [PHASE15_HANDOFF.md](handoff/phase15-unsloth-mtp-iq3-graft-q8-gdn-moe-handoff/PHASE15_HANDOFF.md):
* **15A (Unsloth quant, draft & vision audit):** Benchmark Unsloth `mtp-Q8_0.gguf` (`3.29 GiB`) vs `mtp-MXFP4.gguf` (`+mtp-BF16` ceiling check), selective `UD-IQ3_XXS` / `UD-Q2_K_XL` HTTP `Range` MoE grafts on `BF16NoIQ1S` using our `~1.0 GiB` VRAM headroom (`31,275.7 → < 32,300 MiB`), and optional `UD-IQ2_XXS + mmproj-F16.gguf` vision profile.
* **15B (bit-exact Vulkan kernels):** Diagnose/fix the `d0` `n=1` `GDN_POST_EPILOGUE` (`182.5 us`) + `GDP_QKV_CONV_SILU` (`190.8 us`) stall anomaly (`2.4–3.0×` slower than `d2`!), optimize latent/draft `q8_0` decode matvecs (`634.5 us` target + `103.2 us` draft), and audit `MOE_DOWN_SUM` / `MMID_IQ_W32` `n=3` verify scheduling (`5.57 ms`, `37.9%` of `d2`).
* **15C (conditional speculative & upstream):** Conditional multi-shape Vulkan graph/cmd-buffer caching (only if `15A` pushes `acc >= 0.70–0.72`), plus read-only upstream `llama.cpp` delta check/rebase (`cbe12fcef+`).
* **15D (certification):** Gates 1–4 (incl. detached 60-min soak & all `21+` kill switches), patch export + tree-SHA verify, stage `opt14-rc1`, tag & push.

## Directory Layout

* `patches/` — Rebased `llama.cpp` patch series (`patches/mistral5-nano-opt13/` = 60 patches off `cbe12fcef`)
* `profiles/` — `EPF1` expert routing profiles and `262K` DVM draft vocab shortlists
* `scripts/` — Build, launcher, verification, and Gate 1–4 certification scripts
* `tools/` — Profiling, packing, and verification utilities
* `harness/` — Reproducible evaluation, parity, and soak harnesses
* `runs/` — Recorded JSON benchmark outputs, steady-state profiles, gate summaries, and `MANIFEST.json`
* `handoff/` — Phase handoff packages and final certification reports
