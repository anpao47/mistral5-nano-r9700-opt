# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) Optimization on AMD Radeon AI PRO R9700

Optimization, Vulkan RDNA 4 kernel fusion, 4-gate certification, and **Hermes Agent** serving repository for running **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (`GSQ-RCO-IQ2_S-TrimR1-WabQ8`, `31.38 GiB`) on a single **AMD Radeon AI PRO R9700** (`Navi 48 / RDNA 4 gfx1201`, `32 GiB` GDDR6, Mesa RADV `Vulkan1`) with `llama.cpp`.

> Looking to deploy this model live with **Hermes Agent**? Start with [**`HERMES_GUIDELINES.md`**](HERMES_GUIDELINES.md) for the exact production `1×96K` `llama-swap`, LiteLLM, worker profile, and delegation rules.

---

## Current Releases — `mistral5-nano-opt19-rc1` (Certified Ready) & `opt18-rc3` (Live)

- **`mistral5-nano-opt19-rc1` (Phases 0–21 — CERTIFIED, ready for promotion):**
  - `version: 1.2.0-dev (build 13718, commit e12e52ce3)` — **80 patches** in [`patches/opt19/`](patches/opt19/) off `origin/master @ cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4` (exact `git am --3way` verified tree SHA: `e8fd911600185a839bf6c4baf51f9816b1d03760`, **`28,574/28,574`** `test-backend-ops -b Vulkan1` PASS, `10/10` tool-calling regression on both `mod_nm12_m6` and `none`, `60-min` soak `1,168` req / `0` err / `0` corrupt).
  - **Phase 21 Hermes `1×96K` highlights** (see [`handoff/PHASE21_REPORT.md`](handoff/PHASE21_REPORT.md)):
    - **Track 21C (`0079`, shadow `ngram-mod`):** Strips `"1|...\n2|..."` / `cat -n` line numbers into a shadow index — Hermes numbered-edit agg **`128.81 → 277.28 t/s` (`+115.3%` / `2.15×`)** on `mod_nm12_m6` (`93.56%` acc, `+16.9 MiB` VRAM).
    - **Track 21B (`mod_nm12_m6`):** Sweet-spot `n=7` verify batch inside `<= 8`-token Vulkan fast paths (`code_edit_clean=283.40 t/s` @ `95.88%` acc).
    - **Track 21D (`0080`, canonical tool-call replay cache):** Reordered/compact assistant `tool_calls[].function.arguments` retain Turn-2 KV checkpoint — **`1,275.56 → 131.53 ms` (`9.70×` faster)** with clean negative-test MISS (`71.98%`).
    - **Track 21E (`scripts/phase21_prewarm_hermes.py`):** Post-load static system-prompt pre-warming cuts cold Turn-1 TTFT **`3,656.16 → 68.79 ms` (`53.15×` faster, `99.76%` hit)**.
    - **Track 21A (Vulkan fence spin):** Measured `+0.10%`–`+0.23%` (`< +0.5%` bar) — reverted cleanly.
- **`mistral5-nano-opt18-rc3` (Phases 0–20 — CURRENTLY LIVE):**
  - Remains **LIVE** in production behind `llama-swap` + LiteLLM + Hermes (`coder` and `reviewer-heavy`) until the operator applies the proposed `opt19-rc1` `llama-swap` diff in [`handoff/PHASE21_REPORT.md`](handoff/PHASE21_REPORT.md).
  - `version: 1.2.0-dev (build 13716, commit d8219bc20)` — **78 patches** in [`patches/opt18/`](patches/opt18/) (exact tree SHA `1e937cbcbb2d85c374ddebb588dcdfb8a406cddc`).
- **Deployed profiles:**
  - **Live Hermes Production (`1×96K` single slot):** `-c 98304 -np 1 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on -b 1024 -ub 1024 --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --spec-type ngram-mod --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 3 --spec-ngram-mod-n-match 12 --reasoning-budget 4096` + `GGML_VK_MAX_CACHED_GRAPHS=16` *(proposed `opt19-rc1` promotion bumps `--spec-ngram-mod-n-max` to `6`)*. See [`HERMES_GUIDELINES.md`](HERMES_GUIDELINES.md).
  - **Certified Dual-Slot & Hard-Eval (`2×64K`):** `-c 131072 -np 2`, `--reasoning-budget 16384`, `--spec-type none` or `mod_nm12_m3` (`32,031–32,243 MiB` peak VRAM, `0.0 MiB` `VmSwap`).
  - **Reserve Vision (unserved):** `UD-IQ2_XXS` (`24.9 GiB`) + `mmproj-F16.gguf` (`3.1 GiB`), `1×64K`, `30,142.4 MiB` Gate 1 peak VRAM.
- **Reports:** [`HERMES_GUIDELINES.md`](HERMES_GUIDELINES.md) · [`PHASE21_REPORT.md`](handoff/PHASE21_REPORT.md) · [`PHASE20_REPORT.md`](handoff/PHASE20_REPORT.md) · [`PHASE19_REPORT.md`](handoff/PHASE19_REPORT.md) · [`PHASE18_REPORT.md`](handoff/PHASE18_REPORT.md) · [`OPT18_RC2 Token Corruption Root Cause`](handoff/DIAGNOSTIC_HANDOFF_OPT18_RC2_TOKEN_CORRUPTION.md)

---

## Certified Headline Results (`opt15-rc1` → `opt18-rc3` on `GSQ-RCO-IQ2_S-TrimR1-WabQ8`)

| Benchmark / Metric | `opt15-rc1` (Ph 16–17) | `opt16-rc1` (Ph 18) | `opt17-rc1` (Ph 19) | **`opt18-rc1..rc3` (Ph 20, LIVE)** |
| :--- | :---: | :---: | :---: | :---: |
| **WikiText-2 PPL** (`-c 512 --chunks 25`) | `6.5940 ± 0.2081` | `6.5940 ± 0.2081` | `6.5940 ± 0.2081` | **`6.5940 ± 0.2081`** *(`-10.35%` vs `BF16NoIQ1S` `7.3552`)* |
| **Hard Eval (`rb=16384`, `n=90`, Track 18B)** | — | **`86/90` (`95.56%`)** | — | **`86/90` (`95.56%`)** *(AIME25 `28/30`, LCBv6 `58/60`, `18/20` Hard, `0` trunc, `p99=176.71 s`)* |
| **`canon5 d0` greedy / sampled** (`--spec-type none`) | `142.67 / 138.46` | `148.34 / 143.99` *(`+4.02%` ABBA)* | `148.36 / 143.60` | **`148.52 / 145.28 t/s`** |
| **Code-Edit `ngram-mod` (`rs_replay=true`)** | — | — | — | **`244.05 t/s` (`+68.0%`, `mod_nm12_m3`, `97.3%` acc)** · **`261.58 t/s` (`+80.1%`, `mod_nm16_m12`, `95.2%` acc)** *(`3/3` SHA)* |
| **`llama-bench tg128` (`d=0` / `d=8192`)** | `133.29 / 127.29` | `138.73 / 130.24` | `138.84 / 130.65` | **`135.95 / 128.78 t/s`** *(clean `r=5` ABBA, parity w/ `opt17`)* |
| **`llama-bench tg128` (`d=49152` / `d=61440`)** | — | `121.45 / 119.01` *(ABBA)* | `124.83 / 123.42` *(`+2.78% / +3.71%`)* | **`124.39 / 123.42 t/s`** *(`+1.72% / +2.16%` vs `opt17` ABBA)* |
| **`LIGHTNING_INDEXER` (`c=2 @ d=32K`)** | — | — | `101.26 us/call` | **`59.07 us/call` (`-41.7%`, `106.5 GFLOPS/s`)** |
| **Concurrent ITL `conc_16k` (`p99 / max`)** | — | `78.73 / 147.10 ms` | `65.74 / 84.87 ms` | **`65.66 / 84.36 ms`** *(`0` stalls `> 200 ms`)* |
| **Concurrent ITL `conc_32k` (`p99 / max`)** | `78.5 / — ms` | `78.27 / 93.83 ms` | `65.53 / 68.47 ms` | **`65.40 / 68.03 ms`** *(`dual_32k = 23.92 s`, `0` stalls `> 200 ms`)* |
| **64K Needle Retrieval (`62,479` tok)** | — | — | — | **`5/5` exact passkeys** *(`pp = 2,190–2,214 t/s`)* |
| **Hermes Prefix Cache (`a_warm / b_warm / aux`)** | `87.4 / — ms` (`True`) | `83.5 / — ms` (`True`) | `83.8 / 66.6 ms` (`True`) | **`80.0 / 67.1 ms`, `aux_retained=True` (`99.78%`)** |
| **Hermes Multi-Turn Tool Calling (`opt18-rc3`)** | *(upstream `soft_max` bug)* | *(bug)* | *(bug)* | **`10/10` + 10-min LiteLLM soak (`225` checks, `0` errors, `0` corruptions)** |
| **`Step 1B 16K` / `spb40` / `qwen4_q10` / `Q10`** | `19/20 · 39/40 · 10/10 · 10/10` | `20/20 · 39/40 · 10/10 · 10/10` | `18/20 · 39/40 · 10/10 · 10/10` | **`20/20 · 39/40 · 10/10 · 10/10 @ 4096`** |
| **Gate 2 `test-backend-ops -b Vulkan1`** | `28,574/28,574` | `28,574/28,574` | `28,574/28,574` | **`28,574/28,574`** *(`3/3` backends, `17/17` kill switches PASS)* |
| **Gate 1 Peak VRAM (`2×64K` / `vision 1×64K`)** | `32,030.5 / 30,135.6` | `32,031.0 / 30,136.4` | `32,031.0 / 30,136.4` | **`32,031.0 / 30,136.4 MiB`** *(`mod_nm12_m3`: `32,059.5`, `0.0` swap)* |
| **Gate 4 60-Min Guarded Soak** | `2,286 req, 0 err` | `2,191 req, 0 err` | `2,426 req, 0 err` | **`1,566 req, 111/111 32K, 0 err` (`opt18-rc1`)** · **`1,764 req, 126/126 32K, 97.02% spec, 0 err, flat 32,175 MiB` (`opt18-rc2`)** |

*Track 18B reasoning-budget sweep highlights (on `opt16-rc1`, `n=90`): `rb=4096` `75/90` (`83.3%`) → `rb=8192` `80/90` (`88.9%`) → `rb=12288` `82/90` (`91.1%`) → **`rb=16384` `86/90` (`95.6%`, `LCB Hard 12/20 → 18/20`, `p = 0.0313`)** → `rb=20480` `86/90` (saturated).*

---

## Quick Start (Build from Patches & Run)

### 1. Apply the `opt18-rc3` Patch Stack onto `llama.cpp`

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4
git am --3way /path/to/mistral5-nano-r9700-opt/patches/opt18/*.patch
```

Expected tree SHA after applying all 78 patches: `1e937cbcbb2d85c374ddebb588dcdfb8a406cddc`.

### 2. Build Vulkan Backend

```bash
cmake -B build-vk -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build-vk --config Release -j "$(nproc)"
```

### 3. Launch `llama-server` (Hermes `1×96K` Production Flags)

```bash
export LD_LIBRARY_PATH="$(pwd)/build-vk/bin"
export GGML_VK_MAX_CACHED_GRAPHS=16

./build-vk/bin/llama-server \
  -m /path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf \
  --alias mistral5-nano-max \
  --device Vulkan1 --split-mode none -ngl 999 --fit off \
  -c 98304 -np 1 -ctk q8_0 -ctv q8_0 --no-kv-unified \
  --load-mode none --jinja -fa on -b 1024 -ub 1024 \
  --no-context-shift --cache-reuse 0 --cache-ram 0 \
  --slot-prompt-similarity 0.50 \
  --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 \
  --backend-sampling \
  --spec-type ngram-mod --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 3 --spec-ngram-mod-n-match 12 \
  --reasoning-budget 4096 \
  --reasoning-budget-message "Thinking budget reached. Provide the final answer now." \
  --metrics --no-webui --no-webui-mcp-proxy \
  --host 127.0.0.1 --port 8000
```

For full `llama-swap`, LiteLLM proxy, and Hermes `coder` / `reviewer-heavy` configuration templates and fleet orchestration rules, see [**`HERMES_GUIDELINES.md`**](HERMES_GUIDELINES.md).

---

## Target Hardware & Model Architecture

| Component | Spec |
| :--- | :--- |
| **GPU** | AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` / `~31.45 GiB` usable GDDR6 @ `640 GB/s`, `64 MiB` Infinity Cache) |
| **Interconnect** | PCIe 5.0 x16 (`32.0 GT/s`, `~55.3 GB/s` pinned H2D) |
| **CPU** | AMD Ryzen 9 9950X (16c/32t Zen 5, AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3) |
| **System RAM** | `64 GiB` DDR5-6000 EXPO I (`59.2 GiB` usable, `74.7 GB/s` CPU read / `80.8 GB/s` dual-bus IMC) |

| Model Spec (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) | Value |
| :--- | :--- |
| **Parameters** | `95.2B` total trunk / `5.95B` active per token (`4.19B` dense+head + `1.76B` routed) |
| **Layer Mix** | `32` Gated DeltaProduct (`r=3` Householder) + `8` MQA-1 (`n_kv_heads=1`) with DSA Lightning Indexer (`topk=2048`) |
| **FFN / MoE** | `28` Latent Shortcut MoE (`768 -> 4096`, `512` exps, `top-10` + `1` shared, 2-matrix Squared-ReLU clamp `16.0`, native `MXFP4`), `4` dense FFN, `8` no-FFN |
| **Vocabulary / Context** | `262,144` (`tekken-num3`) / `1,048,576` native |
| **KV + Indexer (`Q8_0`)** | `~340 MiB` @ 64K, `~1.36 GiB` @ 256K, `~5.31 GiB` @ 1M |
| **GDP State / slot** | `~54.2 MiB` (FP32 padded `128×128`) |
| **Deployed Quant** | **`GSQ-RCO-IQ2_S-TrimR1-WabQ8`** (`31.38 GiB`, `1×96K` live / `2×64K` dual-slot; `UD-IQ2_XXS` + `mmproj-F16.gguf` reserve for vision) |

---

## Key Optimizations & Kill Switches (`patches/opt19/`, 80 Patches)

- **Phase 21 (`opt19-rc1`, patches `0079`–`0080`):**
  - `0079`: Line-number-stripped shadow indexing for `ngram-mod` (Hermes `"1|...\n2|..."` / `cat -n` numbered outputs; `+115.3%` / `2.15×` agg on `mod_nm12_m6`, `20%` table occupancy cap; `LLAMA_SERVER_DISABLE_SHADOW_NGRAM=1`).
  - `0080`: Canonical assistant `tool_calls[].function.arguments` replay cache (`256`-entry mutex-protected cache with recursive sorted-key JSON canonicalization; `9.70×` Turn-3 replay speedup on reordered/compact JSON; `LLAMA_SERVER_DISABLE_CANONICAL_MSG_CACHE=1`).
  - Helper: [`scripts/phase21_prewarm_hermes.py`](scripts/phase21_prewarm_hermes.py) post-load static system-prompt pre-warming (`53.15×` cold Turn-1 TTFT speedup).

- **Phase 20 (`opt18-rc1` → `opt18-rc3`, patches `0073`–`0078`):**
  - `0073`: Wave32 `Q8_0` decode `LIGHTNING_INDEXER` with coalesced `u32` loads + uniform `subgroupShuffle` (`-41.7%` kernel latency @ `c=2 d=32K`; `GGML_VK_DISABLE_INDEXER_K_QUANT=1`).
  - `0074`–`0075`: `GDN_WAB_FUSED` sync/overlap fixes, epilogue `skip_nodes` guard, `rs_replay` `t=1` fusions, and draftless `ngram-*` `rs_replay=true` (`+68.0%`..`+80.1%` code-edit speedup; `GGML_VK_DISABLE_GDN_REPLAY_FUSE=1`, `LLAMA_SERVER_DISABLE_DRAFTLESS_SPEC_OPT=1`).
  - `0076`: Emit `LMHEAD_SCREEN_ARGMAX` at the argmax node with `dst_off` push constant — prevents `gallocr` buffer aliasing under mixed greedy+sampled `c=2` speculation (`GGML_VK_DISABLE_LMHEAD_SCREEN=1`).
  - `0077`: Reap stale captured Vulkan graphs after `sched_reserve()` and expose `GGML_VK_MAX_CACHED_GRAPHS` (live: `16`; `GGML_VK_DISABLE_GRAPH_RETIRE_STALE=1`).
  - `0078`: Fix upstream `llama.cpp` `soft_max_large2.comp:39` & `soft_max_large3.comp:41` workgroup max-reduction (`max(max_val, ...)` → `max(vals[tid], ...)`), eliminating full-vocab `min_p` NaN tool-calling corruption.
- **Phase 19 (`opt17-rc1`, patches `0069`–`0072`):**
  - `0069`: Busy-only prefill ITL EWMA scheduler (`conc_16k` max ITL `147.1 → 84.9 ms`, `p99 = 65.7 ms`; `LLAMA_SERVER_DISABLE_ITL_OPT=1`).
  - `0070`–`0072`: Multi-WG `TOP_K` (4-stage) / `TOP_K_MASK` / sparse FA compaction + 3-barrier `8 KiB` LDS bitset bypass (`-33.0%` @ `d=32K`, `-42.6%` @ `d=49K`; `GGML_VK_DISABLE_INDEXER_LONGCTX_OPT=1`, `GGML_VK_DISABLE_FA_LONGCTX_OPT=1`).
- **Phase 18 (`opt16-rc1`, patches `0065`–`0068`, `+4.02%` warm ABBA):**
  - 4-slot `prealloc_y_ring` (`GGML_VK_DISABLE_PREALLOC_Y_RING=1`), zero-LDS Wave32 `IQ2_S` `MMID_IQ_W32_RELU_SQR` (`GGML_VK_DISABLE_MMID_W32_IQ3_NOLDS=1`), fused exact-F32 512-expert `moe_router_topk_f32.comp` (`GGML_VK_DISABLE_MOE_ROUTER_OPT=1`), and exact-F32 `IQ3_S TPB=16 ROWS=2` + `Q8_0 ROWS=2` (`GGML_VK_DISABLE_IQ3_MATVEC_TPB16=1`, `GGML_VK_DISABLE_Q8_MATVEC_R2=1`).
- **Phases 2–17 (`opt2`–`opt15-rc1`, patches `0001`–`0064`):**
  - Async upload skip under `--load-mode none` (`-1.3 GiB` transient VRAM), `IQ4_XS` 1-bit coarse-to-fine `lm_head` screening, Wave64 `MOE_DOWN_SUM` (`IQ3_S`/`IQ3_XXS`, token-first for `n>1`), Wave64 `GDN_WAB_FUSED` + `GDN_POST_EPILOGUE`, 512-expert Wave64 `TOPK_MOE`, `GDN_PAD_FUSED` + `GDN_REPLAY_STORE`, Wave32 `mmid_iq_w32`, triple QKV / dual Q5_K decode matvecs, fused `HC_WRITE_MIX_READ_RMS_NORM` + `Q8_1_x4`, chunked BF16 coopmat1 GDN prefill, `GDP_PREFILL_CONV_SILU`, `SCALE+TANH+SCALE+RELU+SQR` epilogue, fine-grained hazard tracking, DVM3, Hermes 4K prefix anchor (`0017`), GPU lossless grammar sampling, and `POSIX_FADV_DONTNEED`.

---

## Upstream `llama.cpp` Status

- **Rebased base:** `origin/master @ cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`
- **Included upstream:** [`#35028`](https://github.com/ggml-org/llama.cpp/pull/35028) (NemoChonk Nano/Flash), [`#35052`](https://github.com/ggml-org/llama.cpp/pull/35052) (built-in MTP), [`#35206`](https://github.com/ggml-org/llama.cpp/pull/35206) (recurrent rollback), [`#35025`](https://github.com/ggml-org/llama.cpp/pull/35025) (GDP replay), [`#35102`](https://github.com/ggml-org/llama.cpp/pull/35102) (Vulkan small-`K` `mul_mat`), [`#27332`](https://github.com/ggml-org/llama.cpp/pull/27332) (`MUL_MAT_VEC_ID` density gate), [`#35377`](https://github.com/ggml-org/llama.cpp/pull/35377) (FP8 KV FA), [`#35448`](https://github.com/ggml-org/llama.cpp/pull/35448), [`#35202`](https://github.com/ggml-org/llama.cpp/pull/35202), [`#34419`](https://github.com/ggml-org/llama.cpp/pull/34419), [`#35044`](https://github.com/ggml-org/llama.cpp/pull/35044), [`#35486`](https://github.com/ggml-org/llama.cpp/pull/35486).
- **Tracked open / carried locally:** [`#35129`](https://github.com/ggml-org/llama.cpp/issues/35129) (ROCm HIP FA tile bug on R9700 — campaign runs on Mesa RADV `Vulkan1`), [`#35176`](https://github.com/ggml-org/llama.cpp/pull/35176) (`indexer_top_k` as `n_kv_max`, patch `0001`), plus upstream `soft_max_large2/3.comp` max-reduction fix (patch `0078`).

---

## Release Tags

`mistral5-nano-opt1-rc1` · `opt2-rc1` · `opt4-rc1` · `opt5-rc1` · `opt6-rc1` · `opt7-rc1` · `opt8-rc1` · `opt9-rc1` · `opt10-rc1` · `opt11-rc1` · `opt12-rc1` · `opt13-rc1` · `opt14-rc1` · `opt15-rc1` · `opt16-rc1` · `opt17-rc1` · `opt18-rc1` · `opt18-rc2` · `opt18-rc3` *(LIVE)* · **`opt19-rc1` *(CERTIFIED READY)***

---

## Directory Layout

- `HERMES_GUIDELINES.md` — Live Hermes Agent deployment configs (`1×96K`, LiteLLM, `coder` / `reviewer-heavy`), slot rules, and delegation playbook
- `patches/` — Rebased `llama.cpp` patch series (`patches/opt19/` = 80 patches, `patches/opt18/` = 78 patches off `cbe12fcef`)
- `scripts/` — Build, launcher, verification, multi-turn tool-calling regression, and Gate 1–4 certification scripts
- `tools/` — Profiling, packing, and verification utilities
- `harness/` — Reproducible evaluation, parity, and soak harnesses
- `runs/` — Recorded JSON benchmark outputs, steady-state profiles, and Gate 1–4 manifests
- `handoff/` — Phase handoff packages, certification reports (`PHASE0_REPORT.md`–`PHASE20_REPORT.md`), and root-cause diagnostics
- `upstream-prep/` — Isolated patch bundles staged for upstream submission
