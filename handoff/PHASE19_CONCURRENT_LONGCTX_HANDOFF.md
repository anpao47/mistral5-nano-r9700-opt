# Phase 19 Handoff — Concurrent (`c=2`) & Long-Context (`16K–64K`) Decode/Prefill Optimization for `mistral5-nano-max`

**Date:** 2026-12-26  
**Target host:** DISIRI (`AMD Radeon AI PRO R9700`, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `warp size: 64`, `65,536 B` LDS/CU)  
**Active live production release:** **`mistral5-nano-opt16-rc1`**  
- **Frozen binaries on DISIRI:** `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt16-rc1/bin/` (`llama.cpp` commit `a0898333493ad37a10fbcd57378cc9b6619b7fff`, tree `4d95b5379b8181f43417b96e9a1fa69a1b72bc55`, `68` patches in `patches/opt16/` off `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`, clean `git am --3way` verified)  
- **Prior frozen release (preserved untouched for rollback):** `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin/` (`64` patches)  
- **Live `:8000` `fleet-inference.service` (`llama-swap`):** Serving `mistral5-nano-max` (`IQ2_S-TrimR1-WabQ8.gguf`, `2×64K`, `d=0`, `-b 1024 -ub 1024`, `--reasoning-budget 16384`, `ttl: 600`) behind GYLF LiteLLM (`disiri-coder` & `disiri-reviewer-heavy`, `max_tokens: 24576`, `timeout: 300`).  
- **Verified live baseline (`opt16-rc1`):**
  - `c=1, d=0`: `canon5 d0` **`148.34 t/s` greedy / `143.99 t/s` sampled** (live `:8000` warm probe **`150.57 t/s`** — ~95% of `640 GB/s` DRAM bandwidth ceiling); `llama-bench d0_tg128` **`138.73 t/s`**; `d8192_tg128` **`130.24 t/s`**; WT-2 PPL **`6.5940 ± 0.2081`**; AIME25+LCBv6 (`rb=16384`) **`86/90` (`95.56%`)**.
  - `c=2` concurrent decode (`spb40` / Track 18B `rb=16384`): **`102.3–103.1 t/s` per stream (`~205 t/s` aggregate, `9.76 ms/step` vs `6.74 ms/step` at `c=1`)**.
  - `c=2` concurrent prefill + decode (`runs/phase18/gate3/itl.json`):
    - `idle_32k` (`26,844` tok): **`2,466.5 t/s`** prefill (`ttft = 10.93 s`), **`132.53 t/s`** decode.
    - `concurrent_16k` (slot 0 decoding while slot 1 prefills `13,436` tok): slot 0 **`92.23 t/s`** (`p50=6.69 ms`, `p95=64.99 ms`, `p99=78.73 ms`, `max=147.1 ms`), slot 1 prefill drops **`2.78×`** to **`886.8 t/s`** (`ttft = 15.19 s`).
    - `concurrent_32k` (slot 1 prefills `26,847` tok): slot 0 **`93.52 t/s`** (`p99=78.27 ms`, `max=93.8 ms`), slot 1 prefill drops **`1.89×`** to **`1,302.6 t/s`** (`ttft = 20.78 s`).
    - `dual_32k` (both slots prefill `26.8K` simultaneously): wall **`24.20 s`** (slot 1 `2,298 t/s` then `76.5 t/s` decode; slot 2 `1,151.5 t/s`, `ttft = 23.36 s`).
- **Disk state on DISIRI:** Clean (temporary `llama.cpp/`, `build-vk/`, `.venv-build/` were deleted at end of Phase 18; rebuild cleanly from `patches/opt16/` onto branch `mistral5-nano-opt17` only after Step 0 zero-build diagnostics confirm concrete targets).

---

## Why Phase 19 Focuses on Concurrent (`c=2`) & Long-Context (`16K–64K`)

Single-stream `d=0` decode (`148–150 t/s`) is now within ~5% of the R9700's `640 GB/s` theoretical DRAM ceiling, leaving diminishing returns on `c=1 d=0`. By contrast, real Hermes `coder` + `reviewer-heavy` sessions run **two concurrent 64K slots (`-np 2 -c 131072`)** with multi-turn prompts (`8K–48K` tokens) and long reasoning traces (`rb=16384`):

1. **`c=2` concurrent decode (`n=2` batch):** Each step takes `~9.76 ms` (`102.5 t/s`/stream, `205 t/s` aggregate) vs `~6.74 ms` at `c=1` (`+3.02 ms/step` overhead). Notably, Phase 18A-4 (`0068`) tuned **`i == 0` (`NUM_COLS == 1`) ONLY** — `IQ3_S` (`TPB=16, ROWS=2`) and `Q8_0` (`ROWS=2`) were **not** applied to `i == 1` (`NUM_COLS == 2`), and `n=2` MoE/LM-head paths have never been profiled with `GGML_VK_PERF_LOGGER_CONCURRENT=1`!
2. **Concurrent prefill + decode (`--prefill-itl-target-ms 80 --prefill-itl-min-chunk 32`):** When slot 0 is streaming, the ITL cap chops slot 1's prefill into small chunks (`n = 32..256`), causing prefill throughput to plummet from **`2,466 t/s` → `887–1,303 t/s`** (`15.2–20.8 s` TTFT!). Optimizing small-chunk (`n=64/128/256`) prefill kernels and/or ITL chunking directly accelerates every multi-agent turn.
3. **Long-context decode (`d=16384 / 32768 / 49152`):** NemoChonk-Nano-95B has `24` GDN layers (`O(1)` in context length) and only **`8` attention layers** using **Lightning Indexer sparse attention** (`indexer_top_k`) + `Q8_0` KV `FLASH_ATTN_EXT`. Every millisecond of slowdown between `d=0` (`148 t/s`) and `d=32768/49152` is isolated to `LIGHTNING_INDEXER` + `FLASH_ATTN_EXT` (`Q8_0` KV).

---

## Step 0 — Zero-Build Concurrent & Long-Context Profiling (MANDATORY FIRST)

Before cloning or building `llama.cpp`, wait for `card1` idle (`< 500 MiB` — never disturb `:8000`!), then profile frozen `builds/mistral5-nano-opt16-rc1/bin/` across three regimes:

1. **Long-context decode & small-chunk prefill sweep (`llama-bench`):**
   - Decode: `d = 0, 8192, 16384, 32768, 49152` (`-p 0 -n 128 -r 3`).
   - Small-chunk prefill (matching ITL-capped chunks!): `b/ub = 64, 128, 256, 512, 1024` at `d = 0` and `d = 16384` (`-p 2048 -n 0 -r 3`).
2. **Concurrent `PERF_LOGGER` (`GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_CONCURRENT=1`):**
   - `n=1` at `d=0` vs `d=32768` (`-p 0 -n 16 -r 1 -d 32768`) — isolates exact `us/step` of `LIGHTNING_INDEXER` and `FLASH_ATTN_EXT` at 32K!
   - Small-chunk prefill `n=64`, `n=128`, `n=256` (`-b 128 -ub 128 -p 128 -n 0 -r 1` and `d=16384`) — exposes exact ops dominating ITL-capped chunks!
   - **Live `c=2` (`n=2` decode) server profile:** Run a 2-slot concurrent 64-token decode on `:18080` (`-c 131072 -np 2`) with `GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_CONCURRENT=1` (short 32-token dual request) to capture the exact `n=2` concurrent wave breakdown (comparing `MUL_MAT_VEC` `NUM_COLS=2`, `MMID_IQ_W32`, `MOE_DOWN_SUM`, `LMHEAD_SCREEN`, `MOE_ROUTER_TOPK_F32`, and `GDP_GDN_R3` at `n=2`!).
3. **Real-world `/metrics` telemetry snapshot (read-only):** Check DISIRI `:8000` / `journalctl --user -u fleet-inference.service` if recent Hermes sessions ran, noting prompt lengths and cache hit rates.

**Gate out of Step 0:** Only proceed to build `llama.cpp` (branch `mistral5-nano-opt17` off `patches/opt16/`, verified tree SHA `4d95b5379b8181f43417b96e9a1fa69a1b72bc55`) for subtracks whose concurrent `PERF_LOGGER` breakdown shows **`>= 250 us/step`** recoverable on `n=2` or `d=32768`, OR **`>= 15%`** recoverable on `n=64..256` prefill chunks.

---

## 1. Track 19A — Concurrent `c=2` (`n=2`) Decode Throughput (`2×64K` Hero Target)

**Baseline:** `~102.5 t/s` per stream (`~205 t/s` aggregate) on `spb40` & Track 18B `c=2`.  
**Overall Track 19A Keep Bar:** **`>= +3.0%`** aggregate `c=2` decode throughput (warm ABBA on a dedicated deterministic `c=2` dual-stream `canon5` harness + `spb40 c=2`), **0 regression on `c=1` `canon5 d0` (`>= 148.0 t/s`)**, **0 extra VRAM (`< 32,300 MiB`)**, `0.0 MiB` `VmSwap`, and **`|ΔPPL| <= 0.001`** (prefer exact-F32).

### Subtrack 19A-1 — `NUM_COLS == 2` (`i == 1`) Dense Matvec Tuning (`IQ3_S`, `Q8_0`, `IQ4_XS`)
- **Hypothesis:** Patch `0068` (`18A-4`) unlocked `+1.25%` at `n=1` by setting `IQ3_S` to `TPB=16, ROWS=2, WG=64` and `Q8_0` to `ROWS=2`, but gated both strictly on `i == 0` (`NUM_COLS == 1`). At `n=2` (`i == 1`, `NUM_COLS == 2`):
  - `mul_mat_vec_iq3_s.comp` falls back to `TPB=8, ROWS=4` (doubling register pressure `temp[2][4]` + B working set!), risking VGPR occupancy drop on RDNA4.
  - `Q8_0` uses `ROWS=1` (`rm_stdq = 1`) instead of `ROWS=2`, re-loading both activation vectors twice as often!
  - Audit `NUM_COLS == 2` (`i == 1`) for `IQ3_S` (`TPB=16, ROWS=2`), `Q8_0` (`ROWS=2`), `IQ3_XXS` (`TPB/ROWS`), and `IQ4_XS` (`Q8_1` `prealloc_y_ring` vs F32 at `n=2`).
- **Kill switch:** `GGML_VK_DISABLE_N2_MATVEC_OPT=1` (or extend `18A-4` switches cleanly with separate `N2` guard).
- **Acceptance:** `3,698/3,698` TBO `MUL_MAT` PASS ON/OFF, positive `c=2` warm ABBA, `0` `c=1` regression.

### Subtrack 19A-2 — `n=2` MoE Expert Dispatch (`MMID` & `MOE_DOWN_SUM`) + `LMHEAD_SCREEN` Audit
- **Hypothesis:** At `n=2`, MoE evaluates `2 × 10 = 20` expert-token pairs across `512` experts (`~19` unique experts, ~1 shared expert on average; `MMID` + `MOE_DOWN_SUM` dominate the `+3.02 ms/step` delta from `c=1 → c=2`).
  - Audit whether `MMID_IQ_W32_RELU_SQR` (`0066`, zero-LDS `IQ2_S` `s1_r2`), `MUL_MAT_ID_VEC` (`iq3_xxs`, `iq3_s`), and `MOE_DOWN_SUM` (`0061`, token-first for `n > 1`) suffer sub-optimal WG/occupancy or redundant barriers at `n=2`.
  - Verify whether **`LMHEAD_SCREEN` (`IQ4_XS`)** fires at `n=2` (`131K × 3072` LM head is `~210 MiB` — if `LMHEAD_SCREEN` is gated to `n == 1` only, `n=2` pays ~`330 us/step` for two full LM head scans instead of screened top-K!). If `LMHEAD_SCREEN` is currently `n == 1`-only, extending exact `LMHEAD_SCREEN` (greedy + sampled) to `n <= 2` (or `n <= 4`) behind `GGML_VK_DISABLE_LMHEAD_SCREEN_N2=1` could save **`150–250 us/step`** (`+1.5–2.5%` on `c=2`) with **0 accuracy loss**!
  - Also verify `MOE_ROUTER_TOPK_F32` (`0067`) fires on all eligible layers at `n=2` (`logits->ne[1] <= 4` is already supported — check if `15/28` layers miss fusion due to `t - r > 16` or intervening `HC_WRITE_MIX`/`FA` and whether widening the scan window safely unlocks more fused layers at both `c=1` and `c=2`).
- **Kill switch:** `GGML_VK_DISABLE_LMHEAD_SCREEN_N2=1` / `GGML_VK_DISABLE_MMID_N2_OPT=1`.
- **Acceptance:** Full `MUL_MAT` + `MUL_MAT_ID` + `ARGSORT` TBO PASS ON/OFF, bit-exact greedy parity (or `0.0000` PPL delta), measurable `c=2` warm ABBA gain.

---

## 2. Track 19B — Concurrent Prefill + Decode (`ITL` & Small-Chunk `n=64..256` Prefill)

**Baseline (`runs/phase18/gate3/itl.json`):**
- `concurrent_16k`: slot 1 prefill **`886.8 t/s`** (`ttft = 15.19 s`), slot 0 decode **`92.23 t/s`** (`p99 ITL = 78.73 ms`, `max = 147.1 ms`).
- `concurrent_32k`: slot 1 prefill **`1,302.6 t/s`** (`ttft = 20.78 s`), slot 0 decode **`93.52 t/s`** (`p99 ITL = 78.27 ms`, `max = 93.8 ms`).
- `dual_32k`: wall **`24.20 s`** (slot 2 `ttft = 23.36 s`).

**Keep Bar:** **`>= +15%`** faster concurrent prefill (`concurrent_16k` `>= 1,020 t/s` & `concurrent_32k` `>= 1,500 t/s`, or `dual_32k` wall `<= 21.0 s`) while keeping **`overlap p99 ITL <= 85 ms`**, **`stalls > 200 ms == 0`**, **`slot0_tg >= 90 t/s`**, and **0 `idle_32k` / `d0_pp1024` regression**.

### Subtrack 19B-1 — Small-Chunk (`n = 32..256`) Prefill Kernel Audit
- Inspect Step 0 `PERF_LOGGER_CONCURRENT=1` at `n = 64, 128, 256` (`d=0` and `d=16384`):
  - Check `narrow_n_max` / `matmul_tile_selector` & `matmul_id_tile_selector` (`0031`) for `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ4_XS`, `Q8_0` at `n = 64..256` (ensure RDNA4 selects narrow-N Wave32/coopmat1 tiles instead of padded large-N tiles with 50–75% wasted lanes!).
  - Check `GDN_CHUNKED` (`0033`) and `GDP_PREFILL_CONV_SILU` (`0032`) chunk alignment at `n = 64 / 128 / 256` — does `n = 64` or `n = 96` hit a slow fallback path instead of chunked BF16 coopmat1?
  - Check `matvec_midbatch_q8_1` (`0003`) thresholds vs coopmat1 crossover on `IQ4_XS` / `Q8_0` at `n = 32..128`.
- **Kill switch:** `GGML_VK_DISABLE_SMALL_CHUNK_PREFILL_OPT=1`.

### Subtrack 19B-2 — Busy-Aware Prefill ITL Scheduler Tuning (`server-context.cpp`, `0044`)
- Audit why `concurrent_16k` achieves only `886.8 t/s` while `concurrent_32k` achieves `1,302.6 t/s` with identical `p99 ITL = 78.3–78.7 ms`!
  - Likely cause: the adaptive ITL estimator starts conservatively small (`32–64` tok chunks) and ramps slowly over `13K` tokens, spending half of `concurrent_16k` in inefficient `64`-tok chunks (notice `max ITL = 147.1 ms` on `concurrent_16k` vs `93.8 ms` on `concurrent_32k` — an overshoot + backoff oscillation!).
  - Test smoother EWMA / faster ramp-up / `min_chunk=64` vs `32` (and `prefill-itl-target-ms` sweep `80` vs `90` vs `100` ms) in `server-context.cpp` behind a flag/kill switch, verifying `stalls > 200 ms == 0`, `p99 <= 85 ms`, and strong TTFT reduction on both `concurrent_16k` and `concurrent_32k`!

---

## 3. Track 19C — Long-Context (`16K–64K`) Sparse Attention & Lightning Indexer Decode

**Baseline:** `d=0` `138.7 t/s` (`llama-bench`) → `d=8192` `130.2 t/s` (`-6.1%`, `-470 us/step`); `idle_32k` (`26.8K` tok) `132.5 t/s` (`canon` server). Measure exact `d=16384 / 32768 / 49152` in Step 0 first!

**Keep Bar:** Proceed to kernel edits **only** if Step 0 `PERF_LOGGER_CONCURRENT=1` shows `LIGHTNING_INDEXER` + `FLASH_ATTN_EXT` (`Q8_0` KV) totaling **`>= 600 us/step`** at `d=32768` (or `>= 900 us/step` at `d=49152`), targeting **`>= +3.0%` decode speed at `d=32768` / `d=49152`** (`c=1` and `c=2`).

### Targets (conditional on Step 0 profile)
- **19C-1 (`LIGHTNING_INDEXER` Wave32/Wave64 at `16K–64K`, `0012`):** Inspect `LIGHTNING_INDEXER` decode time at `d=32768` and `d=49152` (`8` attention layers). At long context, indexer scans `d` keys per step (`32K–64K` scores + top-K selection); check split-K parallelism across CUs, `vec4` coalescing, and `n=2` batching (`c=2` at `32K+32K`). Kill switch: `GGML_VK_DISABLE_INDEXER_LONGCTX_OPT=1`.
- **19C-2 (`FLASH_ATTN_EXT` `Q8_0` KV at `d=16K–64K` & `n=2`):** Verify split-K workgroup count (`split_k` heuristic on RDNA4 64 CUs) and `Q8_0` KV dequantization at `n=1` and `n=2` for sparse `top_k` vs full KV length. Kill switch: `GGML_VK_DISABLE_FA_LONGCTX_OPT=1`.

---

## 4. Track 19D — Certification (`mistral5-nano-opt17-rc1`), Cleanup & Report

- **Overall Certification Bar:** Certify **`mistral5-nano-opt17-rc1`** if Track 19A+19B+19C delivers **at least one** of:
  - `>= +3.0%` warm ABBA on `c=2` concurrent decode (`spb40` / dual-stream `canon5`) with `0` `c=1` regression, **OR**
  - `>= +15%` concurrent prefill throughput (`concurrent_16k` & `concurrent_32k` in `itl.json`) with `p99 ITL <= 85 ms` and `0` stalls `> 200 ms`, **OR**
  - `>= +3.0%` long-context decode (`d=32768 / 49152`).
- **If certification bar is met:**
  1. **Gate 1 (VRAM & `VmSwap`):** `mistral5-nano-max` `2×64K d=0` + reserve `mistral5-nano-vision` `1×64K d=0` (`< 32,300 MiB`, `0.0 MiB` `VmSwap`, `< 500 MiB` idle).
  2. **Gate 2 (TBO + Kill Switches):** Full `28,574/28,574` `test-backend-ops -b Vulkan1` (`3/3` backends) + ALL new `19A/19B/19C` kill switches + all `13` inherited `opt16` kill switches.
  3. **Gate 3 (Full Eval Suite + Extended Long-Context / `c=2` Eval):** Full `phase16_16c_eval.py` suite on `IQ2_S-TrimR1-WabQ8` (`PPL`, `llama-bench` extended with `d=16384/32768`, `canon5 d0`, `Step 1B 16K`, `spb40`, `qwen4_q10`, `hermes`, `itl`, `Qualify10 @ 1024/@ 4096`) + `c=2` dual-stream warm ABBA.
  4. **Gate 4 (60-Min Guarded Soak — Upgrade to Mixed `c=1 + c=2`):** 60-min soak mixing `c=1` and `c=2` requests (`0` errors, flat `< 32,300 MiB`, `0.0 MiB` `VmSwap`, `0` drift).
  5. **Commit BEFORE final Release build** so `build-info.cpp` matches clean `HEAD` SHA (no `-dirty`), freeze `builds/mistral5-nano-opt17-rc1/bin/`, export `patches/opt17/` (`69+` patches off `cbe12fcef`) with verified `git am --3way` tree-SHA match, tag `mistral5-nano-opt17-rc1`, and **delete temporary `llama.cpp/`, `build-vk/`, `.venv-build/`, and `/tmp` artifacts** on DISIRI.
- **If certification bar is NOT met:** Delete temporary `llama.cpp/`, `build-vk/`, `.venv-build/`, keep `builds/mistral5-nano-opt16-rc1/bin/` untouched, and document all profiling findings in `handoff/PHASE19_REPORT.md`.
- Write **`handoff/PHASE19_REPORT.md`** with an **UNAPPLIED** proposed `/home/<user>/.config/llama-swap/config.yaml` diff (if `opt17-rc1` certifies or ITL flags change).

---

## 5. Starting Commands (Step 0 Zero-Build Diagnostics on DISIRI)

```bash
# 1. Verify card1 idle (< 500 MiB; note live :8000 has ttl=600 — wait for auto-unload if warm!)
ssh -o BatchMode=yes disiri '
  VRAM=$(cat /sys/class/drm/card1/device/mem_info_vram_used)
  echo "card1 VRAM used: $((VRAM / 1048576)) MiB"
  ps -eo pid,comm,args | grep -E "llama-server|llama-swap" | grep -v grep || true
'

# 2. Zero-build long-context decode + small-chunk prefill sweep on frozen opt16-rc1
ssh -o BatchMode=yes disiri 'set -euo pipefail
  cd /home/<user>/Projects/mistral5-nano-r9700-opt
  BIN=builds/mistral5-nano-opt16-rc1/bin
  MODEL=/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf
  mkdir -p runs/phase19/diag_opt16

  echo "=== Long-context decode (d=0, 8192, 16384, 32768, 49152) ==="
  for d in 0 8192 16384 32768 49152; do
    env LD_LIBRARY_PATH="$BIN" "$BIN/llama-bench" -m "$MODEL" -ngl 99 -dev Vulkan1 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 128 -d "$d" -r 3
  done | tee runs/phase19/diag_opt16/bench_longctx_decode.txt

  echo "=== Small-chunk prefill (b/ub=64, 128, 256, 512, 1024 at d=0 & d=16384) ==="
  for d in 0 16384; do
    for b in 64 128 256 512 1024; do
      env LD_LIBRARY_PATH="$BIN" "$BIN/llama-bench" -m "$MODEL" -ngl 99 -dev Vulkan1 -fa 1 -ctk q8_0 -ctv q8_0 -b "$b" -ub "$b" -p 2048 -n 0 -d "$d" -r 3
    done
  done | tee runs/phase19/diag_opt16/bench_smallchunk_prefill.txt

  echo "=== Concurrent PERF_LOGGER: d=32768 decode & n=64/128/256 prefill ==="
  env LD_LIBRARY_PATH="$BIN" GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_CONCURRENT=1 \
    "$BIN/llama-bench" -m "$MODEL" -ngl 99 -dev Vulkan1 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 16 -d 32768 -r 1 \
    > runs/phase19/diag_opt16/conc_d32768_tg16.txt 2>&1
  for n in 64 128 256; do
    env LD_LIBRARY_PATH="$BIN" GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_CONCURRENT=1 \
      "$BIN/llama-bench" -m "$MODEL" -ngl 99 -dev Vulkan1 -fa 1 -ctk q8_0 -ctv q8_0 -b "$n" -ub "$n" -p "$n" -n 0 -d 16384 -r 1 \
      > "runs/phase19/diag_opt16/conc_d16384_pp${n}.txt" 2>&1
  done
'
```
*(Remember: `GGML_VK_PERF_LOGGER=1` MUST be set alongside `GGML_VK_PERF_LOGGER_CONCURRENT=1`, and `llama-bench` does NOT run `LMHEAD_SCREEN` or `c=2` decode — follow up immediately with a short `:18080` `c=2` dual-request `PERF_LOGGER_CONCURRENT=1` capture!)*

---

## 6. Operational Invariants & Do-Not-Retry Reminders

- **Live `:8000` Safety (CRITICAL):** Live `fleet-inference.service` (`:8000`) serves `mistral5-nano-max` on `opt16-rc1` (`--reasoning-budget 16384`, `ttl: 600`).
  - **Never** modify `/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/stack/litellm/config.yaml`, `/home/<user>/.hermes/`, or kill/restart `:8000` without explicit sign-off.
  - **Never** run blind `pkill -x llama-server` — track and terminate ONLY your `:18080` test PID, and enforce `card1` idle `< 500 MiB` before every GPU run.
  - **0** external `llama.cpp` pushes or PRs; push only to `origin` (`anpao47/mistral5-nano-r9700-opt`) if asked.
- **Preservation:** Never overwrite/delete `builds/mistral5-nano-opt16-rc1/`, `builds/mistral5-nano-opt15-rc1/`, `/home/<user>/Models/mistral5-nano/{gsq-rco,ud-iq2-xxs,mmproj}/`, `/home/<user>/.config/llama-swap/config.yaml.bak-*`, or anything under `/home/<user>/Projects/Qwen4_35B_A3B Optimization/` (`PYTHONDONTWRITEBYTECODE=1` / `sys.dont_write_bytecode = True`).
- **Hardware invariants:** Enforce `peak_vram_mib < 32,300.0`, per-process `VmSwap == 0.0 MiB`, and `card1` idle `< 500 MiB` after exit.
- **Do-Not-Retry Reminders (Updated Through Phase 18):**
  - No dense `IQ3_S`/`IQ3_XXS` zero-LDS `MUL_MAT_VEC`, no `4 KiB f16` LDS or `f16vec2` packed FMA, no `mul_mat_vecq` (`Q8_1`) on dense `IQ3` without multi-slot ring verification, no `F16` MoE router, no Wave32 `MMID` on `IQ3_XXS`/`IQ3_S` (`gfx1201` native Wave64 generic `mul_mat_vec_id` beat it by `+1.27 t/s`), no zero-LDS `IQ2_XS` (`+7.3 us` slower than `4 KiB` LDS), no `18A-1b` non-bit-exact `IQ4_XS` `n=1` F32 switch unless bar met.
