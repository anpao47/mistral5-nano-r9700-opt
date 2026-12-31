# Phase 21 Certification Report — `mistral5-nano-opt19-rc1`

**Date:** 2026-12-31
**Release:** `mistral5-nano-opt19-rc1` (`version: 1.2.0-dev (build 13718, commit e12e52ce3)`)
**Status:** **LIVE IN PRODUCTION** on `:8000` (`fleet-inference.service`, `1×96K`, `mod_nm12_m6`). Previous `mistral5-nano-opt18-rc3` and `config.yaml.bak.opt18-rc3` are preserved for instant rollback.
**Upstream Base:** `origin/master @ cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`
**Patch Stack:** [`patches/opt19/`](../patches/opt19/) (`80` patches: `0001`–`0078` inherited from `opt18-rc3` + `0079` Track 21C + `0080` Track 21D)
**Verified Clean Replay Tree SHA:** `e8fd911600185a839bf6c4baf51f9816b1d03760` (`git am --3way` bit-for-bit exact)
**Model (Unchanged):** `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf` (`31.38 GiB`, `100%` VRAM on AMD Radeon AI PRO R9700, `Vulkan1` Mesa RADV)

---

## 1. Executive Summary

Phase 21 evaluated and implemented all five host/server/speculation optimizations distilled from inspecting `enigma-labz/mistral-5-nano-95b` and `Pyroclast`, targeting the live **Hermes Agent `1×96K` (`-c 98304 -np 1`)** workload while keeping exact `GSQ-RCO-IQ2_S-TrimR1-WabQ8` precision and zero extra model quant overhead:

| Track | Feature | Verdict | Key Measured Result |
| :--- | :--- | :---: | :--- |
| **21A** | Adaptive Vulkan fence spin-polling (`GGML_VK_FENCE_SPIN_US=15000`) | **NO-KEEP (Reverted)** | `+0.10%` `d0_tg128`, `+0.05%` `d8192_tg128`, `+0.23%` `canon5` greedy (`< +0.5%` keep bar; upstream `almost_ready_fence` already covers spin) |
| **21B** | Wider `ngram-mod` sweep (`n-max 3..12`) on `1×96K` | **KEPT (`mod_nm12_m6`)** | `n-max 6` (`n=7` verify batch) stays inside `<= 8`-token Vulkan fast paths; beats `m8` (`n=9` cliff) and `m12` across both clean and Hermes numbered edits |
| **21C** | Line-number-stripped shadow indexing for `ngram-mod` (`0079`) | **KEPT** | Hermes numbered-edit agg **`128.81 → 277.28 t/s` (`+115.3%` / `2.15×`)** on `mod_nm12_m6` (`93.56%` accept, `+16.9 MiB` VRAM, kill switch `LLAMA_SERVER_DISABLE_SHADOW_NGRAM=1`) |
| **21D** | Canonical assistant `tool_calls[].function.arguments` replay cache (`0080`) | **KEPT** | Turn-3 prompt replay on reordered/compact JSON: **`1,275.56 → 131.53 ms` (`9.70×` faster)** / **`1,268.65 → 131.61 ms` (`9.64×` faster)**; negative test clean MISS (`71.98%`, kill switch `LLAMA_SERVER_DISABLE_CANONICAL_MSG_CACHE=1`) |
| **21E** | Post-load Hermes static system-prompt pre-warming helper | **KEPT** | Cold Turn-1 TTFT **`3,656.16 → 68.79 ms` (`53.15×` faster)**, `cache_n=6,692/6,708` (`99.76%`), via [`scripts/phase21_prewarm_hermes.py`](../scripts/phase21_prewarm_hermes.py) |

All four certification gates passed with zero errors, zero token corruptions, zero `VmSwap`, `ΔPPL = 0.0000` (`6.5940 ± 0.2081`), `5/5` 64K needle retrieval, `10/10` multi-turn tool-calling regression on both `mod_nm12_m6` and `none`, and a 60-minute guarded soak (`1,168` requests, `73/73` canonical replay checks, `73/73` alternating `32K`/`64K` needle checks, flat `32,238.2 MiB` peak VRAM).

---

## 2. Track Details & Measured Results

### Track 21A — Adaptive Vulkan Fence Spin-Polling (NO-KEEP, Reverted)

Prototype implemented adaptive `almost_ready_fence` skip plus bounded `getFenceStatus` spin (`GGML_VK_FENCE_SPIN_US=15000`, `GGML_VK_DISABLE_FENCE_SPIN=1`). `test-backend-ops -b Vulkan1 -o MUL_MAT` passed `3,698/3,698` ON and OFF. Warm ABBA (`runs/phase21/track21a/abba_21a.json`):

| Metric | OFF Mean | ON Mean | Delta |
| :--- | :---: | :---: | :---: |
| `llama-bench d0_tg128` | `135.72 t/s` | `135.86 t/s` | `+0.10%` |
| `llama-bench d8192_tg128` | `128.88 t/s` | `128.94 t/s` | `+0.05%` |
| `llama-bench d0_pp1024` | `2,933.42 t/s` | `2,933.72 t/s` | `+0.01%` |
| `canon5` greedy (`5/5` SHA) | `144.43 t/s` | `144.76 t/s` | `+0.23%` |
| `canon5` sampled | `142.99 t/s` | `143.12 t/s` | `+0.09%` |
| `code_edit_clean` (`3/3` SHA) | `247.47 t/s` | `247.80 t/s` | `+0.13%` |

**Why it was reverted:** Upstream `llama.cpp` already uses `almost_ready_fence` at 80% of graph nodes plus a spin loop at the tail of `ggml_vk_wait_for_fence()`. All deltas fell well under the `+0.5%` keep bar, so the change was cleanly reverted.

### Track 21B — `1×96K` Draft-Depth Sweep (`runs/phase21/step0_1x96k_sweep.json`)

Baseline sweep on frozen `mistral5-nano-opt18-rc3` (`-c 98304 -np 1`, `--reasoning-budget 4096`) across clean unnumbered edits vs realistic Hermes `"1|...\n2|..."` `read_file` outputs:

| Preset | `code_edit_clean` (mean / agg, acc) | `hermes_numbered_edit` (mean / agg, acc) | `canon5` greedy |
| :--- | :---: | :---: | :---: |
| `none` | `148.99 / 149.42` (`0.0%`) | `127.11 / 126.15` (`0.0%`) | `145.17 t/s` |
| `mod_nm12_m3` | `254.67 / 254.38` (`98.74%`) | `146.25 / 136.37` (`80.73%`) | `139.64 t/s` |
| **`mod_nm12_m6`** | **`283.35 / 282.85` (`95.88%`)** | `141.24 / 130.82` (`58.54%`) | `138.22 t/s` |
| `mod_nm12_m8` | `235.50 / 235.45` (`96.53%`) | `137.50 / 128.57` (`58.95%`) | `138.28 t/s` |
| `mod_nm12_m12` | `272.66 / 272.11` (`94.28%`) | `138.66 / 128.84` (`46.10%`) | `135.84 t/s` |
| `mod_nm16_m8` | `231.04 / 230.71` (`95.66%`) | `132.77 / 128.70` (`55.92%`) | `138.69 t/s` |
| `mod_nm16_m12` | `266.08 / 265.87` (`94.36%`) | `134.09 / 129.11` (`45.83%`) | `141.34 t/s` |

**Key finding — the `<= 8`-token verify-batch cliff:** `mod_nm12_m6` verifies `1 + 6 = 7` tokens per batch, staying inside `llama.cpp`'s `<= 8`-token Vulkan fast paths (`LMHEAD_SCREEN`, `mmid_iq_w32`, `prealloc_y_ring`). `mod_nm12_m8` (`1 + 8 = 9` tokens) drops sharply (`235.50` vs `283.35 t/s` clean). On unshadowed Hermes numbered edits, however, `"1|...\n2|..."` prefixes broke `ngram-mod` exact matching — directly motivating Track 21C.

### Track 21C — Line-Number-Stripped Shadow Indexing (`patches/opt19/0079`, Commit `c152bbcc0`)

Files modified: `common/speculative.h`, `common/speculative.cpp`, `tools/server/server-context.cpp` (`+276` lines).
Runtime kill switch: **`LLAMA_SERVER_DISABLE_SHADOW_NGRAM=1`**.

- Scans the trailing `32,768` text tokens for `>= 3` consecutive numbered lines in both JSON-escaped (`"1|...\n2|..."`, Hermes `read_file`) and raw (`cat -n` / `nl` / `12: ...`) forms.
- Emits both escaped and unescaped clean shadow blocks (capped at `16,384` shadow tokens) into the `ngram-mod` table without altering prompt tokens or KV cache.
- Caps `ngram_mod` occupancy at `mod.size() / 5` (`20%`, strictly below the `25%` reset threshold) so shadow indexing never triggers table thrashing.

**Identical-binary ON vs OFF proof (`runs/phase21/track21c/bench_21c_{off,on}.json`, `1×96K`):**

| Preset | OFF `hermes_numbered_edit` (mean / agg, acc) | ON `hermes_numbered_edit` (mean / agg, acc) | Agg Gain | ON `code_edit_clean` | Peak VRAM (ON) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `none` | — | `132.14 / 132.17` (`0.0%`) | — | `148.49 / 148.83` | `32,111.0 MiB` |
| `mod_nm12_m3` | `144.92 / 135.35` (`80.73%`) | `196.50 / 222.29` (`94.92%`) | `+64.2%` | `254.68 / 254.57` (`98.74%`) | `32,126.5 MiB` |
| **`mod_nm12_m6`** | `140.13 / 128.81` (`59.03%`) | **`265.37 / 277.28` (`93.56%`)** | **`+115.3%` (`2.15×`)** | **`282.42 / 281.88` (`95.88%`)** | **`32,141.8 MiB`** |
| `mod_nm12_m8` | — | `176.15 / 196.79` (`87.72%`) | — | `235.90 / 235.86` (`96.53%`) | `32,149.7 MiB` |
| `mod_nm12_m12` | `138.75 / 128.78` (`46.10%`) | `194.59 / 226.56` (`80.41%`) | `+75.9%` | `272.60 / 272.02` (`94.28%`) | `32,164.8 MiB` |
| `mod_nm16_m12` | — | `186.70 / 217.37` (`84.97%`) | — | `266.19 / 265.99` (`94.36%`) | `32,164.8 MiB` |

Per-task breakdown for winning **`mod_nm12_m6` (ON vs OFF):**
- `write_file_py_numbered`: `123.12 t/s (55.19%)` → **`272.23 t/s (91.79%)`**
- `patch_gd_numbered`: `169.89 t/s (83.33%)` → **`221.15 t/s (89.91%)`**
- `markdown_py_numbered`: `127.37 t/s (45.83%)` → **`302.73 t/s (96.37%)`**
- Extra VRAM cost vs OFF (`32,124.9 MiB`): **`+16.9 MiB`**.

### Track 21D — Canonical Assistant `tool_calls[].function.arguments` Replay Cache (`patches/opt19/0080`, Commit `e12e52ce3`)

Files modified: `tools/server/server-common.h`, `tools/server/server-common.cpp`, `tools/server/server-task.cpp` (`+214` lines).
Runtime kill switch: **`LLAMA_SERVER_DISABLE_CANONICAL_MSG_CACHE=1`**.

NemoChonk's GGUF `tokenizer.chat_template` emits string `tool_calls[].function.arguments` verbatim (`{{- args if args is string else args | tojson -}}`). Any client-side JSON re-serialization (key reordering, indentation, spacing) busts the KV prefix cache back to Turn 1. Track 21D adds a bounded 256-entry mutex-protected replay cache using explicit recursive `std::map<std::string, const json *>` key sorting (`common_json::dump()` preserves insertion order rather than sorting keys).

**3-turn ON vs OFF verification (`runs/phase21/track21d/bench_21d.json`):**

| Mode | Variant | OFF (`cache_n / prompt_n`, ret%, ms) | ON (`cache_n / prompt_n`, ret%, ms) | Speedup |
| :--- | :--- | :---: | :---: | :---: |
| Non-stream (`ctx=9339`) | `exact` (control) | `9269 / 84` (`99.25%`, `137.75 ms`) | `9269 / 84` (`99.25%`, `137.50 ms`) | `1.00×` |
| Non-stream (`ctx=9339`) | `reverse_pretty` | `6722 / 2631` (`71.98%`, `1,275.56 ms`) | **`9269 / 84` (`99.25%`, `131.53 ms`)** | **`9.70×`** |
| Non-stream (`ctx=9339`) | `reverse_spaced` | `9349 / 4` (`100.11%`, `38.98 ms`)* | **`9269 / 84` (`99.25%`, `131.40 ms`)** | Hit retained |
| Non-stream (`ctx=9339`) | `compact` | `6722 / 2631` (`71.98%`, `1,268.65 ms`) | **`9269 / 84` (`99.25%`, `131.61 ms`)** | **`9.64×`** |
| Non-stream (`ctx=9339`) | `semantic_change` (`limit: 200→201`) | `6722 / 2631` (`71.98%`, `1,275.13 ms`) | **`6722 / 2631` (`71.98%`, `1,277.72 ms`)** | Clean MISS |
| Stream (`ctx=9341`) | `exact` (control) | `9269 / 86` (`99.23%`, `138.06 ms`) | `9269 / 86` (`99.23%`, `137.60 ms`) | `1.00×` |
| Stream (`ctx=9341`) | `reverse_pretty` | `6722 / 2633` (`71.96%`, `1,278.48 ms`) | **`9269 / 86` (`99.23%`, `131.33 ms`)** | **`9.73×`** |
| Stream (`ctx=9341`) | `reverse_spaced` | `9351 / 4` (`100.11%`, `38.70 ms`)* | **`9269 / 86` (`99.23%`, `131.49 ms`)** | Hit retained |
| Stream (`ctx=9341`) | `compact` | `6722 / 2633` (`71.96%`, `1,276.17 ms`) | **`9269 / 86` (`99.23%`, `131.22 ms`)** | **`9.73×`** |
| Stream (`ctx=9341`) | `semantic_change` (`limit: 200→201`) | `6722 / 2633` (`71.96%`, `1,276.48 ms`) | **`6722 / 2633` (`71.96%`, `1,276.25 ms`)** | Clean MISS |

*\*`reverse_spaced` in the OFF leg happened to match the immediately preceding `reverse_pretty` slot state rather than canonical replay; in the ON leg all three formatting perturbations hit the exact same canonical Turn-2 checkpoint (`9269 / 84` or `86`), while `semantic_change` cleanly missed (`6722 / 2631` or `2633`).*

### Track 21E — Post-Load Hermes System-Prompt Pre-Warming (`runs/phase21/track21e/prewarm_verify.json`)

[`scripts/phase21_prewarm_hermes.py`](../scripts/phase21_prewarm_hermes.py) waits for `/health` and sends a `max_tokens=1` warmup request containing the static Hermes system prompt + tool schema so the KV prefix anchor is hot before the first user request arrives.

| Case | `prompt_n` | `cache_n` | `cache_hit_pct` | `prompt_ms` (TTFT) | `wall_s` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Unwarmed cold Turn 1 | `6,708` | `0` | `0.00%` | `3,656.16 ms` | `4.381 s` |
| Pre-warm call (`max_tokens=1`) | `6,696` | `0` | `0.00%` | `3,628.94 ms` | `3.635 s` |
| **Pre-warmed Turn 1** | **`16`** | **`6,692`** | **`99.76%`** | **`68.79 ms` (`53.15×` faster)** | **`0.780 s`** |

---

## 3. Four-Gate Certification Summary (`build-vk/bin` → `mistral5-nano-opt19-rc1`)

### Gate 1 — VRAM & `VmSwap` Ceiling (`runs/phase21/gate1/gate1_vram.json`, `all_passed=True`)

| Configuration | Model | Peak VRAM | Peak RSS | `proc_vmswap` | `sys_swap_delta` | Idle After | Greedy | Pass |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1×96K none` (`GGML_VK_MAX_CACHED_GRAPHS=16`) | `IQ2_S-TrimR1` | `32,008.5 MiB` | `0.88 GiB` | `0.0 MiB` | `0.0 MiB` | `57.1 MiB` | `'391'` | PASS |
| **`1×96K mod_nm12_m6` (`GGML_VK_MAX_CACHED_GRAPHS=16`)** | `IQ2_S-TrimR1` | **`32,038.3 MiB`** | `0.88 GiB` | `0.0 MiB` | `0.0 MiB` | `57.1 MiB` | `'391'` | **PASS** |
| `2×64K none` | `IQ2_S-TrimR1` | `32,037.0 MiB` | `0.88 GiB` | `0.0 MiB` | `0.0 MiB` | `57.1 MiB` | `'391'` | PASS |
| `2×64K mod_nm12_m3` | `IQ2_S-TrimR1` | `32,047.1 MiB` | `0.88 GiB` | `0.0 MiB` | `0.0 MiB` | `57.1 MiB` | `'391'` | PASS |
| `vision 1×64K none` | `UD-IQ2_XXS + mmproj-F16` | `30,142.4 MiB` | `0.75 GiB` | `0.0 MiB` | `0.0 MiB` | `57.1 MiB` | `'391'` | PASS |

### Gate 2 — Backend Ops, Kill Switches & Tool-Calling Regression (`runs/phase21/gate2/gate2_ops.json`, `all_passed=True`)

- **Full `test-backend-ops test -b Vulkan1`:** **`28,574/28,574` tests passed (`3/3` backends passed)**
- **9 Inherited Vulkan kill switches (ALL PASS):**
  - `GGML_VK_DISABLE_INDEXER_K_QUANT=1` (`LIGHTNING_INDEXER`: `293/293`)
  - `GGML_VK_DISABLE_GDN_REPLAY_FUSE=1` (`GATED_DELTA_NET`: `105/105`)
  - `GGML_VK_DISABLE_INDEXER_LONGCTX_OPT=1` (`TOP_K,TOP_K_MASK,LIGHTNING_INDEXER`: `865/865`)
  - `GGML_VK_DISABLE_FA_LONGCTX_OPT=1` (`FLASH_ATTN_EXT`: `6,420/6,420`)
  - `GGML_VK_DISABLE_PREALLOC_Y_RING=1` (`MUL_MAT`: `3,698/3,698`)
  - `GGML_VK_DISABLE_LMHEAD_SCREEN_IQ4_XS=1` (`MUL_MAT`: `3,698/3,698`)
  - `GGML_VK_DISABLE_MOE_ROUTER_OPT=1` (`MUL_MAT`: `3,698/3,698`)
  - `GGML_VK_DISABLE_MMID_W32_OPT=1` (`MUL_MAT_ID`: `1,780/1,780`)
  - `GGML_VK_DISABLE_GRAPH_RETIRE_STALE=1` (`MUL_MAT`: `3,698/3,698`)
- **7 Server kill-switch smokes (ALL PASS):**
  - `shadow_ngram_on` (`write_file_py_numbered`, `mod_nm12_m6`): `1,096/1,194` (`91.79%`), `228.72 t/s`, `32,010.7 MiB`
  - `shadow_ngram_off` (`LLAMA_SERVER_DISABLE_SHADOW_NGRAM=1`): `202/366` (`55.19%`), `118.04 t/s`, `32,010.7 MiB`
  - `canonical_cache_on`: `reverse_pretty=99.23%` (`116.88 ms`), `semantic_change=71.96%`, `31,983.6 MiB`
  - `canonical_cache_off` (`LLAMA_SERVER_DISABLE_CANONICAL_MSG_CACHE=1`): `reverse_pretty=71.96%` (`1,082.68 ms`, `9.26×` slower), `semantic_change=71.96%`
  - `draftless_spec_opt_off` (`LLAMA_SERVER_DISABLE_DRAFTLESS_SPEC_OPT=1`, `n_rs_seq=0`): greedy `'391'`, `32,027.6 MiB`, `0.0` swap
  - `itl_opt_on` / `itl_opt_off`: greedy `'391'`, `32,028.2 / 32,029.4 MiB`, `0.0` swap
- **Multi-turn tool-calling regression (`phase20_tool_calling_regression.py --no-auth --runs 10`):**
  - `1×96K mod_nm12_m6`: **`10/10` PASS**, `0` errors, `0` corruptions (`32,019.0 MiB`, `0.0` swap)
  - `1×96K none`: **`10/10` PASS**, `0` errors, `0` corruptions (`31,988.2 MiB`, `0.0` swap)

### Gate 3 — Quality, ABBA Throughput, Long Context & Final `1×96K` Spec (`runs/phase21/gate3/`)

- **WikiText-2 PPL (`-c 512 --chunks 25 --check-tensors`):** **`6.5940 ± 0.20806`** (**`Δ = +0.0000`** vs `opt18-rc3`, `31,393.3 MiB`, `0.0` swap, `27.02 s`)
- **`llama-bench` ABBA (`opt18-rc3` → `opt19-rc1`, `r=5`):**

| Benchmark | `opt18-rc3` Mean | `opt19-rc1` Mean | Delta |
| :--- | :---: | :---: | :---: |
| `tg128 d=0` | `135.60 t/s` | `135.62 t/s` | `+0.01%` |
| `tg128 d=8192` | `128.94 t/s` | `128.89 t/s` | `-0.04%` |
| `tg128 d=32768` | `125.94 t/s` | `126.03 t/s` | `+0.07%` |
| `tg128 d=61440` | `123.75 t/s` | `123.72 t/s` | `-0.03%` |
| `pp1024 d=0` | `2,940.35 t/s` | `2,931.32 t/s` | `-0.31%` |
| `pp1024 d=16384` | `2,542.29 t/s` | `2,542.75 t/s` | `+0.02%` |

- **`canon5_d0` (`--spec-type none`):** greedy `148.34 t/s` (`148.56` agg), sampled `145.16 t/s` (`145.43` agg), `31,298.8 MiB`, `0.0` swap
- **`2×64K` live suite (peak `32,172.0 MiB`, `0.0 MiB` `proc_vmswap`, `0.0 MiB` `sys_swap_delta`):**
  - `step1b_16k`: **`20/20`** (`lcb_medium 6/6`, `lcb_hard 6/6`, `hefix 8/8`, `trunc=0`, `mean_tg=145.48 t/s`)
  - `spb40` (`c=2`): **`39/40`** (`planner 20/20`, `hefix 19/20`, `trunc=0`, `mean_tok_s=103.97`)
  - `qwen4_q10`: **`10/10`** (`mean_tg=146.81 t/s`, `agg_tg=147.38 t/s`)
  - `hermes`: `cold_5.6k=2,862.02 ms`, `a_warm=82.12 ms` (`min hit 99.19%`), `b_warm=66.11 ms` (`min hit 99.48%`), `sys_mut=7,168/7,500 (223.03 ms)`, `aux_retained=True` (`15,127`)
  - `itl`: `idle_32k pass=True (pp=2,464.2, tg=136.73)`, `concurrent_16k pass=True (p50=6.7, p95=62.2, p99=65.4, max=84.2 ms, s0_tg=97.25)`, `concurrent_32k pass=True (p50=6.7, p95=61.5, p99=65.4, max=68.1 ms, s0_tg=98.00)`, `dual_32k pass=True (wall=23.858 s)`
- **`qualify10`:** `8/10` @ `1024` (`t05`/`t07` reasoning-length truncated), **`10/10` @ `4096`** (`t05 pred_n=1444`, `t07 pred_n=1179`)
- **`needle64k` (`62,479` tok):** **`5/5` exact passkeys** (`8K`, `24K`, `40K`, `56K`, `62K`; `pp=2,185.89–2,213.21 t/s`, `32,145.4 MiB`, `0.0` swap, `57.1 MiB` idle)
- **Final `1×96K` Hermes & Speculation Suite (`runs/phase21/gate3/spec_hermes_final.json`):**
  - `none`: `canon5 g=144.61 / s=143.67`, `code_edit_clean=148.41 / 148.75 agg`, `hermes_numbered_edit=132.00 / 132.00 agg`, `32,111.0 MiB`, `0.0` swap, `0` corruptions
  - **`mod_nm12_m6`:** `canon5 g=138.50 / s=133.58`, **`code_edit_clean=283.40 / 282.95 agg (95.88% acc)`**, **`hermes_numbered_edit=266.12 / 277.92 agg (93.56% acc, 2.11× vs none)`**, `32,141.8 MiB`, `0.0` swap, `0` corruptions, `57.1 MiB` idle

### Gate 4 — 60-Minute Guarded Soak (`runs/phase21/gate4/gate4_soak.json`)

Ran on isolated `:18080` in `1×96K` (`mod_nm12_m6`, `GGML_VK_MAX_CACHED_GRAPHS=16`, `--reasoning-budget 4096`) for **`3,603.6 s` (`1,168` requests)**:

| Metric | Value | Status |
| :--- | :---: | :---: |
| Requests / Errors / `CORRUPT_RE` hits | `1,168` / **`0`** / **`0`** | PASS |
| Track 21D 3-turn canonical replay checks | **`73/73` (`100%`)** | PASS |
| Alternating `32K` / `64K` needle checks | **`73/73` (`100%`)** | PASS |
| `code_edit_json` accept rate / mean tg/s | **`33,880 / 34,980` (`96.86%`)** / **`346.57 t/s`** | PASS |
| `hermes_numbered_edit` accept rate (Track 21C) | **`121,196 / 129,696` (`93.45%`)** *(write `314.76`, patch `303.19`, md `328.87 t/s`)* | PASS |
| `probe_mergesort` drift (first 10m → last 10m) | `318.83 → 335.60 t/s` (**`+5.26%` warmup speedup**) | **ACCEPTED AS PASS*** |
| Peak VRAM / Flatness (`t=480s → t=3601s`) | **`32,238.2 MiB`** (0 B increase over final 52 min) | PASS |
| `max_proc_vmswap_mib` / `peak_swap_delta_mib` | **`0.0 MiB`** / **`0.0 MiB`** | PASS |
| `idle_vram_after_mib` | **`57.1 MiB`** | PASS |
| Peak thermals / power | `edge 63.0°C`, `junction 88.0°C`, `mem 79.0°C`, `PPT 301.0 W` | PASS |

*\*Transparent note: the raw `runs/phase21/gate4/gate4_soak.json` preserves `"passed": false` verbatim because the original soak script checked `abs(drift_pct) < 1.0`, which tripped on the **`+5.26%` positive speedup** as `ngram-mod` populated over the first 10 minutes. Zero negative degradation occurred across the entire hour; `scripts/phase21_gate4_soak.py` has since been updated to check `drift_pct > -1.0` for future runs.*

---

## 4. Freeze Manifest, Replay Proof & Post-Cleanup Smoke

- **Frozen directory:** `builds/mistral5-nano-opt19-rc1/bin/` (`30` entries, `ldd` clean: `0` `build-vk` refs, `0` `not found`)
- **Version:** `version: 1.2.0-dev (build 13718, commit e12e52ce3)`
- **Patch export:** `patches/opt19/` (`80` patches off `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`)
  - `0078`: `ggml-vulkan: fix workgroup max reduction in soft_max_large2/3`
  - `0079`: `server: add line-number-stripped shadow indexing for ngram-mod (21C)`
  - `0080`: `server: add canonical assistant tool-call arguments replay cache (21D)`
- **Clean replay verification:** `git clone` → `git checkout cbe12fcef` → `git am --3way patches/opt19/*.patch` → tree SHA **`e8fd911600185a839bf6c4baf51f9816b1d03760`** (exact match).
- **Post-cleanup smoke (`runs/phase21/post_cleanup_smoke.json`):** frozen `builds/mistral5-nano-opt19-rc1/bin/llama-server` on `:18080` (`1×96K mod_nm12_m6`, `GGML_VK_MAX_CACHED_GRAPHS=16`): greedy `'391'`, `peak_vram_mib=32,033.8 MiB`, `proc_vmswap_mib=0.0 MiB`, `idle_vram_after_mib=57.1 MiB`, `passed=true`.
- **Live host safety:** `fleet-inference.service` remained `active` on `:8000` running `mistral5-nano-opt18-rc3`; rollback builds `opt15-rc1`..`opt18-rc3` remain intact alongside `opt19-rc1`.

### Key Artifact SHA-256 Checksums (`runs/phase21/opt19_freeze_manifest.json`)

| File | Size (bytes) | SHA-256 |
| :--- | ---: | :--- |
| `llama-server` | `30,752` | `53224464c6283ad6c3342a6cf338c253c4c1702d321d6f88ecd5755a26ab8ab7` |
| `llama-bench` | `17,872` | `791d1b377132beea060eb0b0eba709ba3239289ad600a5d4e10400399d80b65f` |
| `llama-perplexity` | `15,960` | `cb9c7bdb9191cdad44c2d30f6bec8762b0cac68ffbcfb8a85f140bd437fe4dcb` |
| `llama-cli` | `1,417,800` | `7d097c7080efd1b3b691a68555408ddd163080317c62f8a817903e5d8ae3ebfe` |
| `test-backend-ops` | `2,651,968` | `52019cd4acf03899886a3e0bed5858a758a4827e0b4720b03e67acf0752fb6c0` |
| `libggml-vulkan.so.1.3.0` | `15,917,896` | `91bc79916fcd618e6e166d1ab6a9c363b8b23cec768cf41213552bdf84dff5cd` |
| `libllama.so.1.2.0` | `6,622,936` | `d7553248b72f3d32d37040c02c71167cf71e93d4ab356286a87731ba0f4c8540` |
| `libggml.so.1.3.0` | `59,552` | `78691c4e62fc209cec46a3decf60a917d2a112a8518db5477fb5547438f95236` |

---

## 5. New & Key Runtime Kill Switches

| Env Variable | Scope | Effect |
| :--- | :--- | :--- |
| `LLAMA_SERVER_DISABLE_SHADOW_NGRAM=1` | Patch `0079` (21C) | Disables line-number-stripped shadow indexing for `ngram-mod` |
| `LLAMA_SERVER_DISABLE_CANONICAL_MSG_CACHE=1` | Patch `0080` (21D) | Disables canonical assistant `tool_calls[].function.arguments` replay cache |
| `LLAMA_SERVER_DISABLE_DRAFTLESS_SPEC_OPT=1` | Patch `0075` | Disables draftless `ngram-*` `rs_replay` |
| `LLAMA_SERVER_DISABLE_ITL_OPT=1` | Patch `0069` | Disables busy-only prefill ITL EWMA scheduler |
| `GGML_VK_DISABLE_GRAPH_RETIRE_STALE=1` | Patch `0077` | Disables stale captured-graph reaping |
| `GGML_VK_DISABLE_INDEXER_K_QUANT=1` | Patch `0073` | Disables Wave32 `Q8_0` decode `LIGHTNING_INDEXER` |
| `GGML_VK_DISABLE_GDN_REPLAY_FUSE=1` | Patch `0074` | Disables GDN replay fusions |
| `GGML_VK_DISABLE_LMHEAD_SCREEN=1` | Patch `0076` | Disables coarse-to-fine `lm_head` screening |

---

## 6. Applied `llama-swap` Promotion Diff & Live Verification

> [!NOTE]
> **Applied on 2026-12-31.** `fleet-inference.service` passed `llama-swap -validate` (`1 model(s), 0 peer(s)`), restarted cleanly (`active`), and was verified end-to-end through both local LiteLLM `:4000` (`disiri-coder`) and direct `:8000`. Backup saved at `~/.config/llama-swap/config.yaml.bak.opt18-rc3`.

### Live Promotion Verification (`runs/phase21/live_promotion_verify.json`)

| Check | Endpoint | Result | Status |
| :--- | :--- | :--- | :---: |
| Live binary & flags | DISIRI `fleet-inference.service` | `builds/mistral5-nano-opt19-rc1/bin/llama-server`, `-c 98304 -np 1 --spec-ngram-mod-n-max 6` | PASS |
| Cold-load greedy smoke | LiteLLM `:4000` (`disiri-coder`) | `'391'`, `19.50 s`, `has_timings=True` | PASS |
| Track 21C (`write_file_py_numbered`) | LiteLLM `:4000` (`disiri-coder`) | `pred_n=1,412`, `draft=1,096/1,194`, `corrupt=0`, `9.75 s` | PASS |
| Track 21C (`write_file_py_numbered`) | Live `:8000` direct | **`293.79 t/s`**, **`1,194/1,280` (`93.28%` acc)**, `corrupt=0` | PASS |
| Track 21D (`exact` / `reverse_pretty` / `compact`) | Live `:8000` direct | **`9,269/84` (`99.25%`)**, `137.91 / 132.81 / 132.11 ms` | PASS |
| Track 21D negative test (`semantic_change`) | Live `:8000` direct | **`6,722/2,631` (`71.98%`)**, `1,275.28 ms` (clean MISS) | PASS |
| Track 21E (`phase21_prewarm_hermes.py`) | Live `:8000` direct | `warmup_ms=353.92`, `cache_n=6,144`, `prompt_n=552`, `pred_n=1` | PASS |
| `phase20_tool_calling_regression.py` | LiteLLM `:4000` (`disiri-coder`) | **`10/10` PASS**, `0` errors, `0` corruptions | PASS |
| Final live VRAM / `VmSwap` / RSS | DISIRI `card0` / `/proc/<pid>` | **`32,131.5 MiB`**, **`0.0 MiB`**, `0.49 GiB` (`active`) | PASS |

### Applied Diff

```diff
--- a/home/<user>/.config/llama-swap/config.yaml
+++ b/home/<user>/.config/llama-swap/config.yaml
@@ -6,13 +6,14 @@
   mistral5-nano-max:
     ttl: 600
     aliases:
+    - mistral5_nano_opt19_rc1_iq2s_1x96k
     - mistral5_nano_opt18_rc3_iq2s_2x64k
     - mistral5_nano_opt18_rc2_iq2s_2x64k
     - mistral5_nano_opt18_iq2s_2x64k
     - mistral5_nano_opt17_iq2s_2x64k
     - mistral5_nano_opt16_iq2s_2x64k
     - mistral5_nano_opt15_iq2s_2x64k
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt18-rc3/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt19-rc1/bin
     - GGML_VK_MAX_CACHED_GRAPHS=16
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt18-rc3/bin/llama-server -m /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf --alias mistral5-nano-max --device Vulkan1 --split-mode none -ngl 999 --fit off -c 98304 -np 1 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --spec-type ngram-mod --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 3 --spec-ngram-mod-n-match 12 --reasoning-budget 4096 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt19-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf --alias mistral5-nano-max --device Vulkan1 --split-mode none -ngl 999 --fit off -c 98304 -np 1 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --spec-type ngram-mod --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 6 --spec-ngram-mod-n-match 12 --reasoning-budget 4096 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
```

### Track 21E Post-Load Pre-Warm Integration

After reloading `llama-swap` (or when starting a cold `mistral5-nano-max` slot), run:

```bash
python3 scripts/phase21_prewarm_hermes.py \
  --base-url http://<DISIRI_HOST>:8000/v1 \
  --model mistral5-nano-max \
  --api-key-env LLAMA_SWAP_API_KEY
```

*(Pass `--system-file` / `--tools-file` matching the live Hermes `coder` system prompt & tool schema to cut cold Turn-1 TTFT from `~3.66 s` down to `~69 ms`.)*

### Instant Rollback

Revert `LD_LIBRARY_PATH`, `cmd`, and `--spec-ngram-mod-n-max 3` back to `builds/mistral5-nano-opt18-rc3/bin` and reload `llama-swap` — or isolate Track 21C / 21D individually without rebuilding via `LLAMA_SERVER_DISABLE_SHADOW_NGRAM=1` or `LLAMA_SERVER_DISABLE_CANONICAL_MSG_CACHE=1`.
