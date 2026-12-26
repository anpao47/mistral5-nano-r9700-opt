# Phase 20 Handoff — Long-Context `c=2` Audit, Quantized `LIGHTNING_INDEXER` K-Cache, Draftless Agentic Speculation & Patch-Stack Rebase (`mistral5-nano-max`)

**Date:** 2026-12-26  
**Target host:** DISIRI (`AMD Radeon AI PRO R9700`, `Vulkan1` / `RADV GFX1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `fp8: 1`, `bf16: 1`, `warp size: 64`, `65,536 B` LDS/CU)  
**Active live production release:** **`mistral5-nano-opt17-rc1`**  
- **Frozen binaries on DISIRI:** `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt17-rc1/bin/` (`66M`, `llama.cpp` commit `9660514eac00c1d83c816c64133575ab7516089c`, build `13710`, tree `1ceb73efcbfc813c501e08d0f94a2d83f40a1928`, `72` patches in `patches/opt17/` off `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`, clean `git am --3way` replay verified).  
- **Prior frozen releases (preserved untouched for rollback):**  
  - `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt16-rc1/bin/` (`68` patches, `a08983334`)  
  - `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin/` (`64` patches)  
- **Live config backup (pre-`opt17` cutover):** `/home/<user>/.config/llama-swap/config.yaml.bak-opt16-pre-opt17-20261226` (mode `600`).  
- **Live `:8000` `fleet-inference.service` (`llama-swap`):** Serving `mistral5-nano-max` (`NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf`, `31.38 GiB`, `95.19 B`, `2×64K`, `-c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified -b 1024 -ub 1024 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 16384`, `ttl: 600`; alias `mistral5_nano_opt17_iq2s_2x64k` plus retained `opt16`/`opt15` aliases).  
  - Live warm VRAM: **`32,021.6 MiB`** (`VmSwap: 0 kB`), leaving **`~278 MiB`** under the `< 32,300 MiB` cap (`~66 MiB` under the Gate 4 soak peak of `32,233.8 MiB`).  
- **Available models on DISIRI (`/home/<user>/Models/mistral5-nano/`):**
  - `gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf` (`32G`, production)
  - `ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`25G`, vision reserve)
  - `mmproj/mmproj-F16.gguf` (`3.2G`, vision projector)
  - *(No external `~3.3 GiB` MTP draft model is co-resident with `IQ2_S-TrimR1-WabQ8` at `2×64K` — it exceeds `32,300 MiB` and is uncalibrated for `IQ2_S-TrimR1-WabQ8`.)*
- **Verified `opt17-rc1` baseline (`handoff/PHASE19_REPORT.md`):**
  - `c=1, d=0`: `canon5 d0` **`148.36 t/s` greedy / `143.60 t/s` sampled**; `llama-bench d0_tg128` **`138.84 t/s`**, `d8192_tg128` **`130.65 t/s`**; WT-2 PPL **`6.5940 ± 0.20806`** (`ΔPPL = 0.0000` vs `opt16-rc1`); `step1b_16k` **`18/20`** (`trunc=0, mean_tg=145.42`), `spb40` **`39/40`** (`trunc=0, mean_tok_s=103.83`), `qwen4_q10` **`10/10`** (`mean_decode=146.95`), `qualify10` **`8/10 @ 1024` + `2/2 @ 4096`**, `hermes` `aux_retained=True`.
  - Long-context warm ABBA (`-n 128 -r 5`, `opt17` vs `opt16`): `d=0` **`135.37`** (`-0.14%`), `d=8192` **`128.99`** (`-0.10%`), `d=16384` **`129.55`** (`+0.86%`), `d=32768` **`127.08`** (`+1.55%`), `d=49152` **`124.83`** (`+2.78%`), `d=61440` **`123.42`** (`+3.71%`).
  - `PERF_LOGGER_CONCURRENT=1` at `d=49152`: **`LIGHTNING_INDEXER` = `466.84 us/step`** (`8 × 58.36 us`) — now the single largest long-context op, exceeding combined `TOP_K + TOP_K_MASK + FLASH_ATTN_EXT` (**`406.40 us/step`**). At `d=32768`: `LIGHTNING_INDEXER` = **`344.04 us/step`** (`8 × 43.01 us`) vs combined **`384.56 us/step`**.
  - `c=2` warm ABBA (`d=0`): greedy stream **`108.84 t/s`** / agg **`216.00 t/s`**, sampled stream **`106.35 t/s`** / agg **`212.51 t/s`**.
  - Concurrent ITL (`runs/phase19/gate3/itl.json`): `idle_32k` **`2,459.24 / 135.32 t/s`**, `concurrent_16k` **`p99=65.74 ms, max=84.87 ms, s0_tg=97.03, s1_pp=903.88`**, `concurrent_32k` **`p99=65.53 ms, max=68.47 ms, s0_tg=97.76, s1_pp=1,317.91`**, `dual_32k` **`24.149 s`** (`0` stalls `> 200 ms`).
  - Gate 4 60-min mixed `c=1 + c=2` soak: `3,604.3 s`, `2,426` requests, `485` `c=2` waves, `0` errors, `drift=+0.047%`, `peak_vram=32,233.8 MiB`, `max_proc_vmswap=0.0 MiB`.
- **Disk state on DISIRI:** Clean (temporary `llama.cpp/`, `build-vk/`, `.venv-build/`, and `/tmp/p19_*` deleted at end of Phase 19).

---

## Recommended Execution Order & Rationale (All Four Options)

After `opt17-rc1`, raw `c=1 d=0` decode (`~148.4 t/s`) and small-chunk prefill (`~87%` HBM BW floor on `128x32x32` `MMID_PREFILL`) are near R9700 roofline, and `TOP_K + TOP_K_MASK + FLASH_ATTN_EXT` just fell `-33%` to `-43%`. Phase 20 covers **all four** remaining options in strict **dependency-driven order**:

| Phase 20 Order | Option | Track | Why Here? |
| --- | --- | --- | --- |
| **Step 0** | Zero-build baseline | — | Fast read-only/frozen `opt17-rc1` profiling, `indexer.k` tensor inspection, built-in n-gram screen, and upstream diff survey before cloning/building anything. |
| **1st — Track 20A** | Option 3 (Long-context `c=2` & Hermes audit) | Fast gated audit | **Zero build upfront.** Establishes the `c=2 @ d=16K/32K` baseline *before* kernel edits, confirms `opt17`'s `q->ne[1] <= 8` `TOP_K → FA` bypass fires cleanly at `c=2` deep context, and measures exact `LIGHTNING_INDEXER` cost at `c=2 @ 32K`. Closed immediately as verified diagnostic unless a bug or `>= 300 us/step` `c=2`-only hotspot appears. |
| **2nd — Track 20B** | Option 1 (FP8 / `Q8_0` `LIGHTNING_INDEXER` K-cache) | Core kernel + VRAM unlock | Attacks the #1 remaining long-context bottleneck (**`466.84 us/step`** at `d=49K` for `c=1`, ~2× at `c=2`) for Hermes's 64K minimum context window **AND** frees `~128–384 MiB` VRAM under the `32,300 MiB` cap — creating the exact VRAM headroom Track 20C needs for speculative `n_rs_seq` GDN state snapshots. |
| **3rd — Track 20C** | Option 2 (Draftless agentic / code-edit speculation) | Highest tok/s multiplier | Zero-weight prompt-lookup / n-gram speculation (`IQ2_S-TrimR1-WabQ8` cannot fit an external `~3.3 GiB` MTP draft model at `2×64K`), multiplying effective tok/s on code edits, patches, tool calls, and multi-turn Hermes echoes while leveraging VRAM freed by Track 20B. |
| **4th — Track 20D** | Option 4 (Upstream rebase / patch-stack consolidation) | Hygiene & future-proofing | Executed **last** (before certification) so upstream churn never confounds 20A/20B/20C A/B measurements. Either rebases the proven stack onto a newer pinned upstream commit (if Step 0 shows high-value gains) or consolidates redundant fixup patches on `cbe12fcef` with identical `tree_sha`. |
| **Final — Track 20E** | Certification (`mistral5-nano-opt18-rc1`), cleanup & report | Release gate | Gates 1–4, clean `HEAD` Release rebuild, freeze, `patches/opt18/` export + replay verification, cleanup, and `handoff/PHASE20_REPORT.md` with **UNAPPLIED** config diff. |

*(Note on Option 3 vs Hermes 64K: because `mistral5-nano-max` already runs `-c 131072 -np 2`, Hermes's 64K minimum still permits `c=2` concurrent 64K agents. Keeping Option 3 as a fast Step 0 / 20A diagnostic rather than a heavy kernel track avoids wasting build cycles on an already-optimized asymmetric path while still catching any real `c=2 @ 32K` regression before editing kernels.)*

---

## Step 0 — Zero-Build Diagnostics, Tensor Audit & Upstream Survey (MANDATORY FIRST)

Wait for `card1` idle (`< 500 MiB` — live `:8000` has `ttl: 600`; **never** kill/disturb `:8000`!), then collect all Phase 20 gating data on frozen `builds/mistral5-nano-opt17-rc1/bin/`:

1. **`c=2` long-context baseline (`d=16K / 32K`) + `PERF_LOGGER_CONCURRENT=1`:**
   - Capture exact `us/step` of `LIGHTNING_INDEXER`, `TOP_K + TOP_K_MASK + FLASH_ATTN_EXT` (verify `q->ne[1] <= 8` bypass fires at `n=2`), `GDP_GDN_R3`, and total step time for two concurrent slots at `d=16384` and `d=32768` on `:18080`.
2. **`indexer.k` cache type & VRAM footprint inspection:**
   - Capture `llama-server` startup tensor/KV allocation log (`-c 131072 -np 2 -ctk q8_0 -ctv q8_0`) to confirm exact `type`, dims, layer count (`8`), and total MiB used by `indexer` K buffers at `2×64K`.
3. **Zero-code built-in draftless speculation screen:**
   - Test `opt17-rc1`'s built-in `--spec-type ngram-simple`, `ngram-mod`, and `ngram-cache` (conservative `--draft-min 4 --draft-max 6`) on `:18080` at `2×64K` against: (a) a short code-edit/refactor prompt, (b) `canon5 d0`, recording acceptance rate, effective tok/s, `peak_vram_mib`, and `VmSwap` (to expose `n_rs_seq` GDN snapshot overhead).
4. **Upstream `llama.cpp` diff survey (read-only):**
   - Check upstream `llama.cpp` `HEAD` and commit log since `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4` for Vulkan/RDNA4 (`gfx1201`), `LIGHTNING_INDEXER`, sparse `FLASH_ATTN_EXT`, `nemochonk`, `GATED_DELTA_NET`, speculative/prompt-lookup, or server ITL scheduler commits that could either help or supersede any of our `72` patches.
5. **Read-only live `:8000` `/metrics` & journal snapshot:**
   - Check `journalctl --user -u fleet-inference.service` for recent prompt depth, concurrency, and cache-hit distributions from real Hermes sessions.

**Gate out of Step 0:** Only bootstrap `llama.cpp` (`patches/opt17/` off `cbe12fcef`, verified tree SHA `1ceb73efcbfc813c501e08d0f94a2d83f40a1928`, branch `mistral5-nano-opt18`) + lightweight `uv` `cmake`/`ninja` `.venv-build` (no ROCm) + `build-vk` if at least one of Track 20A/20B/20C/20D clears its Step 0 entry gate.

---

## 1. Track 20A — Long-Context `c=2` (`d=16K–48K`) & Hermes Live Slot Audit *(Option 3)*

**Goal:** Verify (not blindly rewrite) `opt17-rc1` under concurrent deep-context Hermes traffic before modifying kernels.

- **Checks:**
  1. Confirm `ggml_vk_build_tkm_fa_bypass_plan` (`0072`) activates cleanly for `n=2` (`q->ne[1] <= 8`) at `d=16384` and `d=32768`, with zero fallback to unoptimized `TOP_K_MASK` + `fa_sparse_compact`.
  2. Measure `c=2` aggregate & per-stream tok/s at `d=16384` and `d=32768` (`2×32K` fits inside `2×64K` with generous margin; spot-check `d=49152` on 1+1 asymmetric slots if relevant).
  3. Confirm Hermes multi-turn + aux call isolation and `dual_32k` / `concurrent_32k` ITL on live `opt17-rc1` flags match Gate 3 (`p99 <= 85 ms`, `stalls > 200 ms == 0`, `aux_retained=True`).
- **Keep / Exit Bar:**
  - **Default expected outcome:** Close as **verified diagnostic** (zero code changes), feeding exact `c=2 @ d=32K` baselines into Track 20B and Gate 3.
  - **Only open a kernel edit** if a bug or **`>= 300 us/step` `c=2`-only recoverable hotspot** (distinct from `LIGHTNING_INDEXER` K reads) is found. Guard any such edit behind `GGML_VK_DISABLE_C2_LONGCTX_OPT=1`.

---

## 2. Track 20B — Quantized (`Q8_0` / RDNA4 `FP8`) `LIGHTNING_INDEXER` K-Cache *(Option 1)*

**Baseline:** `LIGHTNING_INDEXER` takes **`344.04 us/step`** at `d=32768` (`8 × 43.01 us`) and **`466.84 us/step`** at `d=49152` (`8 × 58.36 us`) on `c=1` (scaling roughly linearly with `d` and with active concurrent slots).  
**Why it matters:** On `gfx1201` (`fp8: 1`), `LIGHTNING_INDEXER` is HBM-bandwidth bound on its K-cache scans. Halving K bytes per key (from `F16` → `Q8_0` or `FP8` E4M3) targets **`~180–250 us/step`** savings at `d=49K–64K` (even more at `c=2 @ 32K+`) **AND** frees **`~128–384 MiB`** VRAM at `2×64K` (exact amount confirmed in Step 0!).

### Subtracks
- **20B-0 (Code Audit):** Inspect `llama-kv-cache.cpp`, `src/models/nemochonk.cpp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, and `lightning_indexer_decode_tiled.comp` (`0012`, `0070`) to map how `indexer.k` is allocated, populated (`SET_ROWS` / `CPY`), and indexed during both prefill and decode (`n=1..8`). Check whether `-ctk q8_0` already quantizes `indexer.k` or leaves it `F16`/`F32`.
- **20B-1 (`Q8_0` Indexer K-Cache):** Implement `Q8_0` storage + `Q8_0` decode read path in `lightning_indexer_decode_tiled.comp` (plus prefill compatibility & `SET_ROWS` support). Matches `-ctk q8_0` cleanly and works without extra Vulkan extensions.
- **20B-2 (Conditional RDNA4 `FP8` E4M3 Indexer K-Cache):** Only pursue if `20B-1` leaves clear headroom and `device->fp8` / `VK_EXT_shader_float8` in RADV `gfx1201` enables faster unpack/dot or strictly lower bytes/block than `Q8_0` (`34 B / 32 elems` vs `32 B / 32 elems` + per-tensor/block scale) without hurting top-2048 recall.

### Guardrails & Keep Bar
- **Kill switch:** `GGML_VK_DISABLE_INDEXER_K_QUANT=1` (and clean CLI/env toggle so `F16` default remains testable).
- **TBO:** Full `LIGHTNING_INDEXER` + `SET_ROWS` (`TOP_K,TOP_K_MASK,LIGHTNING_INDEXER` `865/865+`) PASS ON and OFF.
- **Speed:** **`>= +2.5%`** uninstrumented warm ABBA decode at `d=49152` or `d=61440` (and **`>= -180 us/step`** in `PERF_LOGGER_CONCURRENT=1` at `d=49152`), with **`0` `d=0` regression** and **`0` `pp1024` regression**.
- **VRAM:** **`>= 100 MiB` VRAM reduction** at `2×64K` (hard ceiling: `<= 0 MiB` increase, `< 32,300 MiB`, `0.0 MiB` `VmSwap`).
- **Accuracy (CRITICAL — indexer governs top-2048 sparse attention token selection!):** **`|ΔPPL| <= 0.002`** vs `6.5940` **AND** **100% pass on 64K needle-in-a-haystack retrieval** (multiple depths: `8K`, `24K`, `40K`, `56K`, `62K`) plus no regression on `step1b_16k` / `spb40` / `qwen4_q10`.

---

## 3. Track 20C — Draftless Agentic / Code-Edit Speculation *(Option 2)*

**Constraint:** Do **NOT** load an external `~3.3 GiB` MTP draft model alongside `31.38 GiB` `IQ2_S-TrimR1-WabQ8` at `2×64K` — it exceeds `32,300 MiB` and mismatches `IQ2_S-TrimR1-WabQ8` calibration. Track 20C evaluates **zero-weight draftless speculation** (prompt-lookup / n-gram) that preserves full `IQ2_S-TrimR1-WabQ8` quality and fits inside `32,300 MiB` (ideally using the VRAM headroom freed by Track 20B!).

### Subtracks
- **20C-1 (Zero-Code Built-in N-gram Eval & `n_rs_seq` VRAM Budget):**
  - Benchmark built-in `--spec-type ngram-simple`, `ngram-mod`, and `ngram-cache` (sweeping conservative `--draft-min` / `--draft-max`, e.g., `draft-max = 4, 6, 8`) on:
    1. A deterministic **agentic code-edit / refactor / tool-echo suite** (editing 200–500 line files, JSON patching, repeating unchanged code blocks across Hermes turns).
    2. Non-repetitive reasoning (`canon5 d0`, `step1b_16k` sample, `spb40` `c=2`).
  - Measure exact `peak_vram_mib` at `2×64K` — verify how much VRAM `n_rs_seq` GDN recurrent-state snapshots consume per slot × `draft_max` (typically `~30–80 MiB` each; check exact numbers from `llama-server` log!).
- **20C-2 (Strict Prompt-Lookup Fast-Path & Slot/Long-Context Backoff):**
  - Only if built-in n-gram hurts non-repetitive decode (`> 1.0%`), over-allocates `n_rs_seq`, or fails `p99 ITL <= 85 ms`:
    - Adapt the strict trailing-match prompt-lookup logic from `0014`/`0025` (`min_match = 10..12`, `max_draft = 4..8`, automatic backoff when `active_slots > 1` or `pos >= longctx_pos`) to run **standalone without an external MTP draft model**.
    - Verify `GDP_GDN_R3` replay + `GDP_QKV_CONV_SILU` (`0022`/`0052`) handle `n_draft` verification batches cleanly with zero EOS or state-corruption bugs.
  - **Kill switch:** `LLAMA_SERVER_DISABLE_DRAFTLESS_SPEC_OPT=1` (and keep `--spec-type none` cleanly supported as fallback).

### Keep Bar
- **`>= +25%`** effective tok/s on the deterministic code-edit / refactor / tool-echo benchmark (vs non-speculative `opt17-rc1` / `20B`).
- **`<= 1.0%` regression** (target `>= 0%`) on non-repetitive `canon5 d0` and `step1b_16k`.
- **Lossless output parity:** exact greedy match on `canon5 d0` (or `0` accuracy drop on `step1b_16k` and `spb40`).
- **Memory & ITL:** `peak_vram_mib < 32,300.0` at `2×64K`, `0.0 MiB` `VmSwap`, `overlap p99 ITL <= 85 ms`, `stalls > 200 ms == 0`.
- **Note on live config:** Even if Track 20C passes, recommend **opt-in / conservative flags** and keep rollback trivial in the UNAPPLIED proposed `config.yaml` diff.

---

## 4. Track 20D — Upstream `llama.cpp` Rebase & Patch-Stack Consolidation *(Option 4)*

Executed **after** Tracks 20A–20C are proven so upstream changes never confound kernel/speculator A/B results. Choose **one path** based on Step 0's upstream diff survey:

- **Path A — Upstream Rebase (if upstream since `cbe12fcef` has high-value Vulkan/RDNA4/NemoChonk/server/speculative wins or upstreamed equivalents of our patches):**
  1. Pin a specific upstream commit SHA (`new_base_commit`).
  2. Rebase `opt17` (`72` patches) + kept `20A/20B/20C` commits onto `new_base_commit`, cleanly dropping superseded patches.
  3. Prove **`>= 0%` regression** via uninstrumented warm ABBA vs `opt17-rc1` (and `20B`/`20C` pre-rebase build) across `d=0`, `d=49152`, `c=2`, `itl.json`, `prefill_sweep`, and `PPL`.
- **Path B — Patch-Stack Consolidation on `cbe12fcef` (if upstream churn offers minimal benefit or introduces regressions):**
  1. Keep `cbe12fcef` as `base_commit`.
  2. Squash/reorganize superseded intermediate fixups (e.g., overlapping ITL/router/GDN/indexer commits) into clean thematic patches.
  3. Prove **byte-for-byte identical `tree_sha`** (`git diff` empty between pre- and post-consolidation trees!).
- **Mandatory replay gate (both paths):** Export `patches/opt18/` and verify clean `git am --3way` replay onto a fresh clone in `/tmp/p20_replay_verify` matches `tree_sha` exactly.

---

## 5. Track 20E — Conditional Certification (`mistral5-nano-opt18-rc1`), Cleanup & Report

- **Overall Certification Bar:** Certify **`mistral5-nano-opt18-rc1`** if at least one of:
  - **Track 20B** meets `>= +2.5%` at `d=49152/61440` + VRAM reduction (or `<= 0` increase) + `|ΔPPL| <= 0.002` + 100% 64K needle retrieval, **OR**
  - **Track 20C** meets `>= +25%` code-edit spec tok/s with `<= 1.0%` non-edit penalty, lossless parity, and `< 32,300 MiB` VRAM, **OR**
  - **Track 20D** delivers a validated upstream rebase (measurable win or clean sync with `0` regression).
- **If certification bar is met:**
  1. **Gate 1 (VRAM & `VmSwap`):** `mistral5-nano-max` `2×64K d=0`, reserve `mistral5-nano-vision` `1×64K d=0`, **and** (if 20C kept) spec-enabled `2×64K d=0` — all `< 32,300 MiB`, `proc_vmswap == 0.0 MiB`, `sys_swap_delta == 0.0 MiB`, idle after `< 500 MiB`.
  2. **Gate 2 (TBO + Kill Switches):** Full `test-backend-ops -b Vulkan1` (`28,574+/28,574+`, `3/3` backends) + **all new Phase 20 kill switches** (`GGML_VK_DISABLE_INDEXER_K_QUANT`, `LLAMA_SERVER_DISABLE_DRAFTLESS_SPEC_OPT`, `GGML_VK_DISABLE_C2_LONGCTX_OPT` as applicable) + **all 16 inherited `opt17` kill switches**:
     - New in `opt17` (`3`): `GGML_VK_DISABLE_INDEXER_LONGCTX_OPT`, `GGML_VK_DISABLE_FA_LONGCTX_OPT`, `LLAMA_SERVER_DISABLE_ITL_OPT` (live smoke).
     - Inherited from `opt16` (`13` tests across `12` unique env vars; `MOE_ROUTER_OPT` tested on both `MUL_MAT` and `ARGSORT`): `GGML_VK_DISABLE_PREALLOC_Y_RING`, `GGML_VK_DISABLE_MMID_W32_IQ3_NOLDS`, `GGML_VK_DISABLE_MOE_ROUTER_OPT` (`MUL_MAT` & `ARGSORT`), `GGML_VK_DISABLE_IQ3_MATVEC_TPB16`, `GGML_VK_DISABLE_Q8_MATVEC_R2`, `GGML_VK_DISABLE_LMHEAD_SCREEN_IQ4_XS`, `GGML_VK_DISABLE_MOE_DOWN_IQ3`, `GGML_VK_DISABLE_MMID_W32_OPT`, `GGML_VK_DISABLE_FUSED_Q8_1`, `GGML_VK_DISABLE_GDN_WAB_FUSE`, `GGML_VK_DISABLE_GDN_EPILOGUE_FUSE`, `GGML_VK_DISABLE_TOPK_MOE_FAST`.
  3. **Gate 3 (Full Eval Suite + Long-Ctx Needle + Spec + `c=2`):**
     - `PPL` (`-c 512 --chunks 25`), `llama-bench` (`d=0, 8192` + `d=16384, 32768, 49152, 61440` warm ABBA), `canon5 d0`, `step1b_16k`, `spb40`, `qwen4_q10`, `hermes`, `itl.json`, `qualify10 @ 1024 / @ 4096`, `prefill_sweep` (`b=64..1024`), `c=2` warm ABBA (`d=0` and `d=32768`), **64K needle-in-a-haystack** (if 20B kept), and **code-edit spec bench** (if 20C kept).
  4. **Gate 4 (60-Min Guarded Soak):** Mixed `c=1 + c=2` + periodic deep-context (`32K–48K`) and/or code-edit spec requests (`0` errors, flat `< 32,300 MiB`, `0.0 MiB` `VmSwap`, `|drift| < 0.5%`, `idle_after < 500 MiB`).
  5. **Commit BEFORE final Release build** so `build-info.cpp` matches clean `HEAD` SHA (no `-dirty`), verify `ldd` clean, freeze `builds/mistral5-nano-opt18-rc1/bin/`, export `patches/opt18/` + clean `git am --3way` replay verify, write freeze manifest, tag `mistral5-nano-opt18-rc1`, and **delete temporary `llama.cpp/`, `build-vk/`, `.venv-build/`, and `/tmp/p20_*`** on DISIRI.
- **If certification bar is NOT met:** Delete temporary `llama.cpp/`, `build-vk/`, `.venv-build/`, `/tmp/p20_*`, keep `builds/mistral5-nano-opt17-rc1/bin/` untouched, and document all findings.
- Write **`handoff/PHASE20_REPORT.md`** with an **UNAPPLIED** proposed `/home/<user>/.config/llama-swap/config.yaml` diff (if `opt18-rc1` certifies or flags change).

---

## 6. Starting Commands (Step 0 Zero-Build Diagnostics on DISIRI)

```bash
# 1. Verify card1 idle (< 500 MiB; live :8000 serves opt17-rc1 with ttl=600 — wait for auto-unload if warm!)
ssh -o BatchMode=yes disiri '
  VRAM=$(cat /sys/class/drm/card1/device/mem_info_vram_used)
  echo "card1 VRAM used: $((VRAM / 1048576)) MiB"
  ps -eo pid,comm,args | grep -E "llama-server|llama-swap" | grep -v grep || true
  journalctl --user -u fleet-inference.service --since "24 hours ago" --no-pager -n 40 || true
'

# 2. Zero-build indexer K-cache log check, c=2 @ d=32K baseline, & upstream HEAD check
ssh -o BatchMode=yes disiri 'set -euo pipefail
  cd /home/<user>/Projects/mistral5-nano-r9700-opt
  BIN=builds/mistral5-nano-opt17-rc1/bin
  MODEL=/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf
  mkdir -p runs/phase20/diag_opt17

  echo "=== Upstream llama.cpp HEAD (read-only) ==="
  git ls-remote https://github.com/ggml-org/llama.cpp.git HEAD | tee runs/phase20/diag_opt17/upstream_head.txt

  echo "=== Indexer KV buffer & startup allocation log (2x64K, :18080, auto-terminated) ==="
  env LD_LIBRARY_PATH="$BIN" "$BIN/llama-server" -m "$MODEL" --device Vulkan1 --split-mode none \
    -ngl 999 --fit off -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none \
    -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --metrics \
    --host 127.0.0.1 --port 18080 > runs/phase20/diag_opt17/server_startup_opt17.log 2>&1 &
  SPID=$!
  trap "kill $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true" EXIT
  for i in $(seq 1 90); do
    curl -sf http://127.0.0.1:18080/health >/dev/null && break
    sleep 1
  done
  grep -iE "indexer|kv_size|VRAM|buffer size|compute buffer" runs/phase20/diag_opt17/server_startup_opt17.log || true
  kill "$SPID"; wait "$SPID" || true
  trap - EXIT

  echo "=== Check card1 idle after probe ==="
  echo "card1 VRAM used: $(($(cat /sys/class/drm/card1/device/mem_info_vram_used) / 1048576)) MiB"
'
```
*(Follow immediately with: (a) a short `:18080` `c=2` dual-request `d=16384` / `d=32768` capture under `GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_CONCURRENT=1` — remember both env vars must be set! — and (b) the zero-code `--spec-type ngram-simple` / `ngram-mod` / `ngram-cache` screen at `2×64K` checking exact `n_rs_seq` VRAM cost and `VmSwap`.)*

---

## 7. Operational Invariants & Do-Not-Retry Reminders

- **Live `:8000` Safety (CRITICAL):** Live `fleet-inference.service` (`:8000`) now serves **`mistral5-nano-max` on `opt17-rc1`** (`--reasoning-budget 16384`, `ttl: 600`).
  - **Never** modify `/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/stack/litellm/config.yaml`, `/home/<user>/.hermes/`, or kill/restart `:8000` without explicit sign-off.
  - **Never** run blind `pkill -x llama-server` — track and terminate ONLY your `:18080` test PID, and enforce `card1` idle `< 500 MiB` before and after every GPU run.
  - **0** external `llama.cpp` pushes or PRs; push only to `origin` (`anpao47/mistral5-nano-r9700-opt`) if asked.
- **Preservation:** Never overwrite/delete `builds/mistral5-nano-opt17-rc1/`, `builds/mistral5-nano-opt16-rc1/`, `builds/mistral5-nano-opt15-rc1/`, `/home/<user>/Models/mistral5-nano/{gsq-rco,ud-iq2-xxs,mmproj}/`, `/home/<user>/.config/llama-swap/config.yaml.bak-*`, or anything under `/home/<user>/Projects/Qwen4_35B_A3B Optimization/` (`PYTHONDONTWRITEBYTECODE=1` / `sys.dont_write_bytecode = True`).
- **Hardware invariants:** Enforce `peak_vram_mib < 32,300.0`, per-process `VmSwap == 0.0 MiB`, system `swap_delta == 0.0 MiB`, and `card1` idle `< 500 MiB` after exit.
- **Do-Not-Retry Reminders (Updated Through Phase 19):**
  - *Through Phase 18:* No dense `IQ3_S`/`IQ3_XXS` zero-LDS `MUL_MAT_VEC`, no `4 KiB f16` LDS or `f16vec2` packed FMA, no `mul_mat_vecq` (`Q8_1`) on dense `IQ3` without multi-slot ring verification, no `F16` MoE router, no Wave32 `MMID` on `IQ3_XXS`/`IQ3_S`, no zero-LDS `IQ2_XS`, no `18A-1b` non-bit-exact `IQ4_XS` `n=1` F32 switch unless bar met.
  - *Added in Phase 19:*
    - No `i == 1` (`NUM_COLS == 2`) `IQ3_S TPB=16 ROWS=2` / `Q8_0 ROWS=2` / `F32 ROWS=2` dense matvec edits (`19A-1` regressed `-0.72%` greedy warm ABBA; `IQ3_S` `+67.9 us` slower).
    - No `s=1..8` `GDP_QKV_CONV_SILU` / non-replay `GDP_GDN_R3` changes (`19A-2a` caused premature EOS `s0_n=48` and `-0.14%` sampled delta).
    - No `BN=16` narrow-N Wave32 `MUL_MAT_ID` tiles (`19B-1` regressed `pp32..pp256` by `-4.2%` to `-11.1%`; existing `128x32x32` tiled `fused_mmid_prefill` already hits ~`87%` HBM BW at `b=64`).
    - No 66-barrier bitonic sort in `flash_attn_sparse_from_topk.comp` (keep 3-barrier `8 KiB` LDS bitset) and do **not** cap `GGML_VK_FA_SPARSE_MAX_SPLIT_K` to `16`/`24` (keep uncapped `64`).
    - No external `~3.3 GiB` MTP draft model on `IQ2_S-TrimR1-WabQ8` `2×64K` (exceeds `32,300 MiB` VRAM cap and mismatches `IQ2_S` calibration).
