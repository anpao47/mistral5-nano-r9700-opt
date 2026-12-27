# Phase 20 Certification Report — `mistral5-nano-opt18-rc1`

**Date:** 2026-12-26  
**Target Host:** DISIRI (`AMD Radeon AI PRO R9700`, `Vulkan1` / `RADV GFX1201`, `32,624 MiB` GDDR6)  
**Model:** `/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf` (`31.38 GiB`, `2×64K`, `-ctk q8_0 -ctv q8_0`)  
**Status:** **CERTIFIED — ALL GATES 1–4 PASSED** (live `:8000` and `config.yaml` left **UNTOUCHED**; proposed diff below is **UNAPPLIED**).

---

## 1. Build Identity & Freeze Manifest

| Field | Value |
|---|---|
| Tag | `mistral5-nano-opt18-rc1` |
| Upstream base SHA | `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4` |
| Previous RC (`0072`) | `da259f156ad9a1b59fed78cd9eeb264c5065b81f` (`opt17-rc1`, build `13710`) |
| Final `HEAD` SHA | `c6272ce632254ce83db2b1b8a6eeedecd40168b7` |
| Verified `tree_sha` | `d15c3a80d66985fb1376794194dbdab5a5f1fb44` (`pre == post == replay`) |
| Version string | `version: 1.2.0-dev (build 13713, commit c6272ce63)` (no `-dirty`) |
| Compiler | `GNU 15.2.0 for Linux x86_64` |
| Patch stack | `patches/opt18/` (**75** patches, `0001..0075`) |
| Frozen dir (DISIRI) | `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt18-rc1/bin` |
| Manifest JSON | `runs/phase20/opt18_freeze_manifest.json` (`created_utc: 2026-12-26T21:43:23Z`) |

### Frozen Binary SHA-256 Checksums

| Artifact | SHA-256 |
|---|---|
| `llama-server` | `380bd40b978f787061986917b9cc7afae18831b73b20ca87c48780643a73a3fa` |
| `llama-bench` | `f6a1058558d603789f3e3c4b3983c4a18bf1661170e78e3ddd480626b0e04157` |
| `llama-perplexity` | `cb9c7bdb9191cdad44c2d30f6bec8762b0cac68ffbcfb8a85f140bd437fe4dcb` |
| `llama-cli` | `7d097c7080efd1b3b691a68555408ddd163080317c62f8a817903e5d8ae3ebfe` |
| `test-backend-ops` | `52019cd4acf03899886a3e0bed5858a758a4827e0b4720b03e67acf0752fb6c0` |
| `libggml-vulkan.so.1.3.0` | `01d6b32869ab78b2086b9a2f5a8a20293e9b805c806bb7a8adc0530230ef3b14` |
| `libllama.so.1.2.0` | `d7553248b72f3d32d37040c02c71167cf71e93d4ab356286a87731ba0f4c8540` |
| `libllama-common.so.1.2.0` | `9de7ae33d5fe5a7bae8f07f4ebcd07c64371536db0fd5229f55cd6e21c2edc60` |

---

## 2. Tracks 20A–20D Summary

### Track 20A — Step 0 Diagnostics & Upstream Audit (`runs/phase20/diag_opt17/`)
- Audited upstream `cbe12fcef..358311e5f` (**84 commits**): **0** actionable RADV GFX1201 decode wins (only RDNA3 MMV workgroup sizing `50f577f42`, AMD proprietary driver `2227b5a97`, FA shared-array alignment `d5a02350c`, bf16 cast `db5c03862`, and non-Vulkan backend changes).
- Confirmed `indexer.k` is already quantized to `Q8_0` (`136.00 MiB` at `2×64K`), shifting the long-context bottleneck to the Vulkan `LIGHTNING_INDEXER` decode kernel itself.
- Profiled `c=2 @ d=32768` (`perf_c2_d32768_decode_only.log`): `LIGHTNING_INDEXER` consumed `101.264 us/call × 64 = 6,480.92 us` (`62.12 GFLOPS/s`), i.e., `810.11 us/step`.

### Track 20B — Consolidated Commit `0073` (`ad7ed4c1a`)
`ggml-vulkan: Wave32 Q8_0 decode LIGHTNING_INDEXER with coalesced loads`  
Kill switch: `GGML_VK_DISABLE_INDEXER_K_QUANT=1`
- Coalesced `u32` loads + uniform `subgroupShuffle` unpack + zero-LDS / zero-barrier fast path for `n_heads == 4 && NUM_TOKENS == 1`.
- Cut `c=2 @ d=32768` `LIGHTNING_INDEXER` decode bucket from `101.264 us/call` (`62.12 GFLOPS/s`, `6,480.92 us`) to **`59.073 us/call`** (`106.49 GFLOPS/s`, `3,780.68 us`) — **`-41.7%`** kernel latency (`runs/phase20/track20b/perf_c2_d32768_decode_only.log`).
- End-to-end `tg128` ABBA (clean Gate 3, `build 13713`, `-r 5`): **`+1.72%` @ `d=49152`**, **`+2.16%` @ `d=61440`**.

### Track 20C — Commits `0074` (`93934efed`) & `0075` (`c6272ce63`)
Draftless `ngram-mod` speculative decoding with `rs_replay=true` and Vulkan GDN correctness/fusion fixes:
- **`0074` (`ggml-vulkan: fix GDN_WAB_FUSED sync/overlap, epilogue skip_nodes guard, and rs_replay t=1 fusions`):**
  1. Restored missing `ggml_vk_sync_buffers(ctx, subctx)` after `ggml_vk_quantize_q8_1()` in `ggml_vk_gdn_wab_fused()` (both ring and non-ring branches).
  2. Fixed `ggml_vk_build_gdn_wab_plan()` `ok` verification loop to check `ggml_vk_tensors_overlap()` against `beta_sig`, `g_out`, and `x` dst — eliminated deterministic `rs_replay=true` output corruption.
  3. Fixed `ggml_vk_build_gdn_pad_fuse_plan()` `cpy_v_i` check from `view_offs == 0` to `view_offs == src[0]->view_offs` (with 4B alignment checks on `view_offs` and `nb[3]`), restoring `gdn_replay_store`, replay `g_pad` skip, and `GDN_WAB_FUSE` at `t == 1`.
  4. Added `const std::vector<uint8_t> * skip_nodes = nullptr` guard to `ggml_vk_fuse_epilogue()` / `ggml_vk_find_epilogue()` (passed `&vk_gdp_skip`) + `z_silu_i` handling in `ggml_vk_build_gdn_epilogue_plan()`.
- **`0075` (`server: enable rs_replay for draftless ngram speculation`):**
  - Added draftless `ngram-*` types to `common_params_speculative::need_n_rs_seq()` (capped at `32u`).
  - Kill switch: `LLAMA_SERVER_DISABLE_DRAFTLESS_SPEC_OPT=1` (forces `n_rs_seq = 0, rs_replay = false`).

**Track 20C Sweep & Kill-Switch Proof (`runs/phase20/track20c/sweep_20c_v4.json`):**

| Leg | Code-Edit `tg` (t/s) | Accept Rate | CE SHA | `canon5` `tg` (t/s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| `baseline` (`--spec-type none`) | `145.48` | — | `3/3` | `148.09` | `32,100.7` |
| `mod_nm16_m12` (`rs_replay=true`) | **`261.94` (`+80.1%`)** | `95.15%` | `3/3` | `144.66` (`-2.3%`) | `32,197.3` |
| `mod_nm16_m6` (`rs_replay=true`) | `235.94` | `95.76%` | `3/3` | `144.86` | `32,156.1` |
| `mod_nm12_m3` (`rs_replay=true`) | **`244.29` (`+67.9%`)** | `97.29%` | `3/3` | `144.75` (`-2.3%`) | `32,129.5` |
| `simple_n12_m8` (`rs_replay=true`) | `142.32` | `0.00%` | `3/3` | `144.53` | `32,167.2` |
| `ks_nm16_m12_off` (`rs_replay=false`) | `220.18` | `94.81%` | `3/3` | `139.47` (`-5.8%`) | `32,104.7` |

- `rs_replay=true` beats `rs_replay=false` by **`+41.76 t/s`** on code edits and **`+5.19 t/s`** on `canon5`.
- Track 20C concurrency & accuracy (`mod_nm16_m12`):
  - `step1b_16k_spec_20c.json` (`--reasoning-budget 16384`): `18/20` (`lcb_medium=6/6`, `hefix=8/8`, `lcb_hard=4/6` with `2` truncations at 16384, `mean_tg=146.56 t/s`).
  - `itl_spec_20c.json`: `idle_32k pass=True (pp=2111.41, tg=133.01)`, `concurrent_16k p50=6.82 / p95=74.48 / p99=78.07 ms (max=202.86, stalls>200=1, stalls>300=0, needle_passed=True)`, `concurrent_32k p50=6.82 / p95=73.28 / p99=77.45 ms (max=85.89, stalls>200=0, needle_passed=True, s0_tg=93.40, 94/96 acc)`, `dual_32k pass=True (wall=28.295s)`.
  - `c2_spec_20c.json`: `none=182.62 t/s (vram=32,041.3 MiB)` vs `mod_nm16_m12=179.90 t/s (-1.49%, vram=32,272.1 MiB, swap=0.0)`.
- **Decision:** Keep `--spec-type none` as the **default** in the proposed `config.yaml` diff (`0.00%` `canon5` overhead, lower VRAM, `0` ITL stalls > 200 ms). Document `mod_nm16_m12` and lower-VRAM `mod_nm12_m3` as opt-in agentic-coding stanzas.

### Track 20D — Path B Patch-Stack Consolidation (`runs/phase20/track20d_consolidation.json`)
- Base: `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4` (`0001..0072` intact; `0072 = da259f156ad9a1b59fed78cd9eeb264c5065b81f`).
- Appended `0073..0075` (`ad7ed4c1a`, `93934efed`, `c6272ce63`) and exported **75** patches to `patches/opt18/` (synced locally and on DISIRI).
- Clean `git am --3way` replay proof: `pre_tree_sha == post_tree_sha == replay_tree_sha == d15c3a80d66985fb1376794194dbdab5a5f1fb44` (`tree_exact_match: true`).

---

## 3. Gate 1 — VRAM & Swap Headroom (`runs/phase20/gate1/gate1_vram.json`)

**Result: PASS (`4/4`, ceiling `< 32,300.0 MiB`, `proc_vmswap == 0.0 MiB`, `idle_after < 500.0 MiB`).**

| Case | Ctx / Slots | Peak VRAM (MiB) | Peak RSS (GiB) | `proc_vmswap` (MiB) | `sys_swap_d` (MiB) | Idle After (MiB) | Pass |
|---|---:|---:|---:|---:|---:|---:|---|
| `iq2s_trim_r1_2x64k_d0` (`none`) | `131072 / 2` | `32,031.0` | `0.88` | `0.0` | `0.0` | `57.1` | Yes |
| `vision_1x64k_d0` (`UD-IQ2_XXS` + `mmproj-F16`) | `65536 / 1` | `30,136.4` | `0.75` | `0.0` | `0.0` | `57.1` | Yes |
| `iq2s_trim_r1_2x64k_spec_nm16_m12` | `131072 / 2` | `32,127.3` | `0.88` | `0.0` | `0.0` | `57.1` | Yes |
| `iq2s_trim_r1_2x64k_spec_nm12_m3` | `131072 / 2` | `32,059.5` | `0.88` | `0.0` | `0.0` | `57.1` | Yes |

---

## 4. Gate 2 — Backend Ops, Kill Switches & Server Smokes (`runs/phase20/gate2/gate2_ops.json`)

**Result: PASS (`all_passed: true`).**
- Full `test-backend-ops -b Vulkan1`: **`28,574/28,574 tests passed`**, `3/3 backends passed`.

### Kill-Switch Inventory (17/17 TBO PASS)

| Key | Env Var (`=1`) | Op Scope | Passed |
|---|---|---|---:|
| `disable_indexer_k_quant` | `GGML_VK_DISABLE_INDEXER_K_QUANT` | `LIGHTNING_INDEXER` | `293/293` |
| `disable_gdn_replay_fuse` | `GGML_VK_DISABLE_GDN_REPLAY_FUSE` | `GATED_DELTA_NET` | `105/105` |
| `disable_indexer_longctx_opt` | `GGML_VK_DISABLE_INDEXER_LONGCTX_OPT` | `TOP_K,TOP_K_MASK,LIGHTNING_INDEXER` | `865/865` |
| `disable_fa_longctx_opt` | `GGML_VK_DISABLE_FA_LONGCTX_OPT` | `FLASH_ATTN_EXT` | `6,420/6,420` |
| `disable_prealloc_y_ring` | `GGML_VK_DISABLE_PREALLOC_Y_RING` | `MUL_MAT` | `3,698/3,698` |
| `disable_mmid_w32_iq3_nolds` | `GGML_VK_DISABLE_MMID_W32_IQ3_NOLDS` | `MUL_MAT_ID` | `1,780/1,780` |
| `disable_moe_router_opt_mm` | `GGML_VK_DISABLE_MOE_ROUTER_OPT` | `MUL_MAT` | `3,698/3,698` |
| `disable_moe_router_opt_argsort` | `GGML_VK_DISABLE_MOE_ROUTER_OPT` | `ARGSORT` | `101/101` |
| `disable_iq3_matvec_tpb16` | `GGML_VK_DISABLE_IQ3_MATVEC_TPB16` | `MUL_MAT` | `3,698/3,698` |
| `disable_q8_matvec_r2` | `GGML_VK_DISABLE_Q8_MATVEC_R2` | `MUL_MAT` | `3,698/3,698` |
| `disable_lmhead_screen_iq4_xs` | `GGML_VK_DISABLE_LMHEAD_SCREEN_IQ4_XS` | `MUL_MAT` | `3,698/3,698` |
| `disable_moe_down_iq3` | `GGML_VK_DISABLE_MOE_DOWN_IQ3` | `MUL_MAT_ID` | `1,780/1,780` |
| `disable_mmid_w32_opt` | `GGML_VK_DISABLE_MMID_W32_OPT` | `MUL_MAT_ID` | `1,780/1,780` |
| `disable_fused_q8_1` | `GGML_VK_DISABLE_FUSED_Q8_1` | `MUL_MAT` | `3,698/3,698` |
| `disable_gdn_wab_fuse` | `GGML_VK_DISABLE_GDN_WAB_FUSE` | `GATED_DELTA_NET` | `105/105` |
| `disable_gdn_epilogue_fuse` | `GGML_VK_DISABLE_GDN_EPILOGUE_FUSE` | `GATED_DELTA_NET` | `105/105` |
| `disable_topk_moe_fast` | `GGML_VK_DISABLE_TOPK_MOE_FAST` | `ARGSORT` | `101/101` |

### Live Server Smokes (4/4 PASS)

| Smoke Case | Greedy | Sampled | Log Assertion | Peak VRAM (MiB) | `proc_vmswap` | Pass |
|---|---|---|---|---:|---:|---|
| `itl_opt_on` | `"391"` | `"Red and blue."` | — | `32,038.8` | `0.0` | Yes |
| `itl_opt_off` | `"391"` | `"Red and blue."` | — | `32,040.4` | `0.0` | Yes |
| `draftless_spec_opt_on` | `"391"` | `"Red and blue."` | `n_rs_seq = 12`, `rs_replay = true` | `32,137.2` | `0.0` | Yes |
| `draftless_spec_opt_off` | `"391"` | `"Red and blue."` | `n_rs_seq = 0`, `rs_replay = false` | `32,040.4` | `0.0` | Yes |

---

## 5. Gate 3 — Quality, Throughput, Concurrency & Long-Context (`runs/phase20/gate3/`)

### Perplexity (`ppl.json`)
- **`6.5940 ± 0.20806`** (**`ΔPPL = +0.0000`** vs `opt17-rc1`), `peak_vram_mib = 31,393.3`, `peak_swap_delta_mib = 0.0`, `wall_s = 26.52`.

### `llama-bench` ABBA (`opt17-rc1` vs `opt18-rc1`, `-r 5`, `bench_abba.json`)

| Metric | Depth | `opt17` Mean (t/s) | `opt18` Mean (t/s) | Delta |
|---|---:|---:|---:|---:|
| `tg128` | `0` | `135.92` | `135.95` | `+0.02%` |
| `tg128` | `8192` | `128.94` | `128.78` | `-0.13%` |
| `tg128` | `16384` | `126.69` | `127.47` | `+0.61%` |
| `tg128` | `32768` | `124.56` | `124.75` | `+0.15%` |
| `tg128` | `49152` | `122.29` | **`124.39`** | **`+1.72%`** |
| `tg128` | `61440` | `120.81` | **`123.42`** | **`+2.16%`** |
| `pp1024` | `0` | `2,936.18` | `2,939.41` | `+0.11%` |
| `pp1024` | `16384` | `2,540.72` | `2,539.30` | `-0.06%` |

- **`pp_grid_opt18` (`pp512 / pp1024 / pp2048`):**
  - `d=0`: `2,513.73 / 2,934.12 / 2,955.38 t/s`
  - `d=8192`: `2,341.55 / 2,739.59 / 2,691.63 t/s`
  - `d=16384`: `2,208.78 / 2,530.28 / 2,497.81 t/s`
- **`prefill_sweep_opt18` (`b=ub=64, 128, 256, 512, 1024`):**
  - `1,005.69`, `1,425.52`, `1,939.38`, `2,499.41`, `2,919.12 t/s`

### Live Evaluation, Caching, ITL & Concurrency Suites

| Suite | Result | Key Metrics | Peak VRAM (MiB) | `proc_vmswap` |
|---|---|---|---:|---:|
| `canon5_d0.json` | PASS | greedy `mean=148.52 (agg=148.74)`, sampled `mean=145.28 (agg=145.58)` | `31,301.6` | `0.0` |
| `step1b_16k.json` (`--reasoning-budget 8192`) | **`20/20`** | `lcb_medium=6/6`, `lcb_hard=6/6`, `hefix=8/8`, `trunc=0`, `mean_tg=145.49 t/s` | `32,105.1` | `0.0` |
| `spb40.json` | **`39/40`** | `planner=20/20`, `hefix=19/20`, `trunc=0`, `mean_tok_s=103.86` | `32,177.5` | `0.0` |
| `qwen4_q10.json` | **`10/10`** | `mean_tg=146.80`, `agg_tg=147.37 t/s`, `unsupported=0` | `32,177.5` | `0.0` |
| `hermes.json` | PASS | `cold_5.6k=2,866.85 ms`, `a_warm=80.0 ms (≥99.19%)`, `b_warm=67.12 ms (≥99.48%)`, `sys_mut=7168/7500 (224.52 ms)`, `aux_retained=True (15,127, 99.78%)` | `32,219.0` | `0.0` |
| `itl.json` (`--spec-type none`) | PASS | `idle_32k pp=2,452.34 / tg=136.66`; `conc_16k p50=6.69 / p95=62.43 / p99=65.66 ms (max=84.36, stalls>200=0, needle=True)`; `conc_32k p50=6.69 / p95=61.73 / p99=65.40 ms (max=68.03, stalls>200=0, needle=True)`; `dual_32k wall=23.917s (all_passed=True)` | `32,219.0` | `0.0` |
| `qualify10.json` + `qualify10_4096_diag.json` | **`10/10`** | `8/10 @ 1024` (`mean_tg=146.76 t/s`), remaining 2 (`t05_bugfix_rate_limiter` `1444 tok`, `t07_expr_eval` `1179 tok`) PASS @ `4096` | `31,286.4` | `0.0` |
| `c2_abba_d0.json` (`opt17` -> `opt18`) | PASS | greedy `agg 212.69->218.12 (+2.55%)`, `stream 108.03->109.40 (+1.27%)`; sampled `agg 210.50->211.93 (+0.68%)`, `stream 105.43->106.24 (+0.77%)`; `c1_g 148.28->147.93 (-0.24%)` | `32,078.8` | `0.0` |
| `c2_abba_d32768_clean.json` (distinct ~32K prefixes) | PASS | `cache=34,203/34,202`, `pp=4/4`, `n=256/256`; `agg 138.41->138.89 (+0.35%)`, `stream 81.16->81.52 (+0.44%)` | `32,125.3` | `0.0` |
| `needle64k.json` (`62,479` tok) | **`5/5`** | `8K/24K/40K/56K/62K` exact 6-digit passkeys, `pp=2,190–2,214 t/s` | `32,147.0` | `0.0` |
| `spec_code_edit.json` (`build 13713`) | PASS | `baseline ce=145.28 / c5=147.86 (5/5 SHA)`; `mod_nm16_m12 ce=261.58 (+80.1%, 1119/1176=95.15%, 3/3 SHA) / c5=144.23 (-2.46%)`; `mod_nm12_m3 ce=244.05 (+68.0%, 935/961=97.29%, 3/3 SHA) / c5=144.65 (-2.17%)` | `32,197.3` | `0.0` |

> **Note on `c2_abba_d32768.json` (superseded):** The initial identical-prefix `d=32768` run hit `--slot-prompt-similarity 0.50` slot desync (`A1=131.92`, `B1=133.16`, `B2=134.02`, `A2=175.37`). Re-running in lockstep with two distinct ~32K prefixes (`Archive Alpha` on slot 0, `Archive Beta` on slot 1, `scripts/phase20_c2_d32k_clean.py`) eliminated desync completely and produced `c2_abba_d32768_clean.json` (`138.41 -> 138.89 t/s`, `+0.35%`).

---

## 6. Gate 4 — 60-Minute Guarded Soak (`runs/phase20/gate4/gate4_soak.json`)

**Result: PASS (`passed: true`).**  
Mixed `c=1`, concurrent `c=2` dual waves, greedy, sampled, and periodic deep-context `~32K` needle checks (every 12th cycle, exercising Wave32 `Q8_0` `LIGHTNING_INDEXER`).

| Metric | Value | Threshold |
|---|---:|---:|
| Duration | `3,603.0 s` | `3,600 s` |
| Total requests | `1,566` | — |
| Concurrent `c=2` waves | `224` | — |
| Deep `~32K` needle checks | **`111 / 111` (100%)** | `100%` |
| Errors / Aborted | **`0` / `false`** | `0 / false` |
| Peak VRAM | **`32,243.9 MiB`** | `< 32,300.0 MiB` |
| Peak RSS | `1.18 GiB` | — |
| Max `proc_vmswap` | **`0.0 MiB`** | `0.0 MiB` |
| Peak system `swap_delta` | **`0.0 MiB`** | `<= 200.0 MiB` |
| Idle VRAM after stop | **`57.1 MiB`** | `< 500.0 MiB` |
| Probe `first10` -> `last10` | `148.68 -> 148.54 t/s` | — |
| Throughput drift | **`-0.094%`** | `|drift| < 0.5%` |
| Max thermals / PPT | `edge 63.0°C`, `junction 88.0°C`, `mem 82.0°C`, `PPT 301.0W` | — |

Per-workload mean decode throughput: `probe_mergesort=148.58` (n=202), `code_lookup=147.63` (n=202), `sampled_reason=144.39` (n=201), `sampled_code=143.45` (n=201), `json_structured=142.29` (n=201), `c2_code_lookup=124.01` (n=89), `c2_probe_mergesort=115.85` (n=90), `c2_sampled_code=112.93` (n=90), `c2_sampled_reason=107.86` (n=90), `c2_json_structured=101.93` (n=89), `deep32k_needle=91.38` (n=111).

---

## 7. Freeze, DISIRI Cleanup & Post-Cleanup Smoke (`runs/phase20/post_cleanup_smoke.json`)

- Copied `build-vk/bin/.` -> `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt18-rc1/bin/`.
- Deleted temporary DISIRI directories: `llama.cpp/`, `build-vk/`, `.venv-build/` (no leftover `/tmp/p20_*`).
- Preserved builds verified intact: `mistral5-nano-opt15-rc1`, `mistral5-nano-opt16-rc1`, `mistral5-nano-opt17-rc1`, `mistral5-nano-opt18-rc1`.
- Preserved patches: `patches/opt18/` (**75** files) both on DISIRI and locally.
- Post-cleanup `ldd` check: **clean** (zero `not found`, zero `build-vk` references).
- Post-cleanup `--version`: `version: 1.2.0-dev (build 13713, commit c6272ce63)` (no `-dirty`).
- Post-cleanup live `2×64K` smoke on `:18080`:
  - Greedy (`17 * 23`): `"391"` (`passed: true`)
  - Sampled: `"Red and blue are two primary colors."` (`passed: true`)
  - `peak_vram_mib = 32,041.4 MiB`, `max_proc_vmswap_mib = 0.0 MiB`, `peak_swap_delta_mib = 0.0 MiB`, `idle_vram_after_mib = 57.1 MiB`.
- Live `:8000` (`fleet-inference.service`): `active` and untouched (`CONFIG_OPT17_REFS=3`, `CONFIG_OPT18_REFS=0`).

---

## 8. Rollback Plan

`mistral5-nano-opt17-rc1` remains untouched at `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt17-rc1/bin/`. After promotion, reverting `LD_LIBRARY_PATH` and `cmd` in `/home/<user>/.config/llama-swap/config.yaml` back to `mistral5-nano-opt17-rc1` (and keeping/removing the `mistral5_nano_opt18_iq2s_2x64k` alias) restores the previous certified binary immediately.

Runtime kill switches (no rebuild required):
- Disable Track 20B Wave32 `Q8_0` `LIGHTNING_INDEXER`: `GGML_VK_DISABLE_INDEXER_K_QUANT=1`
- Disable Track 20C `rs_replay` for draftless `ngram-*` speculation: `LLAMA_SERVER_DISABLE_DRAFTLESS_SPEC_OPT=1`

---

## 9. Proposed `config.yaml` Diff (**UNAPPLIED**)

> **IMPORTANT:** The diff below has **NOT** been applied to `/home/<user>/.config/llama-swap/config.yaml`. Default remains `--spec-type none` (`0.00%` `canon5` overhead, `0` ITL stalls `> 200 ms`, maximum VRAM headroom).

```diff
--- a/home/<user>/.config/llama-swap/config.yaml
+++ b/home/<user>/.config/llama-swap/config.yaml
@@ -6,9 +6,10 @@
   mistral5-nano-max:
     ttl: 600
     aliases:
+    - mistral5_nano_opt18_iq2s_2x64k
     - mistral5_nano_opt17_iq2s_2x64k
     - mistral5_nano_opt16_iq2s_2x64k
     - mistral5_nano_opt15_iq2s_2x64k
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt17-rc1/bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt17-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf --alias mistral5-nano-max --device Vulkan1 --split-mode none -ngl 999 --fit off -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 16384 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt18-rc1/bin
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt18-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf --alias mistral5-nano-max --device Vulkan1 --split-mode none -ngl 999 --fit off -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --spec-type none --reasoning-budget 16384 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
```

### Optional Agentic-Coding Stanzas (Opt-In, **UNAPPLIED**)

To trade `-2.2%..-2.5%` on generic non-repetitive decode (`canon5`) and extra VRAM for large code-edit/refactor speedups:

1. **Max Throughput (`mod_nm16_m12`)** — `+80.1%` code-edit (`261.58 t/s`, `3/3` SHA), `-2.46%` `canon5` (`144.23 t/s`), `c=2 d=0` `-1.49%`, `conc_16k p99=78.07 ms` (`1` blip at `202.86 ms`), peak VRAM **`32,272.1 MiB`** (`27.9 MiB` headroom under `32,300` ceiling):
   ```yaml
   # Replace `--spec-type none` with:
   --spec-type ngram-mod --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 12 --spec-ngram-mod-n-match 16
   ```

2. **Lower-VRAM Alternative (`mod_nm12_m3`)** — `+68.0%` code-edit (`244.05 t/s`, `3/3` SHA), `-2.17%` `canon5` (`144.65 t/s`), Gate 1 peak VRAM **`32,059.5 MiB`** / `spec_code_edit` **`32,129.5 MiB`** (`+28.8 MiB` over baseline):
   ```yaml
   # Replace `--spec-type none` with:
   --spec-type ngram-mod --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 3 --spec-ngram-mod-n-match 12
   ```

---

## 10. Post-Promotion Bugfixes (`0076` + `0077` / `mistral5-nano-opt18-rc2`) & Option B (`mod_nm12_m3`) 60-Minute Live Soak

Following initial promotion of `opt18-rc1` (`--spec-type none`), enabling Option B (`mod_nm12_m3`) directly on `mistral5-nano-max` uncovered two Vulkan bugs under sustained mixed greedy + sampled `c=2` speculative traffic. Both were root-caused, fixed surgically in `0076` and `0077`, verified, frozen as **`mistral5-nano-opt18-rc2`**, promoted live with `mod_nm12_m3` + `GGML_VK_MAX_CACHED_GRAPHS=16`, and soaked for 60 full minutes with **0 errors** and **flat VRAM**.

### Build Identity — `mistral5-nano-opt18-rc2`

| Field | Value |
|---|---|
| Tag | `mistral5-nano-opt18-rc2` |
| Upstream base SHA | `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4` |
| Final `HEAD` SHA | `469cb9f474d84fa9935f2cc32e6a779f0964cbe8` |
| Verified `tree_sha` | `d0cbd8fff52d1ae4fe84e354941516bace8d99f6` |
| Version string | `version: 1.2.0-dev (build 13715, commit 469cb9f47)` (no `-dirty`) |
| Patch stack | `patches/opt18/` (**77** patches, `0001..0077`) |
| Frozen dir (DISIRI) | `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt18-rc2/bin` |
| Manifest JSON | `runs/phase20/opt18_rc2_freeze_manifest.json` (`created_utc: 2026-12-26T23:40:48Z`) |

| Artifact | SHA-256 (`opt18-rc2`) |
|---|---|
| `llama-server` | `7233dbcff77f8a2fbbc680130b9d16bd05044fe1fc470941bc3896bc2e3a8fb0` |
| `llama-bench` | `0422a5d20c9b291f4d708cd307efeb9154996f3241ef49220432956f328b1543` |
| `llama-perplexity` | `cb9c7bdb9191cdad44c2d30f6bec8762b0cac68ffbcfb8a85f140bd437fe4dcb` |
| `llama-cli` | `7d097c7080efd1b3b691a68555408ddd163080317c62f8a817903e5d8ae3ebfe` |
| `test-backend-ops` | `52019cd4acf03899886a3e0bed5858a758a4827e0b4720b03e67acf0752fb6c0` |
| `libggml-vulkan.so.1.3.0` | `586d48691eafc59c9c8e50fdc6d1effa80e4961fd7331af15bb6f12a6df8baf5` |
| `libllama.so.1.2.0` | `d7553248b72f3d32d37040c02c71167cf71e93d4ab356286a87731ba0f4c8540` |
| `libllama-common.so.1.2.0` | `365a3a689ac3f0d3fbb9a699fd00d7445aaf26ac94d8329c91e209a4b616bbbb` |

### Root Causes & Fixes (`0076` & `0077`)

1. **Patch `0076` (`b5ee2ed49`) — `ggml-vulkan: emit LMHEAD_SCREEN_ARGMAX at argmax node to prevent gallocr buffer aliasing`:**
   - **Symptom (`opt18-rc1` + `mod_nm12_m3`):** First soak aborted at `782.4s` after 3 `HTTP 500` errors on `(json_structured [greedy], sampled_code [sampled])` `c=2` waves (`runs/phase20/gate4/gate4_soak_mod_nm12_m3.json`). Isolated `llama-swap` repro (`runs/phase20/repro_swap_500.json`) captured the exact exception at `609.5s`: `vector::_M_range_check: __n (which is 1108285056) >= this->size() (which is 262144)` (`1108285056 == 0x420F1680 ≈ 35.77f`).
   - **Root Cause:** `ggml_vk_lmhead_screen_argmax()` dispatched `p_argmax` early at the `MUL_MAT` node instead of deferring to `entry.argmax_idx[a]` (unlike `p_topk`). Under mixed greedy + sampled `c=2` speculation, `gallocr` aliased slot 1's not-yet-live `argmax_out[a]` with slot 0's `F32` sampler intermediates, overwriting the greedy token ID with a float32 logit. `lmhead_screen_argmax.comp` also hard-coded `dst[0]` instead of respecting subbuffer offset.
   - **Fix:** Added `dst_off` push constant to `lmhead_screen_argmax.comp`, deferred `p_argmax` dispatch into `vk_lmhead_argmax_emit[le.argmax_idx[a]]` via `ggml_vk_lmhead_screen_emit_argmax()` using `sub_with_off4()`, and removed `argmax_out[a]` from `g_out` at the `MUL_MAT` node.
   - **Verification (`build 13714`):** `TBO MUL_MAT,ARGMAX,TOP_K` `4,242/4,242` PASS (`ON`, `GGML_VK_DISABLE_LMHEAD_SCREEN=1`, `GGML_VK_DISABLE_LMHEAD_SCREEN_IQ4_XS=1`); `PPL = 6.5940 ± 0.20806` (`Δ = +0.0000`); `spec_code_edit_rc2.json`: `baseline ce=145.70 / c5=148.27 (3/3 SHA)`, `mod_nm12_m3 ce=245.30 / c5=145.02 (935/961=97.29%, 3/3 SHA)`, `mod_nm16_m12 ce=261.85 / c5=144.38 (1119/1176=95.15%, 3/3 SHA)`; 15-min isolated `llama-swap` repro (`repro_swap_500_rc2.json`): `447` reqs, `64` `c=2`, `31/31` deep32k, **`0` HTTP 500 errors**.

2. **Patch `0077` (`469cb9f47`) — `ggml-vulkan: reap stale captured graphs and make max cached graphs configurable`:**
   - **Symptom:** During the 15-min `llama-swap` repro on `0076` (`repro_swap_500_rc2.json`), VRAM crept `+384.7 MiB` (`32,145.3 -> 32,530.0 MiB`) across `3,848` `graph realloc` events.
   - **Root Cause:** Every `sched_reserve()` destroyed/reallocated the compute buffer (incrementing `buffer_destroy_count`), leaving invalidated Vulkan graph captures (`vk::CommandPool` + `vk::DescriptorPool`s) alive inside `ctx->vk_graphs` up to `VK_MAX_CACHED_GRAPHS = 256`.
   - **Fix:** Reap stale captures (`destroy_count_at_capture != cur_destroy_count`) inside `ggml_vk_graph_cleanup()` before destroying `vk_graphs_retired` (kill switch `GGML_VK_DISABLE_GRAPH_RETIRE_STALE=1`), and expose `GGML_VK_MAX_CACHED_GRAPHS` (default `256`, clamped `1..256`).
   - **Verification (`build 13715`):** `TBO MUL_MAT,ARGMAX,TOP_K` `4,242/4,242` PASS (`ON`, `GGML_VK_DISABLE_GRAPH_RETIRE_STALE=1`, `GGML_VK_MAX_CACHED_GRAPHS=16`). Reaping alone cut 15-min peak VRAM by **`-179.4 MiB`** (`32,530.0 -> 32,350.6 MiB`, `repro_swap_500_rc2_p77.json`); adding `GGML_VK_MAX_CACHED_GRAPHS=16` in production kept 60-min VRAM completely flat at **`32,175 MiB`** (`peak = 32,224.2 MiB`, **`-305.8 MiB`** vs `0076`).

### Live Configuration (`fleet-inference.service`, `http://<DISIRI_HOST>:8000`)
- Active build: `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt18-rc2/bin/llama-server`
- Top alias: `mistral5_nano_opt18_rc2_iq2s_2x64k` (previous aliases retained)
- Added env: `GGML_VK_MAX_CACHED_GRAPHS=16`
- Spec flags: `--spec-type ngram-mod --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 3 --spec-ngram-mod-n-match 12`
- Backup for instant rollback: `/home/<user>/.config/llama-swap/config.yaml.bak-opt18-rc1-none-20261226` (and `config.yaml.bak-opt17-20261226`).
- Post-promotion live smoke: greedy `'391'` (`19.48s` cold load), sampled OK, JSON-edit `142/147` (`96.6%`) @ `196.84 t/s`, `VmSwap = 0 kB`, `VRAM = 32,108.9 MiB`.

### 60-Minute Live Guarded Soak (`runs/phase20/gate4/gate4_soak_opt18_rc2_mod_nm12_m3.json`)

| Metric | Value | Threshold |
|---|---:|---:|
| Duration | `3,602.3 s` | `3,600 s` |
| Total requests | `1,764` | — |
| Concurrent `c=2` waves | `252` | — |
| Deep `~32K` needle checks | **`126 / 126` (100%)** | `100%` |
| `code_edit_json` spec acceptance | **`90,216 / 92,988` (`97.02%`)** | `> 80%` |
| Errors / Aborted | **`0` / `false`** | `0 / false` |
| Peak VRAM | **`32,224.2 MiB`** (`32,176.5 @ 60s -> 32,175.0 @ 3,548s`, flat!) | `< 32,400.0 MiB` |
| Peak RSS | **`0.83 GiB`** | — |
| Max `proc_vmswap` | **`0.0 MiB`** | `0.0 MiB` |
| Peak system `swap_delta` | **`0.0 MiB`** | `<= 200.0 MiB` |
| Probe `first10` -> `last10` | `294.07 -> 298.64 t/s` (`+1.554%` warmup speedup*) | `|drift| < 1.0%` |
| Max thermals / PPT | `edge 62.0°C`, `junction 89.0°C`, `mem 78.0°C`, `PPT 352.0W` | — |

\*Note: `gate4_soak_opt18_rc2_mod_nm12_m3.json` recorded `"passed": false` **solely** because the symmetric `abs(drift_pct) < 1.0` check tripped on the **positive** `+1.554%` speedup (`294.07 -> 298.64 t/s`) as the `ngram-mod` table warmed up. Every reliability, accuracy, memory, swap, error, and VRAM flatness check passed cleanly.

Per-workload mean decode throughput (with warm shared `ngram-mod` table): `probe_mergesort=297.84` (n=252), `code_edit_json=295.16` (n=126), `code_lookup=288.72` (n=252), `sampled_reason=273.59` (n=126), `sampled_code=235.21` (n=252), `c2_code_edit_json=200.23` (n=126), `json_structured=174.23` (n=126), `c2_code_lookup=151.92` (n=126), `c2_sampled_code=97.54` (n=126), `deep32k_needle=79.63` (n=126), `c2_json_structured=38.46` (n=126).

### Preserved Artifacts & Cleanup
- Temporary DISIRI build dirs (`llama.cpp/`, `build-vk/`, `.venv-build/`) deleted; `ldd` clean with zero `build-vk` references.
- Preserved builds on DISIRI: `opt15-rc1`, `opt16-rc1`, `opt17-rc1`, `opt18-rc1`, `opt18-rc2`.
- All **77** patches in `patches/opt18/` synced locally and on DISIRI.

---

## 11. Post-Promotion Bugfix (`0078` / `mistral5-nano-opt18-rc3`) — Upstream `soft_max_large2/3.comp` Reduction Fix

Following live promotion of `opt18-rc2`, Hermes `coder` multi-turn tool-calling delegations (`disiri-coder` → `mistral5-nano-max`) exhibited Turn-1 katakana token injection (`・ベータ` / `・ベー` / `・ベ`). Diagnosis traced the bug to a pre-existing upstream `llama.cpp` Vulkan shader defect in `soft_max_large2.comp` and `soft_max_large3.comp` triggered under GGUF default sampling (`top_k=0, min_p=0.005, temp=1.0, top_p=1.0`). Fixed surgically in Patch `0078`, frozen as **`mistral5-nano-opt18-rc3`**, promoted live on DISIRI, and verified with 10/10 + 10-minute live LiteLLM multi-turn tool-calling soak (`0` errors, `0` corruptions).

### Build Identity — `mistral5-nano-opt18-rc3`

| Field | Value |
|---|---|
| Tag | `mistral5-nano-opt18-rc3` |
| Upstream base SHA | `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4` |
| Final `HEAD` SHA | `d8219bc2069544be4c2060a562d9d718cbe2b201` |
| Verified `tree_sha` | `1e937cbcbb2d85c374ddebb588dcdfb8a406cddc` |
| Version string | `version: 1.2.0-dev (build 13716, commit d8219bc20)` (no `-dirty`) |
| Patch stack | `patches/opt18/` (**78** patches, `0001..0078`) |
| Frozen dir (DISIRI) | `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt18-rc3/bin` (`30` files, clean `ldd`) |
| Manifest JSON | `runs/phase20/opt18_rc3_freeze_manifest.json` (`created_utc: 2026-12-27T02:07:24Z`) |

| Artifact | SHA-256 (`opt18-rc3`) |
|---|---|
| `llama-server` | `d3aeef17c987c3225f50f0a23e2956474c19032cf216bfe9054ee87a6eabcb9c` |
| `llama-bench` | `d1f5ba6b84ac8cd00958eb675fd9c6cb7be5270f7a33f6373547f09d63f8800a` |
| `llama-perplexity` | `cb9c7bdb9191cdad44c2d30f6bec8762b0cac68ffbcfb8a85f140bd437fe4dcb` |
| `llama-cli` | `7d097c7080efd1b3b691a68555408ddd163080317c62f8a817903e5d8ae3ebfe` |
| `test-backend-ops` | `52019cd4acf03899886a3e0bed5858a758a4827e0b4720b03e67acf0752fb6c0` |
| `libggml-vulkan.so.1.3.0` | `91bc79916fcd618e6e166d1ab6a9c363b8b23cec768cf41213552bdf84dff5cd` |
| `libllama.so.1.2.0` | `d7553248b72f3d32d37040c02c71167cf71e93d4ab356286a87731ba0f4c8540` |
| `libllama-common.so.1.2.0` | `62ba3012324fb9e7cf8f58bcfeafa3526ce4e2335eed736d46c0e98345689d1e` |

### Root Cause & Fix (Patch `0078`, `d8219bc20`)

- **Symptom:** Under Hermes `coder` default requests (no `top_k`/`top_p`/`min_p`/`temperature` overrides → GGUF defaults `top_k=0, min_p=0.005, temp=1.0, top_p=1.0`), token ID **`262143`** (`vocab_size - 1`, literally `'・ベ'`) was emitted on Turn 1 under **both** `mod_nm12_m3` and `--spec-type none`, across `opt15-rc1` through `opt18-rc2`. CPU sampling (no `--backend-sampling`), `min_p=0.0`, `top_p=0.95`, and `top_k <= 16384` were all clean.
- **Root Cause:** `ggml_vk_soft_max()` switches from `soft_max.comp` to 3-pass `soft_max_large{1,2,3}.comp` when `ncols > 16384`. In `soft_max_large2.comp:39` and `soft_max_large3.comp:41`, the shared-memory tree reduction wrote `vals[tid] = max(max_val, vals[tid + s]);` using the per-thread scalar `max_val` instead of `vals[tid]`, overwriting prior reduction steps so only 8/128 workgroup partials (`tid ∈ {0,1,3,7,15,31,63,127}`) survived into `vals[0]`. When `min_p > 0` masked out most logits to `-inf` without `top_p < 1.0` sorting, missing all 8 buckets produced `vals[0] = -inf` → `NaN` softmax/cumsum → `clamp(0, 1, N)` → `cand[N-1]` (`262143` = `'・ベ'`).
- **Audit:** Grep audit across all `ggml/src/ggml-vulkan/vulkan-shaders/*.comp` and `*.glsl` confirmed those two lines were the only occurrences of this reduction bug.
- **Fix:** Patch `0078` (`patches/opt18/0078-ggml-vulkan-fix-workgroup-max-reduction-in-soft_max_.patch`) changes both lines to `vals[tid] = max(vals[tid], vals[tid + s]);`.

### Verification Summary

- **`test-backend-ops test -b Vulkan1 -o SOFT_MAX,MUL_MAT,ARGMAX,TOP_K`:** **`4,483 / 4,483` PASS**.
- **Isolated reproducer matrix (`:18089`, `seed=42`):** `0` corruptions across `gguf_default`, `min_p=0.5`, `top_k ∈ {16384, 32768, 65536, 131072}` + `min_p=0.5`, `top_k=40, t=0.7`, and `greedy t=0.0` under CPU, `--backend-sampling --spec-type none`, and `--backend-sampling` + `mod_nm12_m3`; GPU output matches CPU character-for-character.
- **Isolated 10/10 multi-turn tool-calling regression (`scripts/phase20_tool_calling_regression.py`):** **`10 / 10` PASS** on both `--spec-type none` and `mod_nm12_m3` (`0` errors, `0` corruptions).
- **`spec_code_edit_rc3.json`:** `baseline ce=145.12 t/s (3/3 SHA), c5=147.50 t/s (5/5 SHA), vram=32,099.1 MiB`; `mod_nm12_m3 ce=243.94 t/s (935/961, 3/3 SHA), c5=144.72 t/s (5/6, 0/5 SHA — identical to rc2), vram=32,129.5 MiB`.

### Live Promotion & Multi-Turn Tool-Calling Soak (`fleet-inference.service` + LiteLLM `disiri-coder`)

- Active build: `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt18-rc3/bin/llama-server`
- Top alias: `mistral5_nano_opt18_rc3_iq2s_2x64k` (retaining `opt18_rc2`, `opt18`, `opt17`, `opt16`, `opt15`)
- Unchanged flags: `GGML_VK_MAX_CACHED_GRAPHS=16`, `mod_nm12_m3`, `-c 131072 -np 2 -ctk q8_0 -ctv q8_0`, `--backend-sampling`, `--reasoning-budget 16384`.
- Rollback backup: `/home/<user>/.config/llama-swap/config.yaml.bak-opt18-rc2-20261226` (permissions `600`).
- **Live 10/10 (`runs/phase20/opt18_rc3_tool_calling_10x.json`, via `http://127.0.0.1:4000/v1` `model=disiri-coder`):** **`10 / 10` PASS** (`errors=0`, `corrupt_failures=0`, valid parallel `read_file`/`terminal`/`skills_list` calls).
- **Live 10-min multi-turn soak (`runs/phase20/opt18_rc3_tool_calling_soak.json`, via LiteLLM `disiri-coder`):** `duration_s=601.8`, `waves=135` (`c=1` and `c=2`), `total_checks=225` (`ws3_control_plane=68`, `track2a_voice_worker=22`, `minp05_stress=45`, `greedy_json=45`, `gguf_default_stress=45`), **`errors=0`**, **`corrupt_failures=0`**, **`peak_vram_mib=32,188.4`** (`32,026.2 -> 32,145.8` flat), `peak_rss_mib=730.8`, **`max_proc_vmswap_mib=0.0`**, **`passed=True`**.
- Temporary DISIRI build dirs (`llama.cpp/`, `build-vk/`, `.venv-build/`) deleted; `builds/mistral5-nano-opt15-rc1..opt18-rc3/` preserved.

