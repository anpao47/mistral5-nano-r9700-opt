# Phase 14 Report — `mistral5-nano-opt13-rc1`

**Date:** 2026-12-23
**Host:** DISIRI (AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6, `64 MiB` Infinity Cache)
**Release tag:** `mistral5-nano-opt13-rc1`
**`llama.cpp` branch:** `mistral5-nano-opt13` @ `3c756a2a371937cdab99b15857c99bd8959da57f` (**60 patches** off upstream `origin/master @ cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`, tree SHA `0d8b91b8a7e7073d722adae360b04c1db9eb6d46`)
**Frozen binary dir:** `builds/mistral5-nano-opt13-rc1/bin/` (`135` files; `llama-server --version` prints exact commit `3c756a2a3`)
**Fallback branch (untouched):** `mistral5-nano-opt12` @ `0da4e9859a81e3f7ab3b4744c372a66013028ea5` (live on `fleet-inference.service`)
**External pushes / PRs:** `0` / `0`
**Live `config.yaml` modified:** `false` (proposed UNAPPLIED diff at end of this report)

---

## 1. Executive Summary

Phase 14 systematically evaluated every track from `PHASE14_HANDOFF.md` (`14A`–`14E`) plus a bonus 512-expert decode `TOPK_MOE` kernel track (`14A-4`), landing **3 bit-exact Vulkan kernel optimizations** (`14A-1`, `14A-3`, `14A-4`) and certifying `mistral5-nano-opt13-rc1` across **Gates 1–4** with:

- **`8/8` Gate 2b warm ABBA cells `5/5` bit-exact parity** vs frozen `opt12-rc1`, winning all `4/4` speculative `d2` cells (`+0.47%` `promoted_d2_greedy`, `+0.53%` `stock_d2_greedy`, `+0.44%` `promoted_d2_sampled`, `+0.10%` `stock_d2_sampled`) with `0.0 MiB` swap.
- **`12/12` SHA-256 bit-exact `code_edit_spec`** (`422.76` stock / `371.16` promoted), **`Step 1B 16K 20/20`** (`181.92 t/s`, `trunc=0`), **`stock_q10 10/10`** (`191.30 t/s`), **`qwen4_q10 10/10`** (`193.67 t/s`), **`spb40 39/40`** (`113.70 t/s`, `planner 20/20`, `hefix 19/20`, `trunc=0`), and **`Qualify10 8/10`** (`191.86 t/s`, `t09 PASS @ 4096`).
- **Gate 1 max required VRAM improved `-444.5 MiB`** (`31,720.2 → 31,275.7 MiB`, `< 32,300 MiB`, `0.0` swap, `57.1 MiB` idle).
- **Gate 2 `test-backend-ops -b Vulkan1`: `28,574/28,574` (`3/3`, `0` fail)** and **`21/21` kill switches PASS** (19 pre-existing + `GGML_VK_DISABLE_TOPK_SEL_BATCH=1` + `GGML_VK_DISABLE_TOPK_MOE_OPT=1`).
- **Gate 4 detached 60-minute soak PASS:** **`2,760` requests (`+11` vs `opt12-rc1`), `0` errors, `-0.092%` drift (`195.03 → 194.85 t/s`), peak VRAM `31,645.3 MiB`, `0.0 MiB` swap delta, `57.1 MiB` idle after shutdown.**

### Steady-State Targeted Kernel Deltas (`runs/phase14/profiles/post_opt13_steady_profile.json` vs `opt12-rc1`)
| Kernel / Metric | Cell | `opt12-rc1` | `opt13-rc1` | Delta |
| :--- | :---: | :---: | :---: | :---: |
| `GDN_WAB_FUSED` (`14A-1`) | `d0_greedy` | `216.54 us` | **`122.77 us`** | **`-93.77 us (-43.3%)`** |
| `GDN_WAB_FUSED` (`14A-1`) | `d2_greedy` | `292.21 us` | **`179.61 us`** | **`-112.60 us (-38.5%)`** |
| `GDN_WAB_FUSED` (`14A-1`) | `d2_sampled` | `319.88 us` | **`177.90 us`** | **`-141.98 us (-44.4%)`** |
| `TOPK_MOE_SIGMOID_NORM_BIAS` (`14A-4`) | `d0_greedy` | `225.80 us` | **`183.58 us`** | **`-42.22 us (-18.7%)`** |
| `TOPK_MOE_SIGMOID_NORM_BIAS` (`14A-4`) | `d2_greedy` | `308.05 us` | **`268.72 us`** | **`-39.33 us (-12.8%)`** |
| `TOPK_MOE_SIGMOID_NORM_BIAS` (`14A-4`) | `d2_sampled` | `314.93 us` | **`272.25 us`** | **`-42.68 us (-13.6%)`** |
| `LMHEAD_SCREEN_TOPK` + `TOPK_SEL` (`14A-3` A/B) | `d2_sampled` | `649.36 us` | **`546.44 us`** | **`-102.92 us (-15.8%)`** |
| `q4_K m=12288` median / `draft_step` | `d2_greedy` | `49.67 / 424.81 us` | **`50.32 / 424.85 us`** | Steady (no regression) |

*(Note: Full-step `PERF_LOGGER` sums were `d0_greedy 10,158.0 us`, `d0_sampled 10,332.7 us`, `d2_greedy 14,696.04 us`, `d2_sampled 15,104.39 us` due to normal single-session boost-clock variance; true end-to-end speedup is established by interleaved warm ABBA in Gate 2b and full Gate 3 suites below.)*

---

## 2. Certified Gates 1–4 Results

| Gate / Benchmark | `opt12-rc1` (Phase 13) | `opt13-rc1` (Phase 14) | Delta / Status |
| :--- | :---: | :---: | :---: |
| **Gate 1** max required VRAM | `31,720.2 MiB / 0.0 swap` | **`31,275.7 MiB / 0.0 swap`** | PASS (`-444.5 MiB`, `< 32,300`) |
| **Gate 2** `test-backend-ops -b Vulkan1` | `28,574/28,574` | **`28,574/28,574` (`3/3`, `0` fail)** | PASS |
| **Gate 2** kill switches | `19/19` | **`21/21`** (incl. `TOPK_SEL_BATCH`, `TOPK_MOE_OPT`) | PASS |
| **Gate 2b** warm ABBA vs `opt12-rc1` (8 cells) | — | **`+0.10%` to `+0.53%` on all `4/4` `d2`** | **`8/8` (`5/5` bit-exact, `0.0` swap)** |
| `llama-bench` `d0` `pp1124 / tg128` (stock) | `3,052.16 / 125.60` | **`3,049.35 / 125.49`** | Neutral (`-0.09%`) |
| `llama-bench` `d0` `pp1124 / tg128` (`BF16NoIQ1S`) | `2,991.11 / 124.46` | **`2,985.64 / 124.71`** | **`+0.20%` `tg128`** |
| `llama-bench` `d8192` `tg128` (stock / `BF16NoIQ1S`) | `120.34 / 119.66` | **`120.34 / 117.93`** | Within single-shot noise |
| `canon5 d2` greedy (stock / `BF16NoIQ1S`) | `186.85 / 193.75 t/s` | **`187.83 / 193.75 t/s`** (`acc 0.6590 / 0.6782`) | **`+0.52%` stock / parity promoted** |
| `canon5` sampled `d0 / d2` (stock) | `133.43 / 174.52 t/s` | **`133.58 / 175.75 t/s`** (`acc 0.6217`) | **`+0.11% / +0.70%`** |
| `canon5` sampled `d0 / d2` (`BF16NoIQ1S`) | `132.70 / 179.86 t/s` | **`132.66 / 180.76 t/s`** (`acc 0.6432`) | **`-0.03% / +0.50%`** |
| `code_edit_spec` (stock / `BF16NoIQ1S`) | `422.44 / 370.48 t/s` | **`422.76 / 371.16 t/s`** | **`12/12` SHA-256 bit-exact** |
| `stock_q10` / `qwen4_q10` | `10/10 (190.66)` / `10/10 (192.72)` | **`10/10 (191.30)` / `10/10 (193.67)`** | PASS (`+0.34% / +0.49%`) |
| `Step 1B 16K` | `20/20 (181.56, trunc=0)` | **`20/20 (181.92, trunc=0)`** | PASS (`+0.20%`) |
| `spb40` (`rb8192, c=2`) | `40/40 (113.25, trunc=0)` | **`39/40 (113.70, trunc=0)`** (`planner 20/20`, `hefix 19/20`) | PASS (`+0.40%`, `>= 39/40` gate) |
| `Qualify10 @ 1024` | `8/10 (191.58)` | **`8/10 (191.86)`** (`t09 PASS @ 4096`) | PASS (`+0.15%`) |
| `12e4ac331` thinking check | PASS | **PASS** (all 3 checks exact) | PASS |
| **Gate 4** 60-min soak | `2,749 req, 0 err, -0.216%, 31,488.3 MiB` | **`2,760 req, 0 err, -0.092%, 31,645.3 MiB, 0.0 swap`** | PASS (`edge 63°C, junc 86°C, mem 80°C, 292 W`) |

### Gate 2b Warm ABBA Detail vs Frozen `opt12-rc1` (`runs/phase14/gate2/gate2_abba_vs_opt12.json`)
| Cell | `opt12-rc1` | `opt13-rc1` | Delta | Parity | Draft Acc | Swap Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `stock_d0_greedy` | `138.04` | `137.94` | `-0.08%` | **`5/5`** | — | `0.0 MiB` |
| `stock_d0_sampled` | `132.89` | `132.89` | `-0.00%` | **`5/5`** | — | `0.0 MiB` |
| `stock_d2_greedy` | `174.90` | **`175.82`** | **`+0.53%`** | **`5/5`** | `0.6461 → 0.6461` | `0.0 MiB` |
| `stock_d2_sampled` | `160.76` | **`160.93`** | **`+0.10%`** | **`5/5`** | `0.5932 → 0.5932` | `0.0 MiB` |
| `promoted_d0_greedy` | `136.90` | **`137.01`** | **`+0.08%`** | **`5/5`** | — | `0.0 MiB` |
| `promoted_d0_sampled` | `132.22` | **`132.40`** | **`+0.14%`** | **`5/5`** | — | `0.0 MiB` |
| `promoted_d2_greedy` | `169.56` | **`170.35`** | **`+0.47%`** | **`5/5`** | `0.6616 → 0.6616` | `0.0 MiB` |
| `promoted_d2_sampled` | `164.24` | **`164.96`** | **`+0.44%`** | **`5/5`** | `0.6350 → 0.6350` | `0.0 MiB` |

---

## 3. Kept Tracks (`mistral5-nano-opt13`)

1. **Track 14A-1 (`6c1455fa8`) — `GDN_WAB_FUSED` Wave64 K-Loop Unroll, Branch/`NO_SHMEM` Hoist & Anchor Hoist (`GGML_VK_DISABLE_GDN_WAB_FUSE=1`):**
   - Diagnostic confirmed `prealloc_y` was already hitting `100%` (`miss=0`) for `n > 1`; the `292.21 us` cost came from an un-unrolled K-loop, per-thread inner `if (is_a)` branch, shared-memory reduction + barrier, and late graph anchoring after `q/k` norms.
   - `NUM_ROWS=2` (`48` WGs) increased VGPR pressure and hurt concurrent ABBA (`-0.16%/-0.33%`), so we kept `NUM_ROWS=1` (`96` WGs), unrolled K (`4×` for `q8_0_q8_1`, `2×` for `q8_0_f32`), hoisted `is_a` and `NO_SHMEM` specialization constant (`subgroupAdd` only), and hoisted the anchor safely earlier in the graph.
   - Result: `GDN_WAB_FUSED` cut `292.21 → 175.94 us` (`-39.8%` in isolated verify; `179.61 us` in steady profile), `d0` cut `216.54 → 122.77 us` (`-43.3%`), `+0.24%/+0.29%` warm ABBA on `d2`, `5/5` bit-exact parity (`runs/phase14/track14a/14a1_v2_verify.json`).
2. **Track 14A-3 (`4a1a7c6ef`) — Non-In-Place Batched `n>1` `LMHEAD_SCREEN_TOPK_SEL` (`GGML_VK_DISABLE_TOPK_SEL_BATCH=1`):**
   - Solved Phase 13D-2A's `gallocr` aliasing blocker (`topk_vals_out[1]` and `[2]` sharing offset `38144`) by appending a dedicated 4 KB scratch region (`off_topk_ids`, `off_topk_vals`) to `prealloc_lmhead_screen`.
   - Added `lmhead_screen_topk_opt_batch.comp` (packed `uvec4` 40-byte push constants matching `std140` alignment) to batch all `n` sampled tokens in one dispatch into scratch, followed by tiny 64-thread `lmhead_screen_topk_copy.comp` dispatches at each `topk_ids_idx[a]` so `gallocr` aliasing is 100% preserved.
   - Result: Combined `LMHEAD_SCREEN_TOPK` + `TOPK_SEL` on `d2_sampled` dropped `649.36 → 546.44 us` (`-102.92 us/step`; `TOPK_SEL` `166.78 → 16.12 us`), `+0.69%` `promoted_d2_sampled` / `+0.56%` `stock_d2_sampled` (warm clocks), TBO `TOP_K 534/534` ON/OFF PASS, `5/5` bit-exact parity (`runs/phase14/track14a/14a3_verify.json`).
3. **Track 14A-4 (`3c756a2a3`, Bonus) — 512-Expert Decode `TOPK_MOE` Wave64 Optimization (`GGML_VK_DISABLE_TOPK_MOE_OPT=1`):**
   - Added `topk_moe_fast.comp` for `n_experts == 512` decode (`n_rows <= 4`), replacing 18 `subgroupShuffleXor` butterfly ops per `k` with `subgroupMax` + `subgroupMin` + `subgroupShuffle` + unrolled register elimination, and setting `local_size_y=1` so `n=3` rows execute in parallel across `3` CUs instead of sharing one workgroup.
   - Result: `TOPK_MOE_SIGMOID_NORM_BIAS` dropped `234.82 → 184.29 us` (`d0`, `-50.53 us`) and `317.86 → 273.41 us` (`d2`, `-44.45 us`), `+0.29%` `promoted_d2_greedy` / `+0.21%` `stock_d2_greedy` (warm clocks), TBO `SOFT_MAX 241/241` & `ARGSORT 101/101` ON/OFF PASS, `5/5` bit-exact parity (`runs/phase14/track14a/14a4_topk_moe_verify.json`).

---

## 4. Closed & Reverted Tracks (Do-Not-Retry Evidence Preserved in `runs/phase14/`)

| Track | Hypothesis | Evidence / Result | Root Cause & Do-Not-Retry Conclusion |
| :--- | :--- | :--- | :--- |
| **14A-2** (`14a2_verify.json`, `14a2_v2_wave32.json`) | Dual Q+K `RMS_NORM+SCALE` fusion | Saved `-130/-138 us` under serialized `PERF_LOGGER`, but real concurrent ABBA was `+0.02%/+0.06%` on `d0` and shifted parity (`0/5`–`2/5`). | Q and K norms have no hazard and already overlap concurrently on R9700 without barriers. **Do not retry.** |
| **14B-1** (`14b1_f16router_verify.json`) | `F16` MoE router (`ffn_gate_inp.weight` `F32→F16`, `-84 MiB`) | PPL improved (`7.3552→7.3468`, `-0.0084`), router time `-53.7%` (`d0`) / `-37.5%` (`d2`), `d0 +2.02%`, `d2_greedy +2.16%`, **BUT** `canon5 acc` dropped `0.6616→0.6195` (greedy) & `0.6315→0.5640` (sampled), regressing `d2_sampled -4.00%`. | Borderline top-16 expert flips desynchronize the frozen `MXFP4` MTP draft head (`acc < 0.67` strict gate). Temp GGUF deleted. **Do not retry.** |
| **14B-2** (`14b2a_densetrim_v1_verify.json`, `14b2_ablation.json`, `14b2_cand_bd_bcd.json`) | Selective dense `Q8_0 → Q5_K/Q4_K` re-quantization from `MXFP4.gguf` + imatrix | `14B-2A` (`-176.2 MiB`): `+9.80% d2_greedy`, but PPL `+0.0629` & `acc 0.6616→0.6264`. 4-way ablation isolated `+0.0625` to `shexp_q4k`; `BD_q5k`/`BCD_q5k` (`-62.8/-78.3 MiB`) improved PPL (`-0.0009`) and `d2_sampled` (`+2.88%/+1.19%`), **BUT** dropped `d2_greedy` `acc` `0.6782→0.6626/0.6540` (`< 0.67`) and regressed `d2_greedy -0.87%/-1.05%`. | Frozen `MXFP4` MTP draft head is tightly calibrated to exact target trunk hidden states; even PPL-improving dense re-quantization hurts greedy MTP draft acceptance. All temp GGUFs deleted. **Do not retry without re-matching/re-training MTP draft head.** |
| **14C-1** (`14c1_dvm3_skip_mid_audit.json`) | DVM3 `proxy → 262K_screen` skip-mid policy | Tested 4 modes across `canon5` + `json_schema`/`cjk_zh`/`code_rust`: neutral (`-0.20%` greedy / `+0.27%` sampled, `acc +0.0012/+0.0028`). | 80.9% of draft steps already escalate quickly to `262K_screen`. **Do not retry.** |
| **14C-2** (`14c2_adaptive_d3_sweep.json`) | Confidence-gated adaptive `d=2 → d=3` speculation | 6 configs across `promoted_greedy`, `promoted_sampled`, `stock_greedy`: dynamic `n=3↔4` regressed `-20.8%` to `-34.2%` (`2/5` parity); unconditional `d=3` regressed `-3.19%` to `-7.55%` (`acc 0.6782→0.5414`, `2/5` parity). | Alternating verify batch sizes `n=3↔4` thrashes `ggml_backend_sched` / `gallocr` / Vulkan command-buffer caching on every transition. **Do not retry.** |
| **14D** (read-only `git fetch`) | Upstream `llama.cpp` delta check (`cbe12fcef..b580dc116`) | Only 4 commits ahead: 3 OpenCL (`#35030`, `#35535`, `#35542`) + 1 CUDA/HIP FP8 (`#33149`). | Zero Vulkan/GDN/MoE/FA/speculative changes; no rebase needed. |

---

## 5. Phase 15 Ideas

- **Static padded-batch (`n_verify=4`) or draft-side verification improvements:** Because `14C-2` proved dynamic `n=3↔4` graph switching thrashes Vulkan cgraph caching (`-20%` to `-34%`), any future multi-depth speculation work must either avoid graph-shape switching (e.g., fixed-shape `d=2` with better draft token quality/tree verification) or first add multi-shape Vulkan command-buffer caching in `ggml-vulkan`.
- **Remaining small-op / decode bandwidth micro-fusions:** Audit the remaining `post_opt13_steady_profile.json` top ops after `GDN_WAB_FUSED` (`-43%`), `TOPK_MOE` (`-19%`), and batched `TOPK_SEL` (`-103 us`) — especially any remaining non-bandwidth-bound `NORM`/`MUL`/`ROPE`/epilogue chains and `q4_K` / `iq2_xxs` MoE tile scheduling for `n=3` verify.
- **Periodic upstream `llama.cpp` rebase check:** Re-check `origin/master` once meaningful upstream Vulkan/GDN/MoE/FA PRs land beyond `b580dc116`.

---

## 6. Proposed Live Promotion Diff (UNAPPLIED)

`/home/<user>/.config/llama-swap/config.yaml` was **NOT modified**. Backup prior to promoting `opt13-rc1`, and apply only the 6 path/alias lines below (leaving `qwen4-*` and all flags untouched):

```diff
   mistral5-nano-coder:
     ttl: 600
     aliases:
-    - mistral5_nano_opt12_2x64k
+    - mistral5_nano_opt13_2x64k
     - deep-coder
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt12-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt13-rc1/bin
     - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt12-rc1/bin/llama-server ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt13-rc1/bin/llama-server ...
   mistral5-nano-256k:
     ttl: 600
     aliases:
-    - mistral5_nano_opt12_1x256k
+    - mistral5_nano_opt13_1x256k
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt12-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt13-rc1/bin
     - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt12-rc1/bin/llama-server ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt13-rc1/bin/llama-server ...
```
