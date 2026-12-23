# Phase 13 Report — `mistral5-nano-opt12-rc1`

**Date:** 2026-12-22
**Host:** DISIRI (AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6, `64 MiB` Infinity Cache)
**Release tag:** `mistral5-nano-opt12-rc1`
**`llama.cpp` branch:** `mistral5-nano-opt12` @ `0da4e9859a81e3f7ab3b4744c372a66013028ea5` (**57 patches** off upstream `origin/master @ cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`, tree SHA `89ac47d5c9e6ade87e897aa65137a845f3cdd3c5`)
**Frozen binary dir:** `builds/mistral5-nano-opt12-rc1/bin/` (`135` files; note `--version` prints `ce59de60a` because the binary was compiled right before committing `0da4e9859` with identical source)
**Fallback branch (untouched):** `mistral5-nano-opt11` @ `52722ff1239938b370da335c42046778b3de1d3c` (live on `fleet-inference.service`)
**Pre-rebase backup branch:** `mistral5-nano-opt12-pre-rebase` @ `65cbabcd6f2e9ea45b22c67ae9dcc5ab03269a99`
**External pushes / PRs:** `0` / `0`
**Live `config.yaml` modified:** `false` (proposed UNAPPLIED diff at end of this report)

---

## 1. Executive Summary

Phase 13 evaluated every track from `PHASE13_HANDOFF.md` (`13A`–`13E`), rebased onto upstream `llama.cpp` `origin/master @ cbe12fcef` (`+45` upstream commits), and certified `mistral5-nano-opt12-rc1` across **Gates 1–4** with **`5/5` bit-exact parity** on all 8/8 Gate 2b warm ABBA cells, **`12/12` SHA-256 bit-exact `CES`**, **`Step 1B 16K 20/20`**, and an all-time record **`spb40 40/40`**!

### Steady-State Kernel Profile (`runs/phase13/profiles/post_opt12_steady_profile.json` vs `opt11-rc1`)
| Cell | `opt11-rc1` | `opt12-rc1` | Delta |
| :--- | :---: | :---: | :---: |
| `d0_greedy` | `10,506.99 us` | **`10,018.02 us`** | **`-488.97 us (-4.65%)`** |
| `d0_sampled` | `10,698.24 us` | **`10,287.76 us`** | **`-410.48 us (-3.84%)`** |
| `d2_greedy` `target_verify(n=3)` | `15,319.10 us` | **`14,600.55 us`** | **`-718.55 us (-4.69%)`** |
| `d2_sampled` `target_verify(n=3)` | `15,799.59 us` | **`15,138.62 us`** | **`-660.97 us (-4.18%)`** |

Key steady-state highlights on `d2_greedy`: `GDN_PAD_FUSED` dropped `595.37 → 472.16 us`, `q4_K m=12288` median held steady at `49.67 us` (`min 39.35`, `max 50.97`), and `draft_step` held steady at `424.81 us` (`opt11-rc1`: `424.79 us`).

---

## 2. Certified Gates 1–4 Results

| Gate / Benchmark | `opt11-rc1` (Phase 12) | `opt12-rc1` (Phase 13) | Delta / Status |
| :--- | :---: | :---: | :---: |
| **Gate 1** max required VRAM | `31,720.5 MiB / 0.0 swap` | **`31,720.2 MiB / 0.0 swap`** | PASS (`-0.3 MiB`, `< 32,300`) |
| **Gate 2** `test-backend-ops -b Vulkan1` | `28,382/28,382` | **`28,574/28,574` (`3/3`, `0` fail)** | PASS (`+192` upstream tests) |
| **Gate 2** kill switches | `17/17` | **`19/19`** (incl. `GDN_WAB_FUSE`, `GDN_EPILOGUE_FUSE`) | PASS |
| **Gate 2b** warm ABBA vs `opt11-rc1` (8 cells) | — | **`+0.83%` to `+2.03%`** | **`8/8` (`5/5` bit-exact, `0.0` swap)** |
| `llama-bench` `d0` `pp1124 / tg128` (stock) | `3,052.36 / 122.91` | **`3,052.16 / 125.60`** | **`+2.19%` `tg128`** |
| `llama-bench` `d0` `pp1124 / tg128` (`BF16NoIQ1S`) | `2,961.36 / 122.17` | **`2,991.11 / 124.46`** | **`+1.00%` `pp`, `+1.87%` `tg128`** |
| `llama-bench` `d8192` `tg128` (stock / `BF16NoIQ1S`) | `118.35 / 117.32` | **`120.34 / 119.66`** | **`+1.68% / +1.99%`** |
| `canon5 d2` greedy (stock / `BF16NoIQ1S`) | `183.07 / 190.90 t/s` | **`186.85 / 193.75 t/s`** (`acc 0.6590 / 0.6782`) | **`+2.06% / +1.49%`** |
| `canon5` sampled `d0 / d2` (stock) | `131.17 / 172.01 t/s` | **`133.43 / 174.52 t/s`** (`acc 0.6217`) | **`+1.72% / +1.46%`** |
| `canon5` sampled `d0 / d2` (`BF16NoIQ1S`) | `130.29 / 177.45 t/s` | **`132.70 / 179.86 t/s`** (`acc 0.6432`) | **`+1.85% / +1.36%`** |
| `code_edit_spec` (stock / `BF16NoIQ1S`) | `422.24 / 369.93 t/s` | **`422.44 / 370.48 t/s`** | **`12/12` SHA-256 bit-exact** |
| `stock_q10` / `qwen4_q10` | `10/10 (187.28)` / `10/10 (190.22)` | **`10/10 (190.66)` / `10/10 (192.72)`** | PASS (`+1.80% / +1.31%`) |
| `Step 1B 16K` | `20/20 (178.75, trunc=0)` | **`20/20 (181.56, trunc=0)`** | PASS (**`+1.57%`**) |
| `spb40` (`rb8192, c=2`) | `39/40 (113.21, trunc=0)` | **`40/40 (113.25, trunc=0)`** | PASS (**first ever `40/40`!**) |
| `Qualify10 @ 1024` | `8/10 (187.52)` | **`8/10 (191.58)`** (`t09 PASS @ 4096`) | PASS (`+2.17%`) |
| `12e4ac331` thinking check | PASS | **PASS** (all 3 checks exact) | PASS |
| **Gate 4** 60-min soak | `2,711 req, 0 err, -0.224%, 31,458.3 MiB` | **`2,749 req, 0 err, -0.216%, 31,488.3 MiB, 0.0 swap`** | PASS (`edge 63°C, junc 86°C, mem 80°C, 293 W`) |

### Gate 2b Warm ABBA Detail vs Frozen `opt11-rc1` (`runs/phase13/gate2/gate2_abba_vs_opt11.json`)
| Cell | `opt11-rc1` | `opt12-rc1` | Delta | Parity | Draft Acc | Swap Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `stock_d0_greedy` | `134.36` | **`136.89`** | **`+1.89%`** | **`5/5`** | — | `0.0 MiB` |
| `stock_d0_sampled` | `129.80` | **`132.06`** | **`+1.74%`** | **`5/5`** | — | `0.0 MiB` |
| `stock_d2_greedy` | `173.51` | **`176.46`** | **`+1.69%`** | **`5/5`** | `0.6500 → 0.6500` | `0.0 MiB` |
| `stock_d2_sampled` | `158.24` | **`160.04`** | **`+1.14%`** | **`5/5`** | `0.5868 → 0.5868` | `0.0 MiB` |
| `promoted_d0_greedy` | `133.18` | **`135.88`** | **`+2.03%`** | **`5/5`** | — | `0.0 MiB` |
| `promoted_d0_sampled` | `128.88` | **`131.12`** | **`+1.73%`** | **`5/5`** | — | `0.0 MiB` |
| `promoted_d2_greedy` | `177.04` | **`178.50`** | **`+0.83%`** | **`5/5`** | `0.6791 → 0.6791` | `0.0 MiB` |
| `promoted_d2_sampled` | `166.09` | **`168.57`** | **`+1.49%`** | **`5/5`** | `0.6068 → 0.6068` | `0.0 MiB` |

*(Note: in `runs/phase13/gate2/gate2_ops.json`, `FINE_SYNC` was confirmed via `r=10` `tg128` [`ON 123.71 ± 2.15` vs `OFF 123.59 ± 2.01`] after initial 1-shot `tg128` drifted `0.13%` (`125.23` vs `125.40`). Raw initial value is preserved in `fine_sync_toggle_r1_raw`.)*

---

## 3. Kept Tracks (`mistral5-nano-opt12`)

1. **Track 13C-1 (`831f0bb07`) — `GDN_WAB_FUSED` (`GGML_VK_DISABLE_GDN_WAB_FUSE=1`):**
   - Fuses GDN `w_a` (`q8_0 m=24`) + `w_b` (`q8_0 m=72`) sharing the same `x` into a single `m=96` dispatch with split epilogues (`ADD+SOFTPLUS+MUL` + optional clamp vs `SIGMOID`), eliminating 32 dispatches + 32 redundant barriers/re-reads.
2. **Track 13C-2 (`ce59de60a`) — `GDN_POST_EPILOGUE` + O(1) `has_ext_use_o1` (`GGML_VK_DISABLE_GDN_EPILOGUE_FUSE=1`):**
   - Fuses post-recurrence `CONT` + `MUL(silu(z))` + `RMS_NORM` + `RESHAPE` + `MUL(ssm_norm)` (supporting `{v}` broadcast) into a single shader, eliminating 64–96 tiny dispatches/step.
   - Replaced O(N²) `has_ext_use` linear scans in both `13C-1` and `13C-2` planners with O(1) `ggml_node_get_use_count` + sorted `view_refs` (`+3.30 t/s` host overhead gain alone).
3. **Track 13C-3 (`0da4e9859`) — Wave64 Bit-Exact Alignment (`gdn_wab_q8_0_q8_1.comp` + Wave64 `gdn_wab_q8_0_f32.comp` + Wave64 `gdn_post_epilogue_f32.comp`):**
   - Pre-`13C-3` Gate 3 caught `Step 1B 16K 19/20`, `CES 5/12`, and `promoted_d2` `acc 0.6791 → 0.6472` (`-0.63%/-0.66%` ABBA). A 5-way isolation (`opt12_both_off` = `5/5` bit-exact to `opt11-rc1`) proved the rebase was 100% bit-exact and the shift came solely from `13C-1` using FP32 `x` for `n > 1` (instead of `Q8_1_x4` `dp4a`) and `13C-2` using Wave32 paired `y0^2+y1^2` (instead of Wave64 1-lane-per-element `subgroupAdd`).
   - Aligning all three shaders to R9700 Wave64 (and adding `gdn_wab_q8_0_q8_1.comp` reusing `ctx->prealloc_y` `block_q8_1_x4` for `n > 1`) restored **`5/5` bit-exact parity across all 8/8 Gate 2b cells**, **`12/12` `CES`**, **`20/20` `Step 1B 16K`**, and **`40/40` `spb40`**.
4. **Track 13E — Upstream `llama.cpp` Rebase (`3d945ca5d → cbe12fcef`, `+45` commits):**
   - Skipped duplicate cherry-pick `15eaacb20` (merged upstream as PR `#35102` / `107750a25`).
   - Resolved 1 conflict in `a4b1acb8e` (`ggml-vulkan.cpp`: preserved `mmid_iq_w32_ok` + PR `#27332` `ctx` parameter on `ggml_vk_use_mul_mat_vec_id`).
   - Pulled PR `#35377` (FP8 KV FA), `#27332` (non-coopmat2 `MUL_MAT_VEC_ID` density gate), `#35448` (view placement order), `#35202` (copy sync), `#34419` (short-row `get_rows`), `#35044` (coopmat1 flip FA partial KV tiles), `#35486` (ggml meta compute views), and cpp-httplib `0.72.0`.
   - `git am --3way` verified **57/57** clean round-trip matching exact tree SHA `89ac47d5c9e6ade87e897aa65137a845f3cdd3c5`.

---

## 4. Closed & Reverted Tracks (Evidence Preserved in `runs/phase13/`)

| Track | Hypothesis | Evidence / Result | Root Cause |
| :--- | :--- | :--- | :--- |
| **13A** (`13a_verify.json`, `13a_fp32_probe.json`) | RDNA4 `q6_K` `mmvq` (`Q8_1`) or barrier-free FP32 direct `scales` | `Q8_1`: broke `5/5` parity (`0/5`–`2/5`), dropped `acc`, regressed `d0` (`877.38→957.38 us`) & `d2` (`1060.62→1094.54 us`). Barrier-free FP32: `d0 -32.15 us`, `d2 -32.36 us` (below `>= 60 us/step` gate). | GDN `l.wo`/`l.wg` sensitive to activation quantization; FP32 micro-tweaks too small. |
| **13B** (`13b_verify.json`, `13b_g_sweep.json`) | Single-dispatch FP32 router + `TOPK_MOE_SIGMOID_NORM_BIAS` (atomic-last-WG) | `G=64/128/256/512` (incl. 4× unrolled): all slower than separate dispatches (`d0 705–1015 vs 631.67 us`, `d2 768–1321 vs 790.22 us`, ABBA `-1.01%` to `-1.95%`). | `coherent` + `memoryBarrierBuffer()` + `atomicAdd` flushes GL0/L2 on `gfx1201`. |
| **13D-1** (`13d1_mdraft512.json`, `13d1_dvm3_audit.json`) | `M_draft=512` & DVM3 drop-128K cooldown | `M_draft=512` neutral (`-0.26%` to `+0.23%`, kept `1024`). Cooldown severely hurt `acc` on all 7 prompts (`mean_acc 0.5849 → 0.5138–0.5493`, `cjk 0.4819 → 0.4205–0.4419`, `py_quicksort 0.7132 → 0.6081`). | `262K_screen` delivers far higher draft acceptance than pruned `32K`/`64K` tiers. |
| **13D-2A** (`13d2_topk_batch_verify.json`) | In-place batched `n=3` `LMHEAD_SCREEN_TOPK_SEL` | Safety check caught `gallocr` aliasing on `d2_sampled`: `topk_vals_out[1]` and `[2]` share offset `38144`. | Cannot batch in-place safely without breaking `gallocr` buffer reuse. |
| **13D-2B** (`13d2_gdn_lanes_verify.json`) | `rep=1`-only `lanes_per_column=32`, `subgroup=64` for `S_V=64` on AMD | TBO `105/105` ON/OFF, `5/5` parity, `2/2` `-np 2` parity, but `GDN_PAD_FUSED` only `-6.91 us` (`609.21→602.30 us`); ABBA `stock_d2 -0.08%`, `promoted_d2 +0.15%`. | Below `>= +0.2%` on both `stock` and `promoted`. |

---

## 5. Phase 14 Ideas

- **Skip `32K`/`64K` DVM3 tiers altogether:** Track 13D-1 revealed that `262K_screen` dramatically outperforms pruned `32K`/`64K` draft tiers across coding and multilingual prompts (`py_quicksort` dropped `-0.105` in `acc` when cooled down to `32K`). Evaluate a streamlined `proxy → 262K_screen` policy (measuring net `tps` vs `acc` across `canon5` + multilingual + coding prompts).
- **Non-in-place `TOPK_SEL` batching** (`148.3 us` budget on `d2_sampled`) using a dedicated scratch buffer outside `gallocr` alias slots.
- **Selective router `f16` storage** (quality-gated with PPL / `Step 1B 16K` / `Qualify10`) to halve the `~400–470 us/step` FP32 router read budget without `atomicAdd`.
- **Confidence-gated speculative depth-3 verification** (expanding beyond `d2` only when draft probability is high, avoiding `10C-3`'s unconditional `d4` penalty).

---

## 6. Proposed Live Promotion Diff (UNAPPLIED)

`/home/<user>/.config/llama-swap/config.yaml` was **NOT modified**. Backup prior to promoting `opt12-rc1`, and apply only the 6 path/alias lines below (leaving `qwen4-*` and all flags untouched):

```diff
   mistral5-nano-coder:
     ttl: 600
     aliases:
-    - mistral5_nano_opt11_2x64k
+    - mistral5_nano_opt12_2x64k
     - deep-coder
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt11-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt12-rc1/bin
     - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt11-rc1/bin/llama-server ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt12-rc1/bin/llama-server ...
   mistral5-nano-256k:
     ttl: 600
     aliases:
-    - mistral5_nano_opt11_1x256k
+    - mistral5_nano_opt12_1x256k
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt11-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt12-rc1/bin
     - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt11-rc1/bin/llama-server ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt12-rc1/bin/llama-server ...
```
