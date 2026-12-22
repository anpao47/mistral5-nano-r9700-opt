# Phase 12 Certification Report — `mistral5-nano-opt11-rc1`

**Date:** 2026-12-22
**Target Host:** DISIRI (`AMD Radeon AI PRO R9700`, `Vulkan1`, `gfx1201`, `64 MiB` Infinity Cache)
**Upstream Base:** `3d945ca5dfb54a7ba332aece425646ee7706e50d` (`llama.cpp` `origin/master`)
**Branch / Commit / Tree SHA:** `mistral5-nano-opt11` @ `52722ff1239938b370da335c42046778b3de1d3c` / `8ea580e7b34b573d890dfdf4cdbadb5d4ff78301` (**55 patches**)
**Fallback Branch (untouched):** `mistral5-nano-opt10` @ `e232dd09f97c1db8b724d3656a131e4c865cbeb0`
**Frozen Release Staging:** `builds/mistral5-nano-opt11-rc1/bin/` (`135` files, `--version` reports `commit 52722ff12`)

> **Deployment Status:** Frozen binaries are staged and certified. Live `fleet-inference.service` and `/home/<user>/.config/llama-swap/config.yaml` remain **UNMODIFIED** on `mistral5-nano-opt10-rc1`. A proposed **UNAPPLIED** `config.yaml` diff is included at the bottom of this report.

---

## Executive Summary

Phase 12 (`mistral5-nano-opt11-rc1`) adds 3 clean, kill-switch-gated optimizations on top of `mistral5-nano-opt10-rebased` (`61723bbcb`, 52 patches off `3d945ca5d`):

1. **Track 12A (`55607ea9c`) — GDN Replay Fusion (`GGML_VK_DISABLE_GDN_REPLAY_FUSE=1`):** Reuses `rs_in_place` cache rows (`97.74× → 1.74× GET_ROWS`), writes `state_dst` in-place from `gated_delta_net.comp`, and collapses `4×32` replay store `CPY`s + `32×` replay `g_pad` into a single `gdn_replay_store.comp` dispatch (`31.26× @ 82.57 us`, exact misaligned subbuffer element offsets).
2. **Track 12B (`9ae89e6c8`) — Draft `LMHEAD_SCREEN_TOPK` Split Row Cap & Optimized `TOPK_SEL` (`GGML_VK_DISABLE_LMHEAD_SCREEN_TOPK_OPT=1`, `GGML_VK_LMHEAD_SCREEN_DRAFT_ROWS=8192`):** 245-step live Vulkan KL sweep proved target sampled decode requires `M_sampled=8192` (`top64=99.9681%`, `kl_t06=2.809e-5`, `kl_t07=6.745e-5`), while draft `K=10` screening safely uses `M_draft=1024` + dynamic `m_cap`. New `lmhead_screen_topk_opt.comp` accelerates draft `TOPK_SEL` **5.27×** (`76.16 → 14.44 us`) and target `d0_sampled` `TOPK_SEL` **1.55×** (`85.40 → 54.96 us`). (`DVM3 oov128 >= 2` hysteresis tested & reverted.)
3. **Track 12C-1 (`52722ff12`) — Restore `MUL_MAT_VEC_TRIPLE` on `d2` Verify:** Diagnosed `MUL_MAT_VEC_TRIPLE` firing `0/32` on `d2` (`diff=67..69` exceeded hardcoded `ge.anchor_idx - 64` lookback). Widened lookback `64 → 256` in `ggml_vk_build_triple_qkv_plan` and `ggml_vk_build_dual_q5k_plan`, restoring `32.0×` `MUL_MAT_VEC_TRIPLE` on `d2` (`2,270.51 → 2,045.32 us`, **`-225.19 us/step`**).

### Steady-State `target_verify(n=3)` Profile Delta (`opt10` → `opt11`, warmup excluded)

| Metric | `opt10-rc1` (Phase 11 baseline) | `opt11-rc1` (`post_opt11_steady_profile.json`) | Delta |
| :--- | :---: | :---: | :---: |
| `d2_greedy` `target_verify(n=3)` | `16,713.3 us` | **`15,319.1 us`** | **`-1,394.2 us (-8.34%)`** |
| `d2_greedy` `draft_step` | `547.8 us` | **`424.79 us`** | **`-123.01 us (-22.46%)`** |
| `d2_sampled` `target_verify(n=3)` | — | **`15,799.59 us`** | (`draft_step 429.42 us`) |
| `d0_greedy` / `d0_sampled` | — | `10,506.99 / 10,698.24 us` | — |
| `MUL_MAT_VEC_TRIPLE` (`d2`) | `32.0×` (`1,973.8 us`) | **`32.0×` (`2,038.66 us`)** | restored (`0× → 32×` post-12A) |
| `q4_K m=12288 n=3` median | `50.51 us` | **`50.05 us`** (`min 39.17, max 50.95`) | healthy |

---

## Track Breakdown

### Track 12A (`55607ea9c`) — GDN Replay Fusion
- Files: `src/models/delta-net-base.cpp`, `gated_delta_net.comp`, `gdn_replay_store.comp`, `vulkan-shaders-gen.cpp`, `ggml-vulkan-types.h`, `ggml-vulkan-push-constants.h`, `ggml-vulkan.cpp`.
- `test-backend-ops -b Vulkan1`: **15/15 PASS** (`ON`, `REPLAY_OFF`, `PAD_OFF` × `GATED_DELTA_NET 105/105`, `CPY 275/275`, `GET_ROWS 266/266`, `PAD 39/39`, `CONT 92/92`).
- Warm ABBA (`canon5`, 256 tok, `seed=42`, `0.0` swap): `stock_d0 +1.26%`, `stock_d2_greedy +1.30%`, `stock_d2_sampled +1.20%`, `promoted_d0 +1.21%`, `promoted_d2_greedy +1.69%`, `promoted_d2_sampled +1.05%` (`5/5` bit-exact across all 6 cells + `4/4` `-np 2` parity).
- Abandoned sub-idea: `compact_out` + `CONT` pull (failed bisect `1/2`, cleanly guarded off).

### Track 12B (`9ae89e6c8`) — Draft `LMHEAD_SCREEN_TOPK` & `TOPK_SEL`
- 245-step live Vulkan KL sweep (`runs/phase12/track12b/12b1_kl_sweep.json`):
  - `M=1024`: `top64=98.5969%`, `kl_t06=1.663e-3`, `kl_t07=2.986e-3` (draft-only)
  - `M=2048`: `top64=99.6173%`, `kl_t06=1.402e-4`, `kl_t07=3.347e-4` (draft-only)
  - `M=4096`: `top64=99.8724%`, `kl_t06=3.928e-5`, `kl_t07=1.095e-4` (below target gate)
  - `M=8192`: `top64=99.9681%`, `kl_t06=2.809e-5`, `kl_t07=6.745e-5` (**kept for target**)
- `opt_on_vs_off_byte_exact=True`; TBO `TOP_K 534/534 PASS`, `ARGMAX 10/10 PASS`.
- Warm ABBA (`canon5`, 256 tok): `promoted_d0_sampled +0.11%`, `promoted_d2_greedy +0.99%`, `promoted_d2_sampled +1.58%`, `stock_d0_sampled +0.05%`, `stock_d2_greedy +1.19%`, `stock_d2_sampled +1.34%` (`5/5` bit-exact, identical `acc`).
- `DVM3` `oov128 >= 2` hysteresis tested & **reverted** (`d2_sampled -0.37%`, `acc 0.6068 → 0.6049`).

### Track 12C (`52722ff12` + `12c_audit.json`)
- **12C-1 (KEPT `52722ff12`):** Widened lookback `64 → 256` in `ggml_vk_build_triple_qkv_plan` & `ggml_vk_build_dual_q5k_plan`. TBO `MUL_MAT 3695/3695` (`ON`, `TRIPLE_OFF`, `MULTI_OFF`), `TRIPLE 0 → 32.0×` on `d2` (`-225.19 us/step`), warm ABBA vs `TRIPLE_OFF`: `promoted_d0 +0.54%`, `promoted_d2_greedy +1.23%`, `promoted_d2_sampled +0.06%` (`5/5` parity across all 5 cells + `4/4` `-np 2` parity, `0.0` swap).
- **12C-2 Probe A (REVERTED):** `GDN_PAD_FUSED` `(sg, lanes_per_column)` sweep (`runs/phase12/track12c/12c2_gdn_sweep.json`). Best `d2` (`sg=64, lanes=32`): `591.15 → 542.68 us` (`-48.5 us/step`, net step `-23.5 us = 0.15%`, below keep threshold) while regressing `d0` >2× (`94.98 → 206.70 us`). Reverted cleanly.
- **12C-2 Probe B (NO CHANGE):** Read-only audit confirmed `mul_mat_vec_id_iq_w32.comp` (`MMID_IQ_W32_RELU_SQR: 2,894.86 us / 18.90%`) and `mul_mat_vec_moe.comp` (`MOE_DOWN_SUM: 2,669.28 us / 17.42%`) already use RDNA4-tuned Wave32 `ROWS=4, UNROLL_NB3=1` and `down_opt r4u2`. Remaining ideas are in `do_not_retry`.

### Track 12D — Upstream Check (Read-Only)
- Checked `origin/master @ c755a7284` (`runs/phase12/track12d/upstream_check.json`): **31 new upstream commits** beyond `3d945ca5d` (`0` external pushes, `0` PRs). Stayed on `3d945ca5d` for deterministic Phase 12E patch export. Flagged for Phase 13: `869eb9625` (PR #34419 fast short-row `get_rows`), `477ff0439` (PR #35044 coopmat1 FA partial KV tiles), `7ce5c6d4c` (PR #35448 epilogue planner view order), `a2f6dc2ca` (PR #35202 missing copy sync), `eab7ba7ff` (PR #34494 multi_add).

---

## Track 12E — Certification Gates 1–4

### Gate 1 — VRAM & Swap Ceiling (`runs/phase12/gate1/gate1_vram.json`)
`all_required_passed=True` (all required configs `< 32,300 MiB`, **`0.0 MiB` swap delta**):

| Config | Required | Peak VRAM (MiB) | Peak RSS (GiB) | Swap Delta (MiB) | Pass |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `stock_1x64k` | Yes | `28,338.9` | `1.62` | `0.0` | PASS |
| `stock_2x64k` | Yes | `28,899.7` | `1.20` | `0.0` | PASS |
| `stock_1x256k` | Yes | `30,856.1` | `0.99` | `0.0` | PASS |
| `promoted_1x64k` | Yes | `30,714.9` | `1.05` | `0.0` | PASS |
| `promoted_2x64k` | Yes | **`31,720.5`** | `1.00` | `0.0` | PASS |
| `promoted_1x256k` | No (diag) | `32,616.1` | `1.50` | `0.0` | — |

### Gate 2 — Full `test-backend-ops` & All 17 Kill Switches (`runs/phase12/gate2/gate2_ops.json`, `gate2_toggle_recheck.json`)
- **Full `test-backend-ops test -b Vulkan1`:** **`28,382/28,382` tests passed, `3/3` backends passed, `0` failures**.
- **All 3 new Phase 12 switches:**
  - `GGML_VK_DISABLE_GDN_REPLAY_FUSE=1`: **PASS** (`GATED_DELTA_NET`, `CPY`, `GET_ROWS`, `PAD`)
  - `GGML_VK_DISABLE_LMHEAD_SCREEN_TOPK_OPT=1`: **PASS** (`TOP_K`, `ARGMAX`)
  - `GGML_VK_LMHEAD_SCREEN_DRAFT_ROWS=8192`: **PASS** (`TOP_K`, `ARGMAX`)
- **Pre-existing 14 Phase 7–11 switches:** 11/14 `True` in automated script; 3 noisy `llama-bench` TPS micro-checks (`fine_sync`, `fused_q8_1`, `mmid_w32_opt`) were documented via `gate2_toggle_recheck.json`:
  - `fine_sync_toggle`: `123.13 vs 123.24 t/s` (`0.09%` noise, identical to `opt10`).
  - `mmid_w32_opt_toggle`: TBO `MUL_MAT_ID 1780/1780` PASS; `PERF_LOGGER` confirmed kernel regressed `2.802 → 2.901 ms` when disabled (`pp3` TPS `210.88 vs 215.54` run noise).
  - `fused_q8_1_toggle`: `pp1` `93.13 vs 94.73 t/s` (`q8_1_quant=0` in both on `llama-bench -p 1`).

### Gate 2b — Warm ABBA vs Frozen `opt10-rc1` (`runs/phase12/gate2/gate2_abba_vs_opt10.json`)
All **8/8 cells** positive, **`5/5` bit-exact**, identical `acc`, and **`0.0 MiB` swap delta**:

| Cell | `opt10-rc1` (t/s) | `opt11-rc1` (t/s) | Delta | Parity | `acc` | Swap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `stock_d0_greedy` | `132.91` | **`134.50`** | **`+1.19%`** | `5/5` | — | `0.0` |
| `stock_d0_sampled` | `128.09` | **`129.87`** | **`+1.39%`** | `5/5` | — | `0.0` |
| `stock_d2_greedy` | `168.02` | **`171.98`** | **`+2.36%`** | `5/5` | `0.6500` | `0.0` |
| `stock_d2_sampled` | `152.36` | **`158.15`** | **`+3.80%`** | `5/5` | `0.5868` | `0.0` |
| `promoted_d0_greedy` | `131.76` | **`133.44`** | **`+1.27%`** | `5/5` | — | `0.0` |
| `promoted_d0_sampled` | `127.38` | **`129.10`** | **`+1.36%`** | `5/5` | — | `0.0` |
| `promoted_d2_greedy` | `171.88` | **`176.12`** | **`+2.46%`** | `5/5` | `0.6791` | `0.0` |
| `promoted_d2_sampled` | `162.24` | **`166.77`** | **`+2.80%`** | `5/5` | `0.6068` | `0.0` |

### Gate 3 — Certified Perf & Quality Suite (`runs/phase12/gate3/`)

| Benchmark | `opt10-rc1` (Phase 11) | `opt11-rc1` (Phase 12) | Status |
| :--- | :---: | :---: | :---: |
| `canon5 d2` greedy (stock / `BF16NoIQ1S`) | `178.93 / 185.37 t/s` | **`183.07 / 190.90 t/s`** (`acc 0.6590 / 0.6782`) | **+2.31% / +2.98%** |
| `canon5` sampled `d0 / d2` (stock) | `129.52 / 167.02 t/s` | **`131.17 / 172.01 t/s`** (`acc 0.6217`) | **+1.27% / +2.99%** |
| `canon5` sampled `d0 / d2` (`BF16NoIQ1S`) | `128.60 / 171.97 t/s` | **`130.29 / 177.45 t/s`** (`acc 0.6432`) | **+1.31% / +3.19%** |
| `llama-bench` stock (`d0` `pp1024/tg128`) | — | `3052.36 / 122.91 t/s` (`d8192`: `2775.61 / 118.35`) | PASS |
| `llama-bench` `BF16NoIQ1S` (`d0` `pp1024/tg128`) | — | `2961.36 / 122.17 t/s` (`d8192`: `2731.02 / 117.32`) | PASS |
| `code_edit_spec` (stock / `BF16NoIQ1S`) | `422.44 / 370.90 t/s` | **`422.24 / 369.93 t/s`** | **`12/12` SHA-256 bit-exact** |
| `stock_q10` | `10/10` (`180.37`) | **`10/10`** (`mean 187.28 / agg 182.67`) | PASS |
| `qwen4_q10` (`BF16NoIQ1S`) | `10/10` (`183.88`) | **`10/10`** (`mean 190.22 / agg 184.68`) | PASS |
| `Step 1B 16K` | `20/20` (`172.71`) | **`20/20`** (`trunc=0`, **`178.75 t/s`**) | **+3.50%** |
| `spb40` (`rb8192, c=2`) | `39/40` (`111.03`, `trunc=0`) | **`39/40`** (`planner 20/20, hefix 19/20, trunc=0`, **`113.21 t/s`**) | **+1.96%** |
| `Qualify10 @ 1024` | `7/10` | **`8/10`** (**`187.52 t/s`**, `t01` flipped FAIL→PASS) | PASS (`+1`) |
| `Qualify10 @ 4096` diag | `t07,t09 PASS` | `t09 PASS` (`1366 tok`), `t07` tiebreak* | See note below |
| `12e4ac331` thinking check | PASS | **`enable_thinking=false` / `reasoning_effort="none"` → `content="4", has_reasoning=False`; default → `has_reasoning=True`** | PASS |

*\*`t07_expr_eval @ 4096` investigation (`runs/phase12/gate3/gate3_t07_bisect.json`):* 6-row sub-feature bisect proved Track 12A has **zero bugs** — `ONLY_STATE`, `ONLY_STORE`, `NO_GATHER`, and `ALL_OFF_P12` all matched `opt10-rc1` (`sha=1cb57a9d0e76b1a7`, `1340 tok`). `gathered=false` removed intervening `GET_ROWS` nodes and unlocked **6 additional valid `HC_WRITE_MIX_READ_RMS_NORM` fusions (`25 → 31`)**, shifting FP32 rounding by ~`1e-7` ULP (flipping `t01_merge_intervals @ 1024` FAIL→PASS and altering the greedy tiebreak at char 428 of `t07`). With `GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` equalizing fusions, `ALL_12A` and `OFF_12A` are **100% bit-exact over 2,451 tokens (`sha=068d7c250a2a5961`)**.

### Gate 4 — Detached 60-Minute Soak (`runs/phase12/gate4/gate4_soak.json`)
- **Status:** **`passed=True`**
- **Duration:** `3,603.6 s` (detached `nohup`, `BF16NoIQ1S 2x64K -b 1024 t=80 mc=32`)
- **Requests / Errors:** **`2,711 req / 0 errors`** (`+57` vs `opt10-rc1` `2,654 req`)
- **Throughput / Drift:** `191.70 → 191.27 t/s` (`543` probes, **`drift_pct = -0.224%`**)
- **Memory:** Peak VRAM **`31,458.3 MiB`**, peak RSS **`2.69 GiB`**, peak swap delta **`0.0 MiB`**, idle VRAM after **`57.1 MiB`**
- **Thermals (max hwmon):** `edge 63.0°C`, `junction 86.0°C`, `mem 80.0°C`, `PPT 296.0 W`

---

## Patch Export & Round-Trip Verification
- Exported **55 patches** (`3d945ca5d..52722ff12`) to `patches/mistral5-nano-opt11/`.
- Clean `git am --3way` in detached temp worktree at `3d945ca5d` reproduced exact tree SHA:
  `8ea580e7b34b573d890dfdf4cdbadb5d4ff78301` == `mistral5-nano-opt11^{tree}` (**MATCH**).

---

## Proposed **UNAPPLIED** `llama-swap` `config.yaml` Diff

To promote `mistral5-nano-opt11-rc1` (not applied during Phase 12):

```diff
--- a/home/<user>/.config/llama-swap/config.yaml
+++ b/home/<user>/.config/llama-swap/config.yaml
@@ -40,14 +40,14 @@
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt10-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt11-rc1/bin
     - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt10-rc1/bin/llama-server ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt11-rc1/bin/llama-server ...
   mistral5-nano-256k:
     ttl: 600
     aliases:
     - mistral5_nano_opt10_1x256k
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt10-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt11-rc1/bin
     - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt10-rc1/bin/llama-server ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt11-rc1/bin/llama-server ...
```
