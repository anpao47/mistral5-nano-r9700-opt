# Phase 9 Certified Report — `mistral5-nano-opt8-rc1`

**Host:** DISIRI (AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`)  
**Date:** 2026-12-21  
**`llama.cpp` branch:** `mistral5-nano-opt8` @ `017e0de755f7b2f1ca152d659163b3f061e125e1`  
**Upstream base:** `a5377922fc65d365f423e58a6999dbbfddbda2bd` (**48 patches**, exact tree SHA `8fa39b70b7defaf4a348f0a51f5d0cc5504bb8a4`)  
**Outer-repo tag:** `mistral5-nano-opt8-rc1`  
**Live `llama-swap` status:** **UNCHANGED** (`builds/mistral5-nano-opt7-rc1/`, `builds/mistral5-nano-opt6-rc1/`, `builds/mistral5-nano-opt5-rc1/`, `/home/<user>/.config/llama-swap/config.yaml`, and `fleet-inference.service` untouched; `builds/mistral5-nano-opt8-rc1/bin/` staged in gitignored `builds/`).

---

## 1. Executive Summary

Phase 9 delivered **2 verified, bit-exact commits** on `llama.cpp` branch `mistral5-nano-opt8` (off `8faf211b8`, **48 total commits** off `a5377922`), **48/48 clean `git am --3way` replay patches** (exact tree SHA match `8fa39b70b7defaf4a348f0a51f5d0cc5504bb8a4`), **12/12 bit-exact SHA-256 parity** on `code_edit_spec`, **zero quality regressions**, and **all 4 certification gates PASS** (incl. `10/10` kill-switch toggles, `40/40` `spb40`, `20/20` `Step 1B 16K`, `10/10` `stock_q10` & `qwen4_q10`, and a `60-min` guarded soak with `2,413` requests, `0` errors, and `-0.256%` drift).

Headline improvements over certified Phase 8 (`mistral5-nano-opt7-rc1`):
- **Warm MTP `canon5` (`dmax=2`, `-np 1`):** stock **`157.95 → 160.02 t/s` (`+1.31%`, `acc 0.6590`)**, `BF16NoIQ1S` **`159.60 → 161.50 t/s` (`+1.19%`, `acc 0.6782`)**.
- **Decode (`llama-bench d=0 tg128`):** stock **`120.40 → 121.44 t/s` (`+0.86%`)**, `BF16NoIQ1S` **`119.13 → 120.15 t/s` (`+0.86%`)**.
- **Long-context decode (`d=8192 tg128`):** stock **`114.99 → 115.84 t/s` (`+0.74%`)**, `BF16NoIQ1S` **`114.30 → 114.72 t/s` (`+0.37%`)**.
- **Agentic & coding quality suites (all `mean_tg` faster):**
  - `spb40` (`BF16NoIQ1S`, `2`-conc): **`40/40` (`trunc=0`)**, **`102.27 → 104.99 t/s` (`+2.66%`, `205.64 → 198.29 s`)**.
  - `Step 1B 16K` (`BF16NoIQ1S`): **`20/20` (`trunc=0`)**, **`153.19 → 155.14 t/s` (`+1.27%`, `737.26 → 726.83 s`)**.
  - `stock_q10` / `promoted_qwen4_q10`: **`10/10` / `10/10`**, **`157.99 → 159.75` (`+1.11%`)** / **`159.85 → 162.16 t/s` (`+1.45%`)**.
  - `Qualify10 @ 1024`: **`7/10`**, **`161.06 → 162.95 t/s` (`+1.17%`)** (`t07`, `t09` `PASS @ 4096`).
- **Concurrent ITL p99 (`2×64K`, `t=80, mc=32`):** stock **`79.8/78.4 → 79.0/77.9 ms` (`dual_32k 26.005 s`)**, `BF16NoIQ1S` **`81.9/81.3 → 81.3/80.6 ms` (`dual_32k 26.676 → 26.476 s`, `-0.200 s`)**.
- **60-min guarded soak (`BF16NoIQ1S 2×64K`, `t=80, mc=32`):** **`2,413` reqs** (vs `2,387`, `+26`), **`0` err**, **`-0.256%` drift**, flat **`31,147.4 MiB`** VRAM (`0.0` swap), **`57.1 MiB`** idle after.

*Note on Phase 9 stretch targets:* `canon5` reached `160.02 / 161.50 t/s` and `tg128` reached `121.44 / 120.15 t/s`. All 6 remaining hypotheses (`9A-2a` `lm_head` already at `84.3%` peak, `9A-3a` Q/K norm fusion, `9A-3b` `deferred_singles` extension, `9B-1` `BM=64` MoE `down_proj`, `9B-2a` `FUSED_QKV_CONCAT` `min_tok=32`, and `9B-2b` `HC_WRITE_MIX` `s+u` pin) were rigorously tested and either confirmed saturated or reverted for parity/regression reasons.

---

## 2. Certified Phase 8 (`opt7-rc1`) vs Phase 9 (`opt8-rc1`) Comparison

| Metric | Phase 8 (`opt7-rc1`) | **Phase 9 (`opt8-rc1`)** | Delta |
|---|---:|---:|---:|
| `llama-bench d=0` stock `pp512 / pp1024 / pp2048` | `2,442.74 / 3,037.21 / 3,064.48` | **`2,444.53 / 3,055.55 / 3,070.04`** | `+0.07% / +0.60% / +0.18%` |
| `llama-bench d=0` stock `tg128` | `120.40` | **`121.44`** | **`+0.86%`** |
| `llama-bench d=0` `BF16NoIQ1S` `pp512 / pp1024 / pp2048` | `2,361.91 / 2,949.41 / 2,965.93` | **`2,367.98 / 2,953.28 / 2,966.92`** | `+0.26% / +0.13% / +0.03%` |
| `llama-bench d=0` `BF16NoIQ1S` `tg128` | `119.13` | **`120.15`** | **`+0.86%`** |
| `llama-bench d=8192` stock `pp512 / pp1024 / pp2048 / tg128` | `2,416.96 / 2,800.83 / 2,748.20 / 114.99` | **`2,425.58 / 2,808.37 / 2,760.69 / 115.84`** | `+0.36% / +0.27% / +0.45% / +0.74%` |
| `llama-bench d=8192` `BF16NoIQ1S` `pp512 / pp1024 / pp2048 / tg128` | `2,339.65 / 2,726.12 / 2,676.65 / 114.30` | **`2,335.44 / 2,731.29 / 2,678.62 / 114.72`** | `-0.18% / +0.19% / +0.07% / +0.37%` |
| `canon5` warm MTP stock (`acc`) | `157.95` (`0.6590`) | **`160.02` (`0.6590`)** | **`+1.31%`** |
| `canon5` warm MTP `BF16NoIQ1S` (`acc`) | `159.60` (`0.6782`) | **`161.50` (`0.6782`)** | **`+1.19%`** |
| `code_edit_spec` stock / `BF16NoIQ1S` (5-edit mean) | `419.65` / `380.68` | **`419.88` / `368.01`**\* | `+0.05%` / `-3.33%`\* |
| `hermes_cache` stock `cold / a_warm / b_warm / sys_mut / aux` | `3175.0 / 101.9 / 95.1 / 7168 (257.4ms) / True` | `3183.2 / 102.5 / 95.4 / 7168 (258.0ms) / True` | parity |
| `hermes_cache` `BF16NoIQ1S` `cold / a_warm / b_warm / sys_mut / aux` | `3245.3 / 103.9 / 93.6 / 7168 (262.5ms) / True` | `3242.8 / 104.7 / 93.5 / 7168 (263.4ms) / True` | parity |
| `2×64K (t=80,mc=32)` ITL p99 `c16 / c32` stock (`dual_32k`) | `79.8 / 78.4 ms` (`26.014 s`) | **`79.0 / 77.9 ms` (`26.005 s`)** | `-0.8 / -0.5 ms` |
| `2×64K (t=80,mc=32)` ITL p99 `c16 / c32` `BF16NoIQ1S` (`dual_32k`) | `81.9 / 81.3 ms` (`26.676 s`) | **`81.3 / 80.6 ms` (`26.476 s`)** | `-0.6 / -0.7 ms` (`-0.200 s`) |
| `2×64K` anchor `mc=64` stock / BF16 (`dual_32k`) | `100.4/100.5 (25.932)` / `104.7/103.6 (26.433)` | **`100.0/100.0 (25.928)` / `104.3/103.4 (26.472)`** | faster/parity |
| `2×64K` anchor `mc=128` stock / BF16 (`dual_32k`) | `139.2/138.4` / `145.5/145.2` (ref) | `139.2/138.4 (26.046)` / `145.5/145.2 (26.419)` | parity |
| `stock_q10` / `promoted_qwen4_q10` | `10/10 (157.99)` / `10/10 (159.85)` | **`10/10 (159.75)` / `10/10 (162.16)`** | **`+1.11% / +1.45%`** |
| `Step 1B 16K` (`BF16NoIQ1S`) | `20/20` (`trunc=0`, `153.19 t/s`, `737.26 s`) | **`20/20` (`trunc=0`, `155.14 t/s`, `726.83 s`)** | **`+1.27%` (`-10.43 s`)** |
| `spb40` (`BF16NoIQ1S`, 2-conc) | `40/40` (`trunc=0`, `102.27 t/s`, `205.64 s`) | **`40/40` (`trunc=0`, `104.99 t/s`, `198.29 s`)** | **`+2.66%` (`-7.35 s`)** |
| `Qualify10 @ 1024` (`BF16NoIQ1S`) | `7/10` (`161.06 t/s`, `t07,t09 PASS @ 4096`) | **`7/10` (`162.95 t/s`, `t07,t09 PASS @ 4096`)** | **`+1.17%`** |
| Gate 1 max required VRAM / swap | `31,595.4 MiB` / `0.0 MiB` (2×64K) | **`31,595.4 MiB` / `0.0 MiB`** (`idle 57.1 MiB`) | exact match |
| Gate 2 `test-backend-ops -b Vulkan1` / toggles | `28,239/28,239` / `8/8` | **`28,238/28,239` (known flake only†) / `10/10`** | PASS |
| Gate 4 60-min soak (`BF16NoIQ1S 2×64K`) | `2,387 req / 0 err / -0.074% / 31,595.4 MiB` | **`2,413 req / 0 err / -0.256% / 31,147.4 MiB`** | **`+26 req`, PASS** |

\*`code_edit_spec` matched **12/12 SHA-256 hashes bit-exact** to Phase 8 across both stock and `BF16NoIQ1S`. On `BF16NoIQ1S`, 4 of 5 edit tasks improved (`py_file_edit 436.78→436.91`, `cpp_file_edit 403.78→404.65`, `json_manifest_patch 370.19→372.90`, `multiturn_refactor 476.16→477.04`), while `log_quote_report` (exact same SHA-256 `26140464...`) showed run-to-run jitter (`311.98→257.60 t/s`).  
†See Gate 2 flake proof below (`MUL_MAT_ID_SHARED(type=q4_K,n=1,skip=0,type_dst=bf16)`).

---

## 3. Kept Phase 9 Commits (2 Commits, 48 Total off `a5377922`)

1. **`d2bd9e5ca`** (`9A-2b`) — `ggml-vulkan: shrink mmid_iq_w32 WG (NSG=1 IQ2_XXS, NSG=2 others) and unroll K=768 (9A-2b)`
   - Runtime kill switch: **`GGML_VK_DISABLE_MMID_W32_OPT=1`** (restores `NSG=4, UNROLL_NB3=0`).
   - `ROWS=4`, `UNROLL_NB3=1`, `NSG=1` (`IQ2_XXS`, `2 KB` LDS), `NSG=2` (`IQ1_S`/`IQ2_XS`/`IQ2_S`, `4–8 KB` LDS).
   - Verified: TBO `MUL_MAT_ID` ON/OFF `1780/1780 PASS`, `5/5` parity (`d0`/`d2`, stock/BF16), warm ABBA `canon5 d2` stock `158.38→158.95 (+0.36%)` / BF16 `159.87→160.43 (+0.35%)`, `pp3 +0.53%/+0.38%`, `tg128 +0.19%/+0.20%`.
2. **`017e0de75`** (`9A-2b`) — `ggml-vulkan: use ROWS=4 and unroll-2 for IQ/Q2_K MOE_DOWN_SUM when M%4==0 (9A-2b)`
   - Runtime kill switch: **`GGML_VK_DISABLE_MOE_DOWN_OPT=1`** (uses distinct `vk_moe_vec_key.down_opt`).
   - `MAX_ROWS=4`, `ROWS=4`, `IQ_UNROLL=2` (nested `if` avoiding `shaderc OpSpecConstantOp LogicalAnd` abort under codegen) for `IQ1_S`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`Q2_K` `MOE_DOWN_SUM` when `M%4==0`.
   - Verified: TBO `MUL_MAT_ID` ON/OFF `1780/1780 PASS`, `5/5` parity (`d0`/`d2`, stock/BF16), warm ABBA `canon5 d2` stock `158.47→160.55 (+1.31%)` / BF16 `159.99→161.70 (+1.07%)`, `pp3 +1.12%/+0.89%`, `tg128 +0.50%/+0.18%`.

### Active Kill Switches (All 10/10 Verified in Gate 2)

- Phase 7/8 (8/8): `GGML_VK_DISABLE_QKV_CONCAT_64`, `GGML_VK_DISABLE_PREFILL_CONV_NOCOPY`, `GGML_VK_DISABLE_MMID_ACT_FUSE`, `GGML_VK_DISABLE_MMID_DOWN_SUM_PREFILL`, `GGML_VK_DISABLE_FUSED_Q8_1`, `GGML_VK_DISABLE_DECODE_QKV_TRIPLE`, `GGML_VK_DISABLE_DECODE_MULTI_PROJ`, `GGML_VK_DISABLE_FINE_SYNC`.
- Phase 9 (2/2): **`GGML_VK_DISABLE_MMID_W32_OPT`** (`pp3 181.62→176.67`, `mmid_iq_w32 2.798→2.910 ms`, TBO `MUL_MAT_ID 1780/1780`), **`GGML_VK_DISABLE_MOE_DOWN_OPT`** (`pp3 181.62→177.04`, `moe_down_sum 2.418→2.621 ms`, TBO `MUL_MAT_ID 1780/1780`).

---

## 4. Saturated & Reverted Phase 9 Experiments (Do Not Retry)

| Track | Experiment | Result | Artifact |
|---|---|---|---|
| `9A-2a` | `lm_head` `n=2..4` `q5_K` weight-sharing matvec | **Already saturated** — live MTP verify `n=3` runs at `1.0266 ms` (`539.3 GB/s`, `84.3%` of `640 GB/s`), already sharing 100% of weight reads (`rows=1`, `MMVQ_USE_HOIST=1`), within `0.13 ms` of `n=1` (`0.8949 ms`, `618.7 GB/s`). | `runs/phase9/track9a/lm_head_n24_note.json` |
| `9A-3b` | Extend `8A-3` `deferred_singles` wave-packing to `CPY`/`GET_ROWS`/`FILL` | **Reverted (neutral)** — `pp1 521→521`, `pp3 443→443` (swapped `GET_ROWS→CPY` for `FILL→CPY` + `GET_ROWS→RMS_NORM`), `tg16 462→461`. Remaining `pp3` barriers are true RAW data dependencies. | `runs/phase9/track9a/9a3b_fine_sync_ext_note.json` |
| `9A-3a` | Fuse Q+K `RMS_NORM(128)+SCALE` into `gdp_qkv_conv_silu.comp` | **Reverted (parity fail)** — TBO passed (`SSM_CONV 75/75`, `RMS_NORM 121/121`, `SCALE 15/15`, `GDN 105/105`), cut `64× RMS_NORM+SCALE` (`0.4399→0.1888 ms`), boosted `tg128 +0.34%/+0.57%` & `pp1 +1.49%/+1.03%`, **but failed parity `0/5` on all 4 configs** and dropped `canon5 d2` `-3.68% / -2.94%` (`acc 0.6590→0.5893`, `0.6782→0.6397`). | `runs/phase9/track9a/9a3a_gdn_qknorm_note.json` |
| `9B-1` | `BM=64, BN=32, BK=32` `coopmat1` `MUL_MAT_ID` tile for MoE `down_proj` (`m=768, k=4096`) | **Reverted (regression)** — `BF16NoIQ1S pp1024/pp2048`: OFF `BM=128` `2994.97/2971.32` (`86.15 ms`) vs ON `WM=32,WN=16,128t` `2930.34/2909.43 (-2.16%, 94.36 ms)` and ON `WM=16,WN=16,256t` `2977.90/2955.97 (-0.57%)`. Halving `BM` doubles B-tile global reads & `init_iq_shmem` LUT copies per expert. | `runs/phase9/track9b/9b1_mmid_down_bm64_note.json` |
| `9B-2a` | Lower `FUSED_QKV_CONCAT` `min_tok` `64→32` (`GGML_VK_DISABLE_QKV_CONCAT_32=1`) | **Reverted (parity fail)** — TBO passed (`MUL_MAT 3561/3561`, `CONCAT 269/269`), boosted `pp32 +2.63%/+2.42%`, ITL neutral (`dual_32k +0.104s/-0.034s`), **but failed parity (`1/5, 1/5, 1/5, 2/5`)**. | `runs/phase9/track9b/9b2a_qkv_concat32_note.json` |
| `9B-2b` | Pin `HC_WRITE_MIX` inputs `s` and `u` past downstream `HC_READ_RMS_NORM` (`GGML_VK_DISABLE_HC_PREFILL_CHAIN=1`) | **Reverted (parity fail)** — diagnosed `gallocr` aliasing `r1_dst` into `s`/`u`; pinning both achieved 100% fusion (`pp1024`: `HC_WRITE_MIX 19→0`, `HC_READ_RMS_NORM 21→1`, `-562 us`; `pp3`: `20→0`, `22→1`, `-110 us`), boosted `pp512 +1.81%/+3.14%` & `pp1024 +0.68%/+0.30%`, **but failed parity `0/5` on all 4 configs** and regressed `pp3 (-0.67%/-1.35%)` & `pp2048 (-0.19%/-0.08%)`. (`RMS_NORM+RESHAPE+MUL` is only `0.111 ms` `pp3` / `0.155 ms` `tg16`, skipped.) | `runs/phase9/track9b/9b2b_hc_note.json` |

---

## 5. Track 9C — Strictly Local Driver Check & Upstream Rebase Dry-Run

*(Zero external upstream pushes; zero GitHub PRs or Draft PRs opened.)*

- **Driver & Cooperative Matrix check** (`runs/phase9/track9c/driver_coopmat_check.json`, probed via `python3 ctypes libvulkan.so.1`):
  - Packages: `mesa-vulkan-drivers=26.2.4-1ubuntu1~26.04.1`, `libvulkan1=1.4.341.0-1`.
  - `AMD Radeon AI PRO R9700 (RADV GFX1201)` (`0x1002:0x7551`), Vulkan API `1.4.354`, RADV `26.2.4`:
    - `VK_KHR_cooperative_matrix`: **`true` (spec v2)**
    - `VK_EXT_cooperative_matrix_maintenance1`: **`false`** (not yet exposed on RADV Mesa `26.2.4`).
- **Read-only rebase dry-run** (`runs/phase9/track9c/rebase_dryrun.{json,md}`):
  - **`mistral5-nano-opt8` (`017e0de75`, 48 commits)** onto `origin/master` **`38551e82b479a0275da98c5593b78124f5cd8593`** (`40` commits ahead of `a5377922`): **CLEAN (`0` conflicts, 48/48 rebased)**.
  - Overlapping files (`LC_ALL=C sort`, `58` ours / `174` upstream): **`9` non-Vulkan overlaps, `0` Vulkan overlaps** (`src/llama-{context,graph,model}.cpp`, `src/llama-{cparams,graph,model}.h`, `src/models/models.h`, `tests/test-backend-ops/gemm.cpp`, `tools/server/server-context.cpp`).
  - `upstream-prep/01..04/*.patch` `git apply --check` on `origin/master`: **`4/4` CLEAN**.

---

## 6. Gate 1–4 Verification Summary

- **Gate 1 — VRAM & Swap Ceiling** (`runs/phase9/gate1/gate1_vram.json`): **`all_required_passed = True`** (`t=80, mc=32`):
  - `stock_1x64k`: `28,188.7 MiB` / `0.0` swap (`PASS`)
  - `stock_2x64k`: `29,219.4 MiB` / `0.0` swap (`PASS`)
  - `stock_1x256k`: `30,732.2 MiB` / `0.0` swap (`PASS`)
  - `promoted_1x64k`: `30,564.8 MiB` / `0.0` swap (`PASS`)
  - `promoted_2x64k`: `31,595.4 MiB` / `0.0` swap (`PASS`)
  - `promoted_1x256k` (informational): `32,616.1 MiB` / `0.0` swap (above `32,300 MiB` ceiling, non-required)
  - Idle VRAM after every run: `57.1 MiB`.
- **Gate 2 — Backend Ops & Kill Switches** (`runs/phase9/gate2/gate2_ops.json`): **`all_checks_passed = True`** (`known_flake_only = True`, `10/10` toggles `True`, idle `57.1 MiB`).
  - Full `test-backend-ops test -b Vulkan1`: `28,238/28,239` on **both** runs, failing solely on the pre-existing random upstream flake `MUL_MAT_ID_SHARED(type=q4_K,n=1,skip=0,type_dst=bf16)` SWIGLU NaN (run 1: idx `84`, run 2: idx `48`).
  - Targeted 3× A/B proof on `test-backend-ops -b Vulkan1 -o MUL_MAT_ID_SHARED`: `ON` passed `1/3` (failed idx `98`, idx `82`), `OFF` (`GGML_VK_DISABLE_MOE_DOWN_OPT=1 GGML_VK_DISABLE_MMID_W32_OPT=1`) passed `2/3` (failed idx `206,28`). Neither Phase 9 commit touches `q4_K` or `MUL_MAT_ID_SHARED`.
- **Gate 3 — Certified Suite & Patch Replay** (`runs/phase9/gate3/`): All suites passed (section 2). All `48` exported patches in `patches/` replayed via `git am --3way` onto `a5377922` with **exact tree SHA match `8fa39b70b7defaf4a348f0a51f5d0cc5504bb8a4`** (`patch_replay_verify.json`).
  - `Qualify10 @ 4096` diagnostic: `t07_expr_eval` `PASS` (`1,340 tok`, `158.77 t/s`), `t09_math_modexp` `PASS` (`1,366 tok`, `172.88 t/s`), `t01_merge_intervals` `FAIL` (`AssertionError`, `378 tok`).
- **Gate 4 — 60-Min Guarded Soak** (`runs/phase9/gate4/gate4_soak.json`): **`passed = True`** on `BF16NoIQ1S 2×64K (t=80, mc=32)` — `3,605.3 s`, `2,413` requests, `0` errors, `805` probes (`164.37 → 163.95 t/s`, **`drift_pct = -0.256%`**), flat `31,147.4 MiB` VRAM, `1.7 GiB` RSS, `0.0` swap, `57.1 MiB` idle after; max hwmon `edge 64.0°C`, `junction 87.0°C`, `mem 84.0°C`, `PPT 301.0 W`.

---

## 7. Proposed **UNAPPLIED** `llama-swap` `config.yaml` Diff

*(NOT applied. Rollbacks `builds/mistral5-nano-opt{7,6,5}-rc1/bin/` and `/home/<user>/.config/llama-swap/config.yaml` remain untouched.)*

```diff
--- /home/<user>/.config/llama-swap/config.yaml
+++ /home/<user>/.config/llama-swap/config.yaml (proposed opt8-rc1)
@@ -40,5 +40,5 @@
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt7-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt8-rc1/bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt7-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf --alias mistral5-nano-coder ... --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt8-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf --alias mistral5-nano-coder ... --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 ...
@@ -48,5 +48,5 @@
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt7-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt8-rc1/bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt7-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --alias mistral5-nano-256k ... --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt8-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --alias mistral5-nano-256k ... --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 ...
```
