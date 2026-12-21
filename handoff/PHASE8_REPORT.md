# Phase 8 Certified Report — `mistral5-nano-opt7-rc1`

**Host:** DISIRI (AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`)  
**Date:** 2026-12-21  
**`llama.cpp` branch:** `mistral5-nano-opt7` @ `8faf211b8a0f4f4b5bc490403871c6bd3dbdd941`  
**Upstream base:** `a5377922fc65d365f423e58a6999dbbfddbda2bd` (**46 patches**, exact tree SHA `feddf55530ded69ac43d3af4703467003dd96c73`)  
**Outer-repo tag:** `mistral5-nano-opt7-rc1`  
**Live `llama-swap` status:** **UNCHANGED** (`builds/mistral5-nano-opt6-rc1/`, `builds/mistral5-nano-opt5-rc1/`, `/home/<user>/.config/llama-swap/config.yaml`, and `fleet-inference.service` untouched).

---

## 1. Executive Summary

Phase 8 delivered **6 certified commits** across Tracks `8A`, `8B`, and `8C`, **46/46 clean `git am --3way` replay patches** (exact tree SHA match), **zero regressions**, and **all 4 certification gates PASS** (including `28,239/28,239` `test-backend-ops` with zero failures, `8/8` kill-switch toggles, `40/40` `spb40`, and a `60-min` guarded soak with `-0.074%` drift and `0` errors).

Headline improvements over certified Phase 7 (`mistral5-nano-opt6-rc1`):
- **Decode (`llama-bench d=0 tg128`):** stock **`118.48 → 120.40 t/s` (`+1.62%`)**, `BF16NoIQ1S` **`117.36 → 119.13 t/s` (`+1.51%`)**.
- **Long-context decode (`d=8192 tg128`):** stock **`113.33 → 114.99 t/s` (`+1.47%`)**, `BF16NoIQ1S` **`112.46 → 114.30 t/s` (`+1.64%`)**.
- **Prefill (`llama-bench d=0 pp1024/pp2048`):** stock **`2,984.2 → 3,037.2` / `3,042.9 → 3,064.5` t/s**, `BF16NoIQ1S` **`2,930.8 → 2,949.4` / `2,944.5 → 2,965.9` t/s**.
- **Concurrent ITL p99 (`2×64K`, winning `t=80, mc=32`):** stock **`101.2 / 100.9 ms → 79.8 / 78.4 ms` (`-21.1% / -22.3%`)** with `dual_32k` **`26.014 s` (`-0.31%`)**; `BF16NoIQ1S` **`104.8 / 103.9 ms → 81.9 / 81.3 ms` (`-21.9% / -21.8%`)** with `dual_32k` **`26.676 s` (`+0.38%`)**.
- **Code-edit speculative decode (`code_edit_spec`):** stock **`415.57 → 419.65 t/s`**, `BF16NoIQ1S` **`367.48 → 380.68 t/s` (`+3.59%`)**.
- **Agentic planner/bugfix (`spb40`):** `BF16NoIQ1S` **`39/40 → 40/40`** (`trunc=0`, `mean_tg=102.27 t/s`).

*Note on Phase 8 stretch targets:* `canon5` reached `157.95` (stock) / `159.60` (`BF16NoIQ1S`), and `llama-bench` prefill reached `3,064.5` (stock) / `2,965.9` (`BF16NoIQ1S`) `pp2048`. Sub-95 ms ITL (`78.4–81.9 ms`) and `tg128` (`120.40 t/s` stock / `119.13` BF16) achieved major gains; further decode/prefill headroom on RDNA4 is bounded by GDDR6 memory bandwidth after exhausting the reverted `8A-2a`/`8B-1`/`8B-1b` hypotheses.

---

## 2. Certified Phase 7 (`opt6-rc1`) vs Phase 8 (`opt7-rc1`) Comparison

| Metric | Phase 7 (`opt6-rc1`) | **Phase 8 (`opt7-rc1`)** | Delta |
|---|---:|---:|---:|
| `llama-bench d=0` stock `pp512 / pp1024 / pp2048` | `2,418.0 / 2,984.2 / 3,042.9` | **`2,442.7 / 3,037.2 / 3,064.5`** | **`+1.0% / +1.8% / +0.7%`** |
| `llama-bench d=0` stock `tg128` | `118.48` | **`120.40`** | **`+1.62%`** |
| `llama-bench d=0` `BF16NoIQ1S` `pp512 / pp1024 / pp2048` | `2,347.2 / 2,930.8 / 2,944.5` | **`2,361.9 / 2,949.4 / 2,965.9`** | **`+0.6% / +0.6% / +0.7%`** |
| `llama-bench d=0` `BF16NoIQ1S` `tg128` | `117.36` | **`119.13`** | **`+1.51%`** |
| `llama-bench d=8192` stock `pp512 / pp1024 / pp2048 / tg128` | `2,393.2 / 2,788.7 / 2,740.4 / 113.33` | **`2,417.0 / 2,800.8 / 2,748.2 / 114.99`** | **`+1.0% / +0.4% / +0.3% / +1.47%`** |
| `llama-bench d=8192` `BF16NoIQ1S` `pp512 / pp1024 / pp2048 / tg128` | `2,309.9 / 2,712.1 / 2,667.9 / 112.46` | **`2,339.7 / 2,726.1 / 2,676.7 / 114.30`** | **`+1.3% / +0.5% / +0.3% / +1.64%`** |
| `canon5` warm MTP stock (`acc`) | `157.24` (`0.6590`) | **`157.95` (`0.6590`)** | `+0.45%` |
| `canon5` warm MTP `BF16NoIQ1S` (`acc`) | `159.46` (`0.6782`) | **`159.60` (`0.6782`)** | `+0.09%` |
| `code_edit_spec` stock / `BF16NoIQ1S` | `415.57` / `367.48` | **`419.65` / `380.68`** | `+0.98%` / **`+3.59%`** |
| `hermes_cache` stock `cold / a_warm / b_warm / sys_mut / aux` | `3213.6 / 103.0 / 94.9 / 7168 (255.7ms) / True` | `3175.0 / 101.9 / 95.1 / 7168 (257.4ms) / True` | parity/faster |
| `hermes_cache` `BF16NoIQ1S` `cold / a_warm / b_warm / sys_mut / aux` | `3261.5 / 103.3 / 92.9 / 7168 (263.5ms) / True` | `3245.3 / 103.9 / 93.6 / 7168 (262.5ms) / True` | parity |
| `2×64K` ITL p99 `c16 / c32` stock (`t=80,mc=32` vs P7 `mc=64`) | `101.2 / 100.9 ms` (`26.094 s`) | **`79.8 / 78.4 ms` (`26.014 s`)** | **`-21.1% / -22.3%` (`-0.31%`)** |
| `2×64K` ITL p99 `c16 / c32` `BF16NoIQ1S` (`t=80,mc=32` vs P7 `mc=64`) | `104.8 / 103.9 ms` (`26.574 s`) | **`81.9 / 81.3 ms` (`26.676 s`)** | **`-21.9% / -21.8%` (`+0.38%`)** |
| `2×64K` anchor `mc=64` stock / BF16 (`dual_32k`) | `101.2/100.9 (26.094)` / `104.8/103.9 (26.574)` | `100.4/100.5 (25.932)` / `104.7/103.6 (26.433)` | faster |
| `2×64K` anchor `mc=128` stock / BF16 (`dual_32k`) | `139.5/139.0 (25.923)` / `146.1/145.0 (26.690)` | `138.7/138.9 (26.035)` / `145.8/145.2 (26.598)` | parity |
| `stock_q10` / `promoted_qwen4_q10` | `10/10` / `10/10` | **`10/10` / `10/10`** | PASS |
| `promoted_step1b_16k` | `153.02 t/s` | **`153.19 t/s`** | PASS |
| `promoted_spb40` | `39/40` | **`40/40`** (`trunc=0`, `mean_tg=102.27`) | **`+1/40`** |
| `Qualify10 @ 1024` / `@ 4096 diag` | `7/10` (`t01 F 378, t07 P 1340, t09 P 1366`) | **`7/10` (`t01 F 378, t07 P 1340, t09 P 1366`)** | exact match |
| **Gate 1** VRAM & swap (`stock_{1x64,2x64,1x256}`, `BF16_{1x64,2x64}`) | all `< 32,300`, `0.0` swap | `28,189 / 28,748 / 30,732 / 30,565 / 31,124 MiB`, **`0.0` swap** | PASS |
| **Gate 2** Full `test-backend-ops -b Vulkan1` | PASS (known flake) | **`28,239/28,239 PASS`, `rc=0`, 0 failures** | PASS |
| **Gate 2** Kill-switch toggles | `5/5 PASS` | **`8/8 PASS`** | PASS |
| **Gate 4** 60-min soak (`BF16NoIQ1S 2×64K`, `t=80,mc=32`) | PASS | **`3,605 s`, `2,387` req, `0` err, `-0.074%` drift (`162.01→161.89`), `31,595.4 MiB`, `0.0` swap** | PASS |
| Patch replay (`git am --3way` on `a5377922`) | 40/40 exact match | **`46/46 exact match`** (`feddf55530ded69ac43d3af4703467003dd96c73`) | PASS |

*Informational:* `promoted_1x256k` peak VRAM is `32,616.1 MiB` (matching Phase 7), so `mistral5-nano-256k` remains on stock `UD-IQ2_XXS` (`30,732.2 MiB`). `max_hwmon` during Gate 4 soak: `edge 64.0°C / junction 87.0°C / mem 82.0°C / PPT 301.0 W`, idle after `57.1 MiB`.

---

## 3. Kept Phase 8 Commits (6 Commits, 46 Total off `a5377922`)

1. `a662cfccd` (**8A-2b**) — `ggml-vulkan: fuse GDN Q+K+V (q5_K+q4_K+q5_K) decode matvecs into Wave64 triple-projection kernel`
2. `499fb1172` (**8A-3**) — `ggml-vulkan: skip read-only weights in hazard tracking and defer single compute ops across barriers` (`pp1` syncs `553→521`, `tg16` syncs `493→462`; warm ABBA `tg128 +1.31%` stock / `+1.16%` BF16)
3. `b22d29aa3` (**8B-2**) — `ggml-vulkan: fuse MoE down-proj router-weight MUL into mul_mm.comp MUL_MAT_ID epilogue` (`MUL:` `60x 4.98 ms → 32x 0.81 ms`, `-83.6%`; warm ABBA `pp1024 +1.10%` stock / `+0.84%` BF16)
4. `bcdb52e46` (**8A-3 fix**) — `ggml-vulkan: flush deferred_singles before flops_per_submit and guard submit_node_idx` (eliminates `ctx->tensor_ctxs[submit_node_idx]` null deref in `idle_32k` MTP draft)
5. `8cd4c22e2` (**8C-1**) — `server: allow --prefill-itl-min-chunk >= 32 and scale ITL alignment to min_chunk` (unlocks `t=80, mc=32` for `-22%` concurrent ITL p99; `7A-1` `FUSED_QKV_CONCAT` remains gated at `64`, `CONCAT: 64x 927.72 us` at `n_tok=32`)
6. `8faf211b8` (**8A-3 fix 2**) — `ggml-vulkan: skip deferring ops while add_rms_partials is active or pending` (fixes `ADD_RMS_NORM` / `RMS_NORM_MUL_ADD` epilogue `anchor_pipeline` assert; `28,239/28,239` full TBO PASS)

### Active Kill Switches (All 8/8 Verified in Gate 2)
- `GGML_VK_DISABLE_QKV_CONCAT_64=1` (`7A-1`)
- `GGML_VK_DISABLE_PREFILL_CONV_NOCOPY=1` (`7C-1`)
- `GGML_VK_DISABLE_FUSED_Q8_1=1` (`7B-1`/`7B-1b`)
- `GGML_VK_DISABLE_MMID_ACT_FUSE=1` (`7C-2b`)
- `GGML_VK_DISABLE_DECODE_MULTI_PROJ=1` (`7B-2` / gates `8A-2b` too)
- `GGML_VK_DISABLE_DECODE_QKV_TRIPLE=1` (`8A-2b`)
- `GGML_VK_DISABLE_FINE_SYNC=1` (`8A-3`)
- `GGML_VK_DISABLE_MMID_DOWN_SUM_PREFILL=1` (`8B-2`)

---

## 4. Reverted / Negative Phase 8 Experiments (Do Not Retry)

| Track | Hypothesis | Result | Lesson (RDNA4 `gfx1201`) |
|---|---|---|---|
| `8A-2a` | Batch-shared `mmid_iq_w32` for `n=2..4` | `pp2 -3.86%/-4.00%`, `pp3 -7.85%/-7.65%`, `canon5 d2 -3.08%/-3.03%` | VGPR bloat (`acc_b[4][ROWS]` + `b0_k/b1_k[4]`) hurts occupancy across 512 mostly-unique experts. |
| `8B-1` | `BK=32` quad-shared `subgroupShuffle` + `f16vec4` `IQ*` unpack | `pp1024 -18.31%` stock / `-16.62%` BF16 | `ds_bpermute` + `f16vec4(unpack8)` destroys memory pipelining vs independent scalar L1/K-cache loads + `vec4(unpack8)`. |
| `8B-1b` | Subgroup `controlBarrier` in `mul_mm.comp` store epilogue | `pp1024 -10.74%/-9.43%`, `pp2048 -11.32%/-9.78%` | Diverging warps across `coopmat_stage` vs next-K-tile LDS writes stall wave-level latency hiding. |

---

## 5. Track 8D — Strictly Local Upstream PR Bundles & Rebase Feasibility

**Zero upstream pushes, zero GitHub PRs or Draft PRs.** Verified in `upstream-prep/apply_check_verify.json` and `runs/phase8/track8d/rebase_feasibility.md`:
- `01_gdn_nom1_coopmat1` (`11,132 B`) — `a5377922`: PASS | `origin/master` (`6a72ead81`): **PASS**
- `02_mmid_small_n_selector` (`6,542 B`) — `a5377922`: PASS | `origin/master`: **PASS**
- `03_mmid_act_epilogue` (`16,733 B`, rebuilt cleanly without `diff --cc`) — `a5377922`: PASS | `01+02`: PASS | `origin/master`: **PASS**
- `04_hc_fused_q8_1` (`56,858 B`) — `a5377922`: PASS | `01+02`: PASS | `origin/master`: **PASS**
- File overlap `a5377922..origin/master` (`27` commits) vs `a5377922..mistral5-nano-opt7`: **ZERO `ggml/src/ggml-vulkan/*` files overlap** (8 core/model/test files only).

---

## 6. Proposed **UNAPPLIED** `llama-swap` `config.yaml` Diff

> **WARNING — UNAPPLIED.** Live `/home/<user>/.config/llama-swap/config.yaml`, `fleet-inference.service`, `builds/mistral5-nano-opt6-rc1/`, and `builds/mistral5-nano-opt5-rc1/` were NOT modified. Stage frozen `builds/mistral5-nano-opt7-rc1/bin/` from `build-vk/bin/` and back up `config.yaml` before applying manually.

```diff
   mistral5-nano-coder:
     ttl: 600
     aliases:
-    - mistral5_nano_opt6_2x64k
+    - mistral5_nano_opt7_2x64k
     - deep-coder
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt6-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt7-rc1/bin
     - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt6-rc1/bin/llama-server ... --prefill-itl-target-ms 100 --prefill-itl-min-chunk 64 ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt7-rc1/bin/llama-server ... --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 ...
   mistral5-nano-256k:
     ttl: 600
     aliases:
-    - mistral5_nano_opt6_1x256k
+    - mistral5_nano_opt7_1x256k
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt6-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt7-rc1/bin
     - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt6-rc1/bin/llama-server ... --prefill-itl-target-ms 100 --prefill-itl-min-chunk 64 ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt7-rc1/bin/llama-server ... --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 ...
```
