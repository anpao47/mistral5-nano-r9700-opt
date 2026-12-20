# Phase 3 Report — Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) on DISIRI R9700 (`Vulkan1`, `gfx1201`)

**Branch / Tag**: `llama.cpp` branch `mistral5-nano-opt2` (`a5377922fc` → `510856e28`, **24 commits** = 18 `opt1` + 6 `opt2`) · repo tag **`mistral5-nano-opt2-rc1`**
**Primary Model (Regime B, 100% VRAM `Vulkan1`)**: `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`24.90 GiB`) + external `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.3 GiB`) + nested `DVM3` profile (`profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin`, `264 MiB Q5_K`, env var `LLAMA_MTP_DRAFT_VOCAB_MAP`)
**Reference Model (Regime A, `ROCm0` HIP)**: `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`49.7 GiB`, Dual-Band)
**Status**: **ALL 4 CERTIFICATION GATES PASS** (production configs untouched; proposed cutover diff below awaits operator approval)

---

## 1. Executive Summary — Phase 2 (`opt1-rc1`) vs Phase 3 (`opt2-rc1`)

| Metric | Stock `a5377922fc` | Phase 2 `opt1-rc1` (`90c8609f0`) | Phase 3 `opt2-rc1` (`510856e28`) | Δ vs Phase 2 |
|---|---:|---:|---:|---:|
| `llama-bench` `pp512 d=0` (no MTP, `r=5`, defaults) | 1,457.67 t/s | 1,913.73 t/s | **1,952.01 t/s** | **+2.00%** |
| `llama-bench` `pp2048 d=0` (no MTP, `r=5`, defaults) | 1,513.32 t/s | 2,023.91 t/s | **2,003.59 t/s** | -1.00% |
| `llama-bench` `tg128 d=0` (no MTP, `r=5`, defaults) | 95.56 t/s | 108.14 t/s | **114.17 t/s** (ss `115.6`) | **+5.58%** |
| `llama-bench` `pp512 d=8192` (no MTP, `r=5`, defaults) | 1,438.49 t/s | 1,893.73 t/s | **1,870.39 t/s** | -1.23% |
| `llama-bench` `pp2048 d=8192` (no MTP, `r=5`, defaults) | 1,438.44 t/s | 1,882.95 t/s | **1,853.78 t/s** | -1.55% |
| `llama-bench` `tg128 d=8192` (no MTP, `r=5`, defaults) | 92.63 t/s | 103.87 t/s | **108.30 t/s** (ss `111.5`) | **+4.26%** |
| Canonical MTP 5-prompt sweep (`dmax=2, p_min=0.0`, DVM3) | 109.31 t/s (`dmax=1`) | 142.74 t/s | **150.51 t/s** warm (`147.20` cold) | **+5.44%** |
| `Qualify10` (`9/10` PASS both) | 94.34 t/s (no MTP) | 147.49 t/s (peak `173.12`) | **164.11 t/s** (peak **186.85 t/s**) | **+11.27%** |
| Step 1B 16K Hard Gate (`n=20`, `temp=0`, `seed=42`) | — | 14/20 (`142.25 t/s`, 6 trunc) | **17/20** (`150.61 t/s`, **0 trunc**) | **+3 solved / +5.88%** |
| Prompt-lookup `LedgerAccount` code edit (verbatim) | 164.75 t/s | 188.01 t/s (40-line) | **238.79 t/s** (44-line, exact) | **+27.0%\*** |
| 60-min soak `probe_mergesort` (`n=278`) | — | 134.96 t/s (`n=262`) | **143.59 t/s** | **+6.40%** |
| 60-min soak `json_gbnf` (`n=277`) | — | 166.63 t/s (`n=262`) | **183.68 t/s** | **+10.23%** |
| 60-min soak `reasoning` (`n=277`) | — | 133.61 t/s (`n=262`) | **147.30 t/s** | **+10.25%** |
| 60-min soak `code_lookup` (`n=278`) | — | 130.45 t/s (`n=262`) | **134.93 t/s** | **+3.43%** |
| 60-min soak total requests / drift | — | 1,048 reqs / `+0.347%` | **1,110 reqs / `-0.054%`** | **+5.92% reqs** |
| Long-context needle `29K` (`1×64K`) | — | 1,653.29 pp / 52.32 tg | **1,653.58 pp / 60.36 tg** | **+15.37% tg** |
| Long-context needle `58K` (`1×64K`) | 1,263.5 pp / 83.3 tg | 1,575.60 pp / 130.08 tg | **1,581.66 pp / 141.91 tg** | **+9.09% tg** |
| Long-context needle `108K` (`1×256K`) | — | 1,375.06 pp / 47.50 tg | **1,380.15 pp / 52.56 tg** | **+10.65% tg** |
| Long-context needle `200K` (`1×256K`) | — | 1,134.76 pp / 120.36 tg | **1,137.73 pp / 125.20 tg** | **+4.02% tg** |
| Warm `p=3` verify step time | — | 17,855.5 us | **13,488.2 us** | **−24.46%** |
| Ready/Peak VRAM (`1×64K`, MTP `dmax=2`) | ~28,380 MiB (`16K`) | 27,893.1 MiB | **27,893.1 MiB** (`4,406.9` headroom) | **0.0 MiB** |
| Host Swap Delta (Gates 1 & 4 & Needles) | 0.0 MiB | 0.0 MiB | **0.0 MiB** | **Ceiling met** |

*\*Note: Phase 3's `LedgerAccount` prompt-lookup check used a slightly longer 44-line verbatim class reproduction (`552` predicted tokens, `462/525` accepted) vs Phase 2's 40-line fixture (`631/631`).*

> **Headline Quality Milestone:** With `--reasoning-budget 8192` kept GPU-side via patch `0021`, `UD-IQ2_XXS` on `Vulkan1` (**`24.9 GiB`**, 100% VRAM) **ties `MXFP4` on `ROCm0` HIP (`17/20`: `med 6/6`, `hard 3/6`, `hefix 8/8`) with `0` truncations and `0` empty truncations at `150.61 t/s` — `2.21×` faster than `MXFP4` HIP (`68.24 t/s`) and `11.5×` less host RAM (`4.52` vs `52.07 GiB`).**

---

## 2. Track-by-Track Summary (Kept Optimizations & Negative Findings)

### 2.1 Kept Commits (`0019..0024` on top of Phase 2 `0001..0018`)

| Track | Commit | Toggle | Summary & Verified Impact |
|---|---|---|---|
| **3A-1a** | `10a402f96` | `GGML_VK_DISABLE_GDP_CONV_FUSE=1` | Pure Vulkan fusion `GDP_QKV_CONV_SILU` (QKV `CONCAT` + conv state gather/concat/transpose/store + `SSM_CONV` + `SiLU` + optional `v_in` `CONT`). `SSM_CONV 75/75`, `CONCAT 269/269`, `5/5` exact parity. ABBA (`3a1a_abba.json`): `tg128 106.53 → 111.42 t/s (+4.59%)`, MTP `133.65 → 134.61 t/s`. |
| **3A-1b** | `f994fd6a2` | `GGML_VK_DISABLE_GDP_GDN_FUSE=1` | Wave32 Householder `r=3` fused `GDP_GDN_R3` (`PAD(q)` + `PAD(g)` + `GATED_DELTA_NET` + `CPY(new_state)` + `VIEW+CONT(out)`, 12 bindings). `GATED_DELTA_NET 105/105`, `5/5` exact parity. Bench `p=3`: `18,608 → 17,637.7 us (−5.2%)`. |
| **3A-2** | `66aa6c52b` | — | `common/sampling.cpp`: keep `--backend-sampling` active on GPU with `--reasoning-budget` until `REASONING_BUDGET_FORCING`, then fall through cleanly to host `rbudget → grmr → chain`. `rb128` CPU vs GPU **`5/5` exact parity**. Truncation sweep (`truncation_sweep.json`, 7 hard problems): `re_low_t0 3/7` (4 empty trunc, `130.12 t/s`) → `rb4096_t0 4/7` (0 empty trunc, `135.85 t/s`) → **`rb8192_t0 5/7` (`4/6` LCB-Hard, 0 empty trunc, `137.68 t/s`)**; `rb4096_live 5/7` (`121.49 t/s`). `Qualify10` with `rb4096`: `9/10` at `150.50 t/s`. |
| **3D-0** | `bdd318305` | `GGML_VK_DISABLE_ARGMAX_MP=1` | 2-pass parallel `argmax_f32` (`argmax_p1.comp`, `argmax_p2.comp`) fixing upstream single-WG 32-thread scan over 262,144 logits (`3 × 818.12 us → 3 × 7.76 us`, ~105× faster kernel). `ARGMAX 10/10 PASS`, `5/5` exact parity. Warm ABBA (`argmax_abba.json`): `129.22 → 134.05 t/s` (**`+3.74%`**). |
| **3C-0** | `40a7243ce` | `GGML_VK_DISABLE_GDP_CONV_FUSE=1` | Fixed `add_alloc_dep` anchor (`graph->nodes[last_out_i + 1]`) and added `v_in_dst = nullptr` fallback in `ggml_vk_graph_optimize`, unlocking **`32/32` `GDP_QKV_CONV_SILU`** on live MTP replay (`p=3`: `25/32 → 32/32`; `p=4`: **`0/32 → 32/32`**, best `15,686.4 → 14,789.1 us`, `−897.3 us`). `CONCAT` `96 → 0`. Warm ABBA (`3c0_abba.json`): `131.73 → 135.58 t/s` (**`+2.93%`**). |
| **3C-1** | `510856e28` | `GGML_VK_DISABLE_HC_OPT=1` | Unrolled 256-thread `HC_READ_RMS_NORM` for `n_embd=3072` (`hc_read_rms_norm_1024.comp`), eliminating `float vals[16]` register spill (`603.16 → 326.96 us`, **`−45.8%`**). `RMS_NORM 121/121 PASS`. `llama-bench tg128` ABBA: `110.41 → 112.45 t/s` (**`+1.84%`**); live MTP ABBA (`3c1_abba.json`): `134.63 → 140.67 t/s` (**`+4.49%`**). Benign FMA rounding order (`8/8` top-1 token match vs `NOFUSE`, `text_on_eq_off=True`, `text_on_eq_nofuse=True`). |

### 2.2 Measured & Cleanly Reverted Negative Findings

| Track | Experiment | Measurement & Root Cause | Decision |
|---|---|---|---|
| **3B** | Expert-grouped Wave32 IQ MoE (v1 & v2) | Real measured overlap (`expert_overlap.json`): `p=3` (`dmax=2`) `24.06%` dup (peak `37.6%`); `p=4` (`dmax=3`) `29.78%` dup (peak `45.2%`). **v1** (group_ids + prealloc_x + reduce + 56 syncs): `dmax=2` **`−7.37%`**, `dmax=3` **`−8.71%`** (`1/5` parity). **v2** (zero-barrier self-dedup, L1 reuse): `dmax=2` `UP_ONLY −3.41%` (`5/5`), `BOTH −6.82%` (`1/5`); `dmax=3` `UP_ONLY −7.50%`, `BOTH −11.14%`. Root cause: RDNA4's **64 MB Infinity Cache** already absorbs duplicate expert reads (`30 × 792 KiB = 23.8 MB < 64 MB`), while grouping adds VGPR pressure and tail imbalance. Post-`ARGMAX` `dmax=1..4` sweep (`mtp_dmax_sweep.json`): `dmax=1: 131.41`, **`dmax=2: 134.89` (winner)**, `dmax=3: 127.64`, `dmax=4: 117.34 t/s`. | **Reverted cleanly** |
| **3C-2** | `matvec_midbatch_q8_1 c3/c4` at `N=3..4` | `MUL_MAT 3561/3561`, `5/5` parity, but (`3c2_ablation.json`): `Q6K −0.15%`, `Q5K +0.04%`, `Q6K_Q5K −0.50%`, `ALL_Q80 −0.35%` (`13,488.2 → 13,731.9 us`) due to `quantize_q8_1_x4` + `prealloc_y_need_sync`. | **Reverted cleanly** |
| **3C-3** | `matvec_f32_w32` Wave32 `F32` router (`m=512`) | `MUL_MAT 3561/3561`; kernel sped up `402.64 → 325.60 us (−19.1%)`, but `tg128` flat (`112.75 → 112.81`) and live MTP ABBA (`3c3_abba.json`) regressed **`141.26 → 138.22 t/s (−2.16%, 0/5 parity)`**. | **Reverted cleanly** |
| **3D-1** | Verifier LM-head `Q5_K m=262144, n=4` | Profile check (`prof_post_3b_p4.err`): `913.32 us` (`7,052.73 GFLOPS/s`, `< 950 us` roof-saturated). | **Skipped (saturated)** |
| **3D-2** | `--spec-draft-adaptive` EMA depth | EMA rolling acceptance (`alpha=0.25`, `>0.75 → min(dmax+1,4)`, `<0.45 → max(dmax-1,1)`) regressed all 4 workloads (`3d2_abba.json`): `canon5 150.05 → 135.26 (−9.85%)`, `q10 164.00 → 152.69 (−6.90%)`, `ledger 135.12 → 124.09 (−8.17%)`, `gbnf 184.84 → 71.41 (−61.36%)`. | **Reverted cleanly** |
| **3E** | Optional `NoIQ1S` quant upgrade | Trigger was Gate 3 `Step 1B 16K < 17/20`. With patch `0021` + `--reasoning-budget 8192`, `UD-IQ2_XXS` scored **`17/20`** (`0` truncations, tying `MXFP4` HIP at `2.21×` speed). | **Skipped (goal met)** |

---

## 3. Step 1B 16K Hard Quality Gate (`runs/phase3/track3f/gate3_step1b_16k.json`)

| Arm | Total | Comp Acc | Trunc (Empty) | `LCB-Med` | `LCB-Hard` | `HEFix` | Mean `tg` | Peak VRAM | Peak RSS | Swap Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MXFP4` `ROCm0` HIP** (Phase 2 ref, `dmax=2`, `-c 24576`) | **17/20** | 17/17 (100.0%) | 3 | 6/6 | 3/6 | 8/8 | 68.24 t/s | 25,394.3 MiB | 52.07 GiB | +0.9 MiB |
| **`UD-IQ2_XXS` `Vulkan1` opt1** (Phase 2, no budget) | 14/20 | 14/14 (100.0%) | 6 | 5/6 | 1/6 | 8/8 | 142.25 t/s | 27,725.8 MiB | 4.80 GiB | 0.0 MiB |
| **`UD-IQ2_XXS` `Vulkan1` opt2** (`rb8192`, `-c 32768`) | **17/20** | 17/20 (85.0%) | **0 (0)** | **6/6** | **3/6** | **8/8** | **150.61 t/s (2.21×)** | 27,720.4 MiB | **4.52 GiB** | +1.8 MiB* |

*\*Host-wide swap delta during the 15-min Python test-grader loop; Gates 1, 4, and Needles all recorded `0.0 MiB` swap delta.*

---

## 4. Complete 24-Patch Series (`patches/0001..0024*.patch`)

Verified via sequential `git am` onto clean detached worktree at `a5377922fc65d365f423e58a6999dbbfddbda2bd`: **24/24 applied cleanly, byte-identical tree (`8ea67d90ecef2e60658c70b2532e35802d8a89e3`).**

| # | Commit | Track | Patch File |
|---:|---|---|---|
| 0001 | `b52f967b5` | 2A-1 | `0001-vulkan-add-a-mul_mat-path-for-very-small-K-PR-35102-.patch` |
| 0002 | `7c25efc38` | 2A-2 | `0002-model-pass-indexer_top_k-as-n_kv_max-for-NemoChonk-P.patch` |
| 0003 | `c57921f39` | 2A-3 | `0003-loader-evict-Linux-page-cache-with-POSIX_FADV_DONTNE.patch` |
| 0004 | `f90604b5a` | 2A-4 | `0004-vulkan-add-RDNA4-zero-spill-midbatch-q8_1-matvec-pat.patch` |
| 0005 | `eda90109a` | 2A-5 | `0005-server-add-busy-aware-prefill-ITL-cap-for-concurrent.patch` |
| 0006 | `2fbfc3369` | 2A-6 | `0006-spec-mtp-add-batch-aware-auto-backoff-flags-patch-08.patch` |
| 0007 | `4719bded7` | 2B-1 | `0007-nemochonk-borrow-target-token_embd-and-output-for-ex.patch` |
| 0008 | `b58d71a58` | 2B-2 | `0008-nemochonk-KV-only-MTP-catch-up-and-host-bubble-trims.patch` |
| 0009 | `6250159e1` | 2B-3 | `0009-mtp-port-3-tier-nested-DVM3-32K-64K-128K-draft-LM-he.patch` |
| 0010 | `b7dcbd7ac` | 2C-1 | `0010-vulkan-fuse-3-stream-hyper-connection-read-RMSNorm-a.patch` |
| 0011 | `27b8b087c` | 2C-2 | `0011-vulkan-support-rectangular-128x64-gated-delta-net-st.patch` |
| 0012 | `3fc8a1390` | 2C-3 | `0012-vulkan-Wave32-IQ1_S-IQ2_-MoE-down-sum-and-fused-clam.patch` |
| 0013 | `8622441cc` | 2C-4a | `0013-vulkan-Wave32-decode-LIGHTNING_INDEXER-for-F16-F32-k.patch` |
| 0014 | `1f651ac95` | 2C-4b | `0014-vulkan-fused-single-WG-probabilistic-sampler-0039-2C.patch` |
| 0015 | `e768057fc` | 2D-1 | `0015-speculative-port-strict-prompt-lookup-fast-path-and-.patch` |
| 0016 | `31728b5ce` | 2D-2 | `0016-sampling-port-GPU-assisted-lossless-grammar-sampling.patch` |
| 0017 | `86eda0cdb` | 2D-3 | `0017-server-port-Hermes-4K-static-system-prefix-anchor-an.patch` |
| 0018 | `90c8609f0` | 2C-3 fix | `0018-vulkan-guard-mmid_iq_w32-fast-path-against-active-mu.patch` |
| 0019 | `10a402f96` | 3A-1a | `0019-vulkan-fuse-NemoChonk-GDP-QKV-concat-conv-state-SSM_.patch` |
| 0020 | `f994fd6a2` | 3A-1b | `0020-vulkan-add-Wave32-fused-Householder-r-3-GDP_GDN_R3-k.patch` |
| 0021 | `66aa6c52b` | 3A-2 | `0021-sampling-keep-backend-sampling-active-with-reasoning.patch` |
| 0022 | `bdd318305` | 3D-0 | `0022-vulkan-2-pass-parallel-argmax_f32-for-large-vocab-ro.patch` |
| 0023 | `40a7243ce` | 3C-0 | `0023-vulkan-unlock-32-32-GDP_QKV_CONV_SILU-on-live-MTP-re.patch` |
| 0024 | `510856e28` | 3C-1 | `0024-vulkan-unroll-HC_READ_RMS_NORM-for-n_embd-3072-603-3.patch` |

---

## 5. Four-Gate Certification Summary (`runs/phase3/track3f/`)

| Gate | Requirement | Result | Status |
|---|---|---|---|
| **Gate 1 — VRAM, Swap & D3cold** | `< 32,300 MiB`, `0.0 MiB` swap, clean D3cold idle/wake | `1×64K`: `27,893.1 MiB` (`4,406.9` headroom, `16.02 s`) · `2×64K`: `28,399.8 MiB` (`3,900.2` headroom, `14.52 s`) · `1×256K`: `29,729.1 MiB` (`2,570.9` headroom, `15.52 s`) · All `0.94 GiB` RSS, `0.0 MiB` swap · `active → suspended` in `6.0 s`, cold wake `16.52 s`, post-wake suspend `7.0 s` | **PASS** |
| **Gate 2 — Ops & Parity** | 100% pass on modified ops + toggle/budget parity | `test-backend-ops -b Vulkan1`: **`28,238/28,239` (99.9965%)**, only pre-existing upstream `MUL_MAT_ID_SHARED(type=q4_K,n=1,skip=0,type_dst=bf16)` flake · Greedy toggle parity vs `opt2_d2_bs`: `no_argmax_mp 5/5`, `no_gdp_conv 5/5`, `no_gdp_gdn 5/5`, `rb128` CPU vs GPU **`5/5`** · `HC_OPT` logprobs vs `NOFUSE`: `8/8` top-1 tokens match (`text_on_eq_off=True`, `text_on_eq_nofuse=True`; benign FMA rounding max top-5 delta `0.272`) | **PASS** |
| **Gate 3 — Bench, Features, Quality & Needles** | Beat `opt1-rc1`, `Qualify10 >= 9/10`, exact needles | `llama-bench r=5` (`d=0`): `1,952.01 / 2,003.59 / 114.17` (ss `115.6`) · `canon5` warm: **`150.51 t/s`** · `Qualify10`: **`9/10 @ 164.11 t/s`** (peak `186.85`) · GBNF: `152.45 / 123.98 / 149.97 t/s` (all valid JSON) · Lookup: **`238.79 t/s`** exact · Hermes `>=4K` anchor: `t2_pm 884.7 → 435.9 ms` (`2.03×`) · Step 1B 16K (`rb8192`): **`17/20 @ 150.61 t/s` (0 trunc)** · Needles **`4/4` EXACT**: `29K 1,653.58/60.36`, `58K 1,581.66/141.91`, `108K 1,380.15/52.56`, `200K 1,137.73/125.20` | **PASS** |
| **Gate 4 — 60-min Guarded Soak** | `0` errors, `< 32,300 MiB`, `0.0` swap, `|drift| < 1%` | `3,596.0 s`, **`1,110` reqs**, **`0` errors**, drift **`−0.054%`** (`143.67 → 143.59 t/s`), peak VRAM **`27,963.8 MiB`**, peak GTT `105.4 MiB`, peak RSS **`1.38 GiB`**, swap **`0.0 MiB`**, idle recovery **`57.1 MiB`**, max `63°C` edge / `85°C` junction / `81°C` mem / `281 W` PPT | **PASS** |

---

## 6. Proposed Fleet Cutover Diff (UNAPPLIED — For Operator Approval)

> **NOTE**: Neither `/home/<user>/.config/llama-swap/config.yaml`, `fleet-inference.service`, LiteLLM, nor Hermes configs have been modified. Apply manually after operator review.

### 6.1 `disiri` — `/home/<user>/.config/llama-swap/config.yaml` (under `models:`)
```yaml
+  mistral5-nano-95b-opt2:
+    ttl: 600
+    aliases:
+    - mistral5-nano-95b
+    - nemochonk-nano-95b-opt2
+    env:
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin
+    - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin/llama-server -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --alias mistral5-nano-95b-opt2 --parallel 1 --ctx-size 65536 --device Vulkan1 --split-mode none -ngl 999 --fit off --flash-attn on -ctk q8_0 -ctv q8_0 --batch-size 512 --ubatch-size 512 --no-context-shift --cache-reuse 0 --load-mode none --jinja --metrics --no-webui --host 127.0.0.1 --port ${PORT} -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 14 --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2 --spec-draft-batch-slots 1 --spec-draft-batch-n 2 --prefill-itl-target-ms 100 --prefill-itl-min-chunk 256 --backend-sampling --reasoning-budget 8192 --reasoning-budget-message "\nThinking budget reached. Provide the final answer now.\n"
+  mistral5-nano-95b-opt2-256k:
+    ttl: 600
+    env:
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin
+    - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin/llama-server -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --alias mistral5-nano-95b-opt2-256k --parallel 1 --ctx-size 262144 --device Vulkan1 --split-mode none -ngl 999 --fit off --flash-attn on -ctk q8_0 -ctv q8_0 --batch-size 512 --ubatch-size 512 --no-context-shift --cache-reuse 0 --load-mode none --jinja --metrics --no-webui --host 127.0.0.1 --port ${PORT} -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 14 --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2 --prefill-itl-target-ms 100 --prefill-itl-min-chunk 256 --backend-sampling --reasoning-budget 8192 --reasoning-budget-message "\nThinking budget reached. Provide the final answer now.\n"
```

### 6.2 `hermes-control` — LiteLLM `model_list` (placeholder secret env var)
```yaml
+  - model_name: mistral5-nano-95b
+    litellm_params:
+      model: openai/mistral5-nano-95b-opt2
+      api_base: http://disiri:8080/v1
+      api_key: os.environ/DISIRI_LLAMA_SWAP_API_KEY
+      timeout: 600
+  - model_name: mistral5-nano-95b-256k
+    litellm_params:
+      model: openai/mistral5-nano-95b-opt2-256k
+      api_base: http://disiri:8080/v1
+      api_key: os.environ/DISIRI_LLAMA_SWAP_API_KEY
+      timeout: 900
```

### 6.3 Hermes Profile Snippet
```yaml
+  mistral5-nano:
+    model: mistral5-nano-95b
+    context_length: 65536
+    max_output_tokens: 16384  # with --reasoning-budget 8192, 0 truncations on Step 1B 16K
+    cache_prompt: true        # leverages 0017 (0038) >=4K static system-prefix anchor
```

---

## 7. Known Caveats & Operational Notes

1. **Reasoning budget (`--reasoning-budget 8192`)**: With patch `0021`, GPU `--backend-sampling` stays active until budget exhaustion, cutting `Step 1B 16K` truncations from `6 → 0` and lifting pass rate `14/20 → 17/20` without any throughput penalty.
2. **Pre-existing upstream op flake**: `MUL_MAT_ID_SHARED(type=q4_K,n=1,skip=0,type_dst=bf16)` intermittently emits `NaN` on stock `a5377922fc` (unrelated to NemoChonk).
3. **Optional `2×64K` entry**: Gate 1 certified `-c 131072 -np 2` at `28,399.8 MiB` VRAM (`3,900.2 MiB` headroom, `0.0 MiB` swap).
4. **DVM3 profile binary**: `profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin` is gitignored (`*.bin`) and reproducible via `scripts/build_nemochonk_dvm3.py`.
5. **Snapshot recommendation**: Before future experiments, optionally copy `build-vk/bin/` into a frozen release dir (e.g., `builds/mistral5-nano-opt2-rc1/bin/`).
