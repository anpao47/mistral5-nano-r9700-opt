# Phase 7 Report — `mistral5-nano-opt6` (`mistral5-nano-opt6-rc1`)

- **Date:** 2026-12-20
- **Target Host / GPU:** DISIRI — AMD Radeon AI PRO R9700 (`Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`)
- **Outer Repo:** `anpao47/mistral5-nano-r9700-opt` (`main`, annotated tag `mistral5-nano-opt6-rc1`)
- **`llama.cpp` Branch:** `mistral5-nano-opt6` @ `f1f4fb51f` (**40 patches** off `a5377922fc65d365f423e58a6999dbbfddbda2bd`, exact `HEAD^{tree}` `de1b86a554f15d6a014cf418ac120d6da5075679`)
- **Promoted Default Model (`2×64K`):** `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf` (**`27.243 GiB`**, `1048` tensors, **`0 IQ1_S`**)
- **Ultra-Long Context Model (`1×256K`):** `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`24.922 GiB`, `30,732.2 MiB` peak VRAM, `0.0 MiB` swap)
- **Rollback Anchors (untouched):** `builds/mistral5-nano-opt5-rc1/bin/` (frozen live binaries), `MXFP4Edge6` (`27.946 GiB`)

---

## 1. Headline Results — Phase 6 (`opt5-rc1`) vs Phase 7 (`opt6-rc1`)

| Metric | Phase 6 Stock (`opt5`) | Phase 6 `BF16NoIQ1S` (`opt5`) | **Phase 7 Stock (`opt6`)** | **Phase 7 `BF16NoIQ1S` (`opt6`)** | Δ vs Phase 6 (Stock / Promoted) |
|---|---:|---:|---:|---:|---:|
| `llama-bench d=0 pp512` | `2,348.52` | `2,273.75` | **`2,418.03`** | **`2,347.18`** | **`+2.96%` / `+3.23%`** |
| `llama-bench d=0 pp1024` | `2,877.13` | `2,790.64` | **`2,984.20`** | **`2,930.83`** | **`+3.72%` / `+5.02%`** |
| `llama-bench d=0 pp2048` | `2,884.40` | `2,793.50` | **`3,042.94`** | **`2,944.49`** | **`+5.50%` / `+5.41%`** |
| `llama-bench d=0 tg128` | `117.08` | `116.18` | **`118.48`** | **`117.36`** | **`+1.20%` / `+1.02%`** |
| `llama-bench d=8192 pp512` | `2,327.12` | `2,249.66` | **`2,393.21`** | **`2,309.85`** | **`+2.84%` / `+2.68%`** |
| `llama-bench d=8192 pp1024` | `2,667.13` | `2,596.45` | **`2,788.69`** | **`2,712.07`** | **`+4.56%` / `+4.45%`** |
| `llama-bench d=8192 pp2048` | `2,615.03` | `2,549.49` | **`2,740.42`** | **`2,667.90`** | **`+4.80%` / `+4.64%`** |
| `llama-bench d=8192 tg128` | `112.04` | `111.18` | **`113.33`** | **`112.46`** | **`+1.15%` / `+1.15%`** |
| **`canon5` warm MTP** (`dmax=2`, `-np 1`) | `156.45 t/s` (`0.659`) | `157.80 t/s` (`0.6782`) | **`157.24 t/s` (`0.659`)** | **`159.46 t/s` (`0.6782`)** | **`+0.50%` / `+1.05%`** |
| **`code_edit_spec`** (`min=12, max=28`) | `398.77 t/s` | `366.10 t/s` | **`415.57 t/s`** | **`367.48 t/s`** | **`+4.21%` / `+0.38%`** |
| **`2×64K` `idle_32k` pp / tg** (`mc=64`) | `2,173.8 / —` | `2,122.0 / —` | **`2,223.4 / 132.15`** | **`2,183.4 / 130.85`** | **`+2.28%` / `+2.89%` pp** |
| **`2×64K` `conc_16k` ITL p99** (`mc=64`) | `100.63 ms` | `104.79 ms` | `101.2 ms` (`s0_tg 88.12`) | `104.8 ms` (`s0_tg 85.92`) | `+0.6%` / `0.0%` |
| **`2×64K` `conc_32k` ITL p99** (`mc=64`) | `100.27 ms` | `104.00 ms` | `100.9 ms` (`s0_tg 88.84`) | `103.9 ms` (`s0_tg 88.59`) | `+0.6%` / `-0.1%` |
| **`2×64K` `dual_32k` wall** (`mc=64`) | `26.698 s` | `27.291 s` | **`26.094 s`** | **`26.574 s`** | **`-0.60 s` / `-0.72 s`** |
| **`2×64K` `conc_32k` ITL p99** (`mc=128`) | `140.54 ms` | `146.37 ms` | **`139.0 ms`** (`dual 25.923 s`) | **`145.0 ms`** (`dual 26.690 s`) | **`-1.5 ms` / `-1.4 ms`** |
| **`hermes_cache` cold 5.6K / warm** | `3,288 / 103 ms` | `3,315 / 105 ms` | **`3,213.6 / 103.0 ms`** | **`3,261.5 / 103.3 ms`** | **`-74 ms` / `-54 ms` cold** |
| **`Step 1B 16K`** (`rb8192`, `temp=0`) | — | `20/20 @ 151.95` | — | **`20/20 @ 153.02`** (`0` trunc) | **`+1.07 t/s` (PERFECT!)** |
| **`qwen4_qualify10`** | `10/10 @ 156.51` | `10/10 @ 158.88` | **`10/10 @ 157.52`** | **`10/10 @ 159.92`** | **`+1.01` / `+1.04 t/s`** |
| **`spb40`** (`rb8192`, `conc=2`, `temp=0.6`) | — | `39/40` (`0` trunc) | — | **`39/40`** (`0` trunc, `100.81 t/s`) | hold (`planner 20/20`, `hefix 19/20`, `Python_32`) |
| **`Qualify10`** (`-np 1`, `rb8192`) | — | `7/10 @ 1024`, `9/10 @ 4096` | — | **`7/10 @ 1024` (`160.34`), `9/10 @ 4096`** | hold (`t07`/`t09` PASS at 4096) |
| **`2×64K -b 1024` Peak VRAM** | `28,746.4 MiB` | `31,122.5 MiB` | **`28,747.1 MiB`** | **`31,123.1 MiB`** (`31,318.7` s1b) | flat (`0.0 MiB` swap) |
| **60-min Soak (`3600 s`)** | — | `2,360 req / 0 err / +0.007% / 31,150.5 MiB` | — | **`2,386 req / 0 err / -0.191% / 31,595.5 MiB`** | **PASS (`0.0 swap`, `57.1 MiB` idle)** |

---

## 2. Phase 7 Commits on `llama.cpp` (`mistral5-nano-opt6`)

6 new commits over `mistral5-nano-opt5` (`6115b5d22`, total **40 patches** off `a5377922fc65d365f423e58a6999dbbfddbda2bd`, exact tree SHA `de1b86a554f15d6a014cf418ac120d6da5075679`):

1. **`c58949d8d` (7A-1):** `ggml-vulkan: lower FUSED_QKV_CONCAT min_tok gate from 128 to 64 for mc=64 prefill (7A-1)` — kill switch `GGML_VK_DISABLE_QKV_CONCAT_64=1`
2. **`8cd6bd351` (7C-1):** `ggml-vulkan: keep GDP_PREFILL_CONV_SILU inputs alive in graph_optimize to eliminate copyBuffer (7C-1)` — kill switch `GGML_VK_DISABLE_PREFILL_CONV_NOCOPY=1`
3. **`8b811aa5f` (7B-1):** `ggml-vulkan: fuse Q8_1_x4 quantization into HC_WRITE_MIX_READ_RMS_NORM and HC_READ_RMS_NORM for decode (7B-1)` — kill switch `GGML_VK_DISABLE_FUSED_Q8_1=1`
4. **`1265cdce0` (7C-2b):** `ggml-vulkan: fuse SCALE+TANH+SCALE+RELU+SQR epilogue into MUL_MAT_ID coopmat1 prefill (7C-2b)` — kill switch `GGML_VK_DISABLE_MMID_ACT_FUSE=1`
5. **`18c2bdfe9` (7B-1b):** `ggml-vulkan: extend HC fused Q8_1_x4 lookahead and guard prealloc_y eviction (7B-1b)`
6. **`f1f4fb51f` (7B-2):** `ggml-vulkan: fuse GDN Q/V Q5_K decode matvecs into dual-projection kernel (7B-2)` — kill switch `GGML_VK_DISABLE_DECODE_MULTI_PROJ=1`

---

## 3. Track-by-Track Summary

### Track 7A — `mc=64` QKV Fusion & Quality Polish
- **7A-1 (`c58949d8d`, KEPT):** Lowered `ggml_vk_can_fuse_qkv_concat` minimum token gate `128 → 64`. `PERF_LOGGER` `pp64`: `84,879.6 → 82,534.8 us` (`-2.76%`, 64 `CONCAT`s removed). Steady-state `pp64` ABBA (`-r 15` after `-r 3` warmup): **`+1.10%` avg (`991.19 → 1,002.09`) / `+1.20%` med (`1,018.57 → 1,030.81`)**. KLD vs `-b 512` improved (`RMS Δp 1.646% → 1.535%`); `-b 64` 10-chunk PPL `5.6243 → 5.6161`. `conc_32k` ITL p99 improved `100.8/100.4 → 100.2/100.2 ms` (`dual_32k 26.701 → 26.643 s`).
- **7A-2 (CLOSED — hold `BF16NoIQ1S`):** HTTP `Range`-grafted `candI` (`blk.8 IQ3_S`), `candJ` (`blk.8,9 IQ3_S`), `candK` (`blk.8 MXFP4`) atop `BF16NoIQ1S`. Although PPL improved (`-0.0038` to `-0.0180`), all three regressed `canon5` MTP acceptance (`0.6782 → 0.6474–0.6624`, `-2.0%` to `-3.43%` t/s) and `candK` exceeded `32,000 MiB`. Deleted temporary slices and candidate GGUFs; held `BF16NoIQ1S` (`runs/phase7/track7a/track7a_summary.json`).

### Track 7B — Decode Optimizations (`157.80 → 159.46 t/s` `canon5`, `tg128 +1.20%`)
- **7B-1 (`8b811aa5f`, KEPT):** Fused `Q8_1_x4` quantization directly into `HC_WRITE_MIX_READ_RMS_NORM` and `HC_READ_RMS_NORM` for `n=1..4` decode. `5/5` bit-exact parity (`dmax=0` & `dmax=2`); warm ABBA `tg128 +0.88% (116.94 → 117.97)`, `pp1 +2.86%`, `pp2 +1.34%`, `pp3 +1.28%`, `canon5` stock `+0.73%`, `BF16NoIQ1S +0.56%`.
- **7B-1b (`18c2bdfe9`, KEPT):** Widened HC lookahead `12 → 24` with a `prealloc_y` eviction safety guard for intervening quantized matmuls/mmids. `5/5` bit-exact parity; warm ABBA `tg128 117.00 → 118.08 (+0.92%)`, `pp2 +2.57%`, `canon5` stock `157.58`, `BF16NoIQ1S 159.24` (`runs/phase7/track7b/7b1b_moe_hc_verify.json`).
- **7B-2 (`f1f4fb51f`, KEPT):** Added standalone Wave64 `mul_mat_vecq_dual_q5_k.comp` (`BLOCK_SIZE = device->subgroup_size`, matching stock `mul_mat_vec_q5_k_q8_1_f32` exact reduction order) fusing all 32 GDN `(q_mm 3072, v_mm 4608)` `Q5_K` decode matvecs while keeping `GDP_QKV_CONV_SILU` **`32/32` intact** and reusing `prealloc_y` `Q8_1_x4`.
  - Earlier Wave32 draft showed `0/5` parity due to 6-vs-3 iteration FP32 reduction-order tie-breaks and `GGML_VULKAN_INTEGER_DOT_GLSLC_SUPPORT` being undefined in `build-vk`; fixed both cleanly before committing.
  - `test-backend-ops -b Vulkan1 -o MUL_MAT`: **`3,561/3,561 PASS`**.
  - `PERF_LOGGER` `32/32` active: `pp1 -13.2%`, `pp2 -11.5%`, `pp3 -18.1%`, `tg16 -9.9%` vs separate `q5_K` launches.
  - `5/5` bit-exact parity at `dmax=0` (`117.92 → 118.61`, `+0.59%`) and `dmax=2` (`stock 157.86 → 158.06`, `BF16NoIQ1S 159.09 → 159.38`).
  - Warm `llama-bench` ABBA: `tg128 +0.46% (118.18 → 118.72)`, `pp1024 +0.68% (3,029.59 → 3,050.14)` (`runs/phase7/track7b/7b2_dual_proj_verify.json`).
- **7B-3 (DONE — hold `dmax=2, p_min=0.0`, default `DVM3`):**
  - MTP sweep on `BF16NoIQ1S` (`runs/phase7/track7b/7b3_mtp_sweep.json`): `(dmax=2, p_min=0.0)` **`159.15 t/s` (`acc 0.6782`)** decisively beat `dmax=3` (`p_min=0.0/0.05/0.10`: `149.05 / 149.40 / 149.44 t/s`, `acc 0.5423`).
  - Coding `DVM3` warm ABBA (`runs/phase7/track7b/7b3_dvm3_check.json`): default `159.58 t/s` vs coding `159.55 t/s` (`-0.02%`), both `10/10 qwen4_qualify10`. Held default `DVM3`.

### Track 7C — Prefill Breakthrough (`> 3,040 pp2048` Stock!)
- **7C-1 (`8cd6bd351`, KEPT):** Kept `GDP_PREFILL_CONV_SILU` inputs alive via `add_alloc_dep()` in `ggml_vk_graph_optimize` to eliminate `copyBuffer` (`15,371 → 9,021 us`, `-41.3%`). Warm ABBA: `pp512 +1.14%`, `pp1024 +2.00%`, `pp2048 +1.94%`, `6/6` exact parity (`runs/phase7/track7c/7c1_verify.json`).
- **7C-2 (`BK=64` `MUL_MAT_ID`, REVERTED):** Pushed LDS > 32 KB on RDNA4 Wave32 `128×32`, slashing occupancy and regressing total `MUL_MAT_ID` `+10.1%` stock / `+14.2%` `BF16NoIQ1S` (`iq2_s +41.2%`). Reverted cleanly (`runs/phase7/track7c/7c2_verify.json`). **Do NOT retry `BK=64`.**
- **7C-2b (`1265cdce0`, KEPT):** Fused `SCALE+TANH+SCALE+RELU+SQR` epilogue into `MUL_MAT_ID` coopmat1 prefill (`mul_mm.comp`), reusing unused trailing FP8 push-constant slots (`84 B` unchanged) and exact clamped `unary_ops.glsl` `op_tanh` formula.
  - `test-backend-ops -o MUL_MAT_ID`: PASS; KLD OFF vs ON: **`99.9% = 0.000000`, `RMS Δp = 0.000%`**, `6/6` exact greedy parity.
  - `PERF_LOGGER` `-p 1024`: `SCALE+TANH+SCALE+RELU+SQR` `60x (16.36 ms) → 32x (1.49 ms, -90.9%)`.
  - Warm ABBA: stock `pp512 +2.45% / pp1024 +3.62% / pp2048 +3.53%`; `BF16NoIQ1S` `pp512 +4.50% / pp1024 +3.85% / pp2048 +3.63%` (`runs/phase7/track7c/7c2b_mmid_act_verify.json`).

### Track 7D — Local Upstream `llama.cpp` PR Prep (`upstream-prep/`)
- **STRICTLY LOCAL — zero upstream pushes, zero GitHub PRs or Draft PRs opened.**
- Prepared two standalone `format-patch` bundles targeting base `a5377922fc65d365f423e58a6999dbbfddbda2bd`:
  1. `upstream-prep/01_gdn_nom1_coopmat1/` (`0001-ggml-vulkan-gdn-nom1-coopmat1.patch`, 11,132 B, adapted cleanly to `D * p.H` with zero `27b8b087c` NemoChonk leakage) + `PR_DESCRIPTION.md`.
  2. `upstream-prep/02_mmid_small_n_selector/` (`0001-ggml-vulkan-mmid-small-n-tile.patch`, 6,542 B) + `PR_DESCRIPTION.md`.
- Verified `git apply --check` `rc=0` individually and combined on a fresh detached base worktree (`upstream-prep/apply_check_verify.json`).

### Track 7E — Gate 1–4 Certification & Patch Replay
- **Patch Export & Replay (`runs/phase7/track7e/patch_replay_verify.json`):** Exported `patches/0001..0040-*.patch` off `a5377922fc65d365f423e58a6999dbbfddbda2bd..mistral5-nano-opt6`; clean detached `git am --3way` replay matched exact tree SHA **`de1b86a554f15d6a014cf418ac120d6da5075679`**.
- **Gate 1 (`runs/phase7/track7e/gate1_vram.json`):** Stock `1×64K 28,187.6 / 2×64K 28,747.1 / 1×256K 30,732.2 MiB`; `BF16NoIQ1S` `1×64K 30,563.7 / 2×64K 31,123.1 MiB` (all `0.0 MiB` swap, PASS). `BF16NoIQ1S` `1×256K` peaked `32,616.1 MiB` (`fits=False`; keep stock `UD-IQ2_XXS` for `1×256K`).
- **Gate 2 (`runs/phase7/track7e/gate2_ops.json`):** Full `test-backend-ops test -b Vulkan1`: **`28,238 / 28,239 PASS`** (sole failure is the exact same upstream `MUL_MAT_ID_SHARED(type=q4_K,n=1,skip=0,type_dst=bf16)` flake seen in Phase 6). **All 5 Phase 7 `GGML_VK_DISABLE_*` toggle checks PASS:** `QKV_CONCAT_64` (`qkv_concat 32 → 0`), `PREFILL_CONV_NOCOPY` (`pconv 9.01 → 15.41 ms`), `MMID_ACT_FUSE` (`tanh 32/1.48 ms → 60/16.29 ms`), `FUSED_Q8_1` (`dual_q5k 0.992 → 1.187 ms`), `DECODE_MULTI_PROJ` (`dual_q5k 32 → 0`, `gdp_qkv 32 → 32`).
- **Gate 3 (`runs/phase7/track7e/gate3_*.json`):** All performance & quality suites PASS (see Section 1 table).
- **Gate 4 (`runs/phase7/track7e/gate4_soak.json`):** 60-min (`3,605.3 s`) guarded soak on `BF16NoIQ1S` `2×64K -b 1024 mc=64 min=12 max=28`: **`2,386` requests**, **`0` errors**, **`-0.191%` drift** (`162.39 → 162.08 t/s`, 796 probes), **`31,595.5 MiB` peak VRAM** (flat across the hour), **`1.69 GiB` RSS**, **`0.0 MiB` swap delta**, **`57.1 MiB` idle VRAM after**, `max_hwmon`: `edge 65.0°C / junction 87.0°C / mem 82.0°C / PPT 301.0 W`.

---

## 4. Proposed (UNAPPLIED) `llama-swap` Config Diff

Live `llama-swap` remains untouched on frozen `builds/mistral5-nano-opt5-rc1/bin/`. When promoting `opt6-rc1`, freeze `build-vk/bin/` into `builds/mistral5-nano-opt6-rc1/bin/` and swap the binary path + alias (runtime flags remain identical):

```diff
--- a/home/<user>/.config/llama-swap/config.yaml
+++ b/home/<user>/.config/llama-swap/config.yaml
@@
   mistral5-nano-coder:
     ttl: 600
     aliases:
-      - mistral5_nano_opt5_2x64k
+      - mistral5_nano_opt6_2x64k
       - deep-coder
     env:
-      - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt5-rc1/bin
+      - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt6-rc1/bin
       - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
     cmd: >-
-      /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt5-rc1/bin/llama-server
+      /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt6-rc1/bin/llama-server
       -m /home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf
       --alias mistral5-nano-coder --device Vulkan1 --split-mode none -ngl 999 --fit off
       -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified
       --load-mode none --jinja -fa on -b 1024 -ub 1024
       --no-context-shift --cache-reuse 0 --slot-prompt-similarity 0.50
       -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999
       --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0
       --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 28
       --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2
       --spec-draft-batch-slots 1 --spec-draft-batch-n 2
       --prefill-itl-target-ms 100 --prefill-itl-min-chunk 64
       --backend-sampling
       --reasoning-budget 8192 --reasoning-budget-message "\nThinking budget reached. Provide the final answer now.\n"
       --host 127.0.0.1 --port ${PORT}
```

---

## 5. Reverted / Negative Results (Do Not Retry in Future Phases)
- **Track 7A-2 (`candI`/`candJ`/`candK`):** Upgrading `blk.8`/`blk.9` above `BF16NoIQ1S` consistently drops MTP draft acceptance (`0.6782 → 0.6474–0.6624`).
- **Track 7C-2 (`BK=64` `MUL_MAT_ID`):** Pushes LDS > 32 KB on RDNA4 Wave32 `128×32`, regressing `MUL_MAT_ID` `+10.1%` / `+14.2%`.
- **Track 7B-3 (`dmax=3`, coding `DVM3`):** `dmax=3` drops `canon5` `159.15 → 149.05–149.44 t/s` (`acc 0.5423`); coding `DVM3` is neutral (`-0.02%`).

---

## 6. Hard Invariants Verified
- Zero modifications to `builds/mistral5-nano-opt5-rc1/`, `ud-iq2-xxs/`, `mxfp4/`, `qwen4-35b-a3b/`, `BF16NoIQ1S`, `MXFP4Edge6`, `fleet-inference.service`, `~/.config/llama-swap/config.yaml`, `Qwen4_35B_A3B Optimization/`, `DISIRI_MODEL_OPTIMIZATION/`, `runs/phase0..6/`, `harness/phase1_hard_quality_gate.py`, or OS drivers.
- Zero pushes to external upstream `llama.cpp` remotes; zero GitHub PRs or Draft PRs opened.
- Zero `bin_base/`, `builds/`, GGUFs, or `.log` files committed; `/tmp/phase7_*` cleaned.
- R9700 confirmed idle (`57.1 MiB` VRAM, zero `llama-server` processes).
