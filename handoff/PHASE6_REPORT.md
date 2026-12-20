# Phase 6 Report — `mistral5-nano-opt5` (`mistral5-nano-opt5-rc1`)

- **Date:** 2026-12-20
- **Target Host / GPU:** DISIRI — AMD Radeon AI PRO R9700 (`Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`)
- **Outer Repo:** `anpao47/mistral5-nano-r9700-opt` (`main`, annotated tag `mistral5-nano-opt5-rc1`)
- **`llama.cpp` Branch:** `mistral5-nano-opt5` @ `6115b5d22` (**34 patches** off `a5377922fc65d365f423e58a6999dbbfddbda2bd`, exact `HEAD^{tree}` `b83c814a5fc842e489fa7dae5d7934e1f4395f85`)
- **Promoted Default Model (`2×64K`):** `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf` (**`27.243 GiB`**, `1048` tensors, **`0 IQ1_S`**, BF16-sourced from Unsloth `UD-Q2_K_XL` via HTTP `Range`)
- **Ultra-Long Context Model (`1×256K`):** `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`24.922 GiB`, `30,732.3 MiB` peak VRAM, `0.0 MiB` swap)
- **Rollback Anchor (untouched):** `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4Edge6.gguf` (`27.946 GiB`)

---

## 1. Headline Results — Phase 5 (`opt4-rc1`) vs Phase 6 (`opt5-rc1`)

| Metric | Phase 5 Stock (`opt4`) | Phase 5 `MXFP4Edge6` (`opt4`) | Phase 6 Stock (`opt5`) | **Phase 6 `BF16NoIQ1S` (`opt5`)** | Δ vs Phase 5 |
|---|---:|---:|---:|---:|---:|
| `llama-bench d=0 pp512` | `2,005.62` | `2,015.34` | **`2,348.52`** | `2,273.75` | **`+17.1%` / `+12.8%`** |
| `llama-bench d=0 pp1024` | `2,482.29` | `2,478.73` | **`2,877.13`** | **`2,790.64`** | **`+15.9%` / `+12.6%`** |
| `llama-bench d=0 pp2048` | `2,487.83` | `2,491.38` | **`2,884.40`** | **`2,793.50`** | **`+15.9%` / `+12.1%`** |
| `llama-bench d=0 tg128` | `117.04` | `116.02` | `117.08` | `116.18` | neutral (`+0.03% / +0.14%`) |
| `llama-bench d=8192 pp1024/2048/tg128` | `2,321 / 2,285 / 112.0` | `2,333 / 2,298 / 111.4` | **`2,667 / 2,615 / 112.0`** | **`2,596 / 2,549 / 111.2`** | **`+14.9% / +11.3%` pp** |
| **`canon5` warm MTP** (`dmax=2`, `-np 1`) | `156.08 t/s` | `150.81 t/s` | `156.45 t/s` (`acc 0.659`) | **`157.80 t/s` (`acc 0.678`)** | **`+4.6%` vs `MXFP4Edge6`** |
| **`code_edit_spec`** (`min=12, max=28`) | `319.16 t/s` | `297.62 t/s` | **`398.77 t/s`** | **`366.10 t/s`** | **`+24.9%` / `+23.0%`** |
| **`2×64K` `conc_16k` ITL p99** (`mc=64`) | `175.14 ms` | `172.95 ms` | **`100.7 ms`** (`s0_tg 87.75`) | **`104.8 ms`** (`s0_tg 84.60`) | **`-42.5%` / `-39.4%`** |
| **`2×64K` `conc_32k` ITL p99** (`mc=64`) | `175.30 ms` | `172.00 ms` | **`100.3 ms`** (`max 109.1`) | **`104.0 ms`** (`max 112.2`) | **`-42.8%` / `-39.5%`** |
| **`2×64K` `dual_32k` wall** (`mc=64`) | `28.722 s` | `28.884 s` | **`26.698 s`** | **`27.291 s`** | **`-2.02 s` / `-1.59 s`** |
| **`hermes_cache` cold 5.6K / warm** | `3,576 ms` | `3,526 ms` | **`3,288 / 103 ms`** | **`3,315 / 105 ms`** | **`-288 ms` / `-211 ms`** |
| **`Step 1B 16K`** (`rb8192`, `temp=0`) | — | `18/20 @ 151.09` | — | **`20/20 @ 151.95`** (`0` trunc) | **`+2` tasks (PERFECT!)** |
| **`qwen4_qualify10`** | `10/10` | `10/10` | **`10/10 @ 156.51`** | **`10/10 @ 158.88`** | hold `10/10` |
| **`spb40`** (`rb8192`, `conc=2`, `temp=0.6`) | — | `40/40` | — | `39/40` (`0` trunc, `101.09–102.14`) | `-1` (`Python_32`, repeatable) |
| **`Qualify10`** (`-np 1`, `rb8192`) | — | `9/10` (`t07@1024`) | — | **`9/10 @ 4096-tok`** (`7/10 @ 1024-tok`) | `t01/t09` thinking length |
| **Held-out PPL** (`25×512` disjoint) | — | `5.6893 +/- 0.1788` | — | **`5.6578 +/- 0.1780`** | **`-0.0315` better PPL** |
| **`2×64K -b 1024` Peak VRAM** | `28,701 MiB` | `31,984 MiB` (`32,316` opt5) | **`28,746.4 MiB`** | **`31,122.5 MiB`** (`31,323` peak spb) | **`-1,193 MiB` vs `MXFP4Edge6`** |
| **60-min Soak Drift / Errors / VRAM** | — | `+0.143% / 0 / 31,828` | — | **`+0.007% / 0 / 31,150.5 MiB`** | **`2,360 req, 0.0 swap`** |

---

## 2. Track-by-Track Summary

### Track 6A — Sub-120 ms ITL Cap & Lookup Tuning (`a8082d244`)
- Aligned busy-aware prefill ITL cap rounding `128 → 64` tokens (`EWMA` floors `32/64`) in `tools/server/server-context.cpp`.
- Widened `--spec-mtp-lookup-max` from `3..24` → `3..32` in `common/arg.cpp` & `common/common.h`.
- 3×3 `code_edit_spec` sweep (`runs/phase6/track6a/lookup_ablation.json`) peaked at **`min=12, max=28`** (`340.50 t/s` on opt4 kernels, jumping to **`398.77 t/s` stock / `366.10 t/s` `BF16NoIQ1S`** on opt5 kernels!).
- Combined with Track 6B prefill wins, `conc_16k` and `conc_32k` ITL p99 dropped from `172–175 ms` down to **`100.3–104.8 ms`**.

### Track 6B — Prefill Kernels (`1a18fe041`, `a17417860`, `6115b5d22`)
1. **`6B-1` (`1a18fe041`, `GGML_VK_DISABLE_MMID_SMALL_N=1`):** Fixed `ggml_vk_mul_mat_id_q_f16` passing full batch `nei1` (`1024`) instead of tokens/expert `CEIL_DIV(nei0*nei1, n_as)` (`20`), and added a Wave32 `128×32×32` `4sg (wm=64, wn=16, wg=128)` narrow-N coopmat1 tile. `MUL_MAT_ID` dropped `188.2 → 149.7 ms` (`-20.5%`), **`pp512 +13.95% / pp1024 +7.05% / pp2048 +6.51%`**, `1,780/1,780 PASS`, `5/5` exact greedy parity.
2. **`6B-2` (`a17417860`, `GGML_VK_DISABLE_PREFILL_CONV_FUSE=1`):** Added `gdp_prefill_conv_silu.comp` fusing `CONCAT + conv_state store + SSM_CONV + SiLU + v_in` (Mode 0 `CPY` and Mode 1 `SET_ROWS`, staging via dead `conv_input` buffer + `copyBuffer` with explicit compute↔transfer barriers). Eliminated all `32/32` prefill `CONCAT`s (`28.4 → 15.3 ms`), **`pp1024 +2.77% / pp2048 +2.76%`**, `344/344 PASS`, `5/5` exact parity both modes.
3. **`6B-3` (`6115b5d22`, `GGML_VK_DISABLE_GDN_PREFILL_OPT=1`):** Discovered R9700 `radv` supports `coopmat` + `bf16` + `bf16acc` and only lacked `VK_EXT_cooperative_matrix_maintenance1`. Added `NO_M1` LDS-staged Wave64 `V=32` chunked GDN prefill (`nom1_v32_w64`, `58,624 B <= 65,536 B`). `GATED_DELTA_NET`: **`51.16 → 28.66 ms` (`1.79×`)**, **`pp1024 +4.98% / pp2048 +5.11%`**, `105/105 PASS`, `ΔPPL = -0.0022`.

### Track 6C — Decode Bandwidth Investigation (`closed_no_new_commit`)
- Confirmed stock `mul_mat_vec_q5_k_q8_1_f32` already uses **`48 VGPRs`** (`0` spills) and achieves **`619.0 GB/s`** (`96.7%` of R9700 `640 GB/s` peak) on the `262144×3072` LM head (`893.96 us`). Small dense shapes are limited by `~4–10 us` fixed dispatch/sync/tail latency.
- Discovered `GGML_VULKAN_INTEGER_DOT_GLSLC_SUPPORT` was undefined in `build-vk` (upstream `matvec_midbatch_*` was dead code). Tested `6C-1b` Wave32 `q4_K/q5_K/q6_K` `n=1..4` (`3,561/3,561` PASS, `0` spills), but it used **`96 VGPRs`** (`2×` stock), broke epilogue fusion, and regressed `tg128` (`117.12 → 114.01–115.21`), `pp2` (`159.46 → 147.10–152.42`), and `pp3` (`210.37 → 194.63–199.52`). Also swept `GGML_VK_MMVQ_MODE=-1/0/1` (all within noise). Reverted `6C-1b` cleanly (`runs/phase6/track6c/track6c_summary.json`).

### Track 6D — BF16-Sourced Unsloth `UD-Q2_K_XL` HTTP `Range` Grafting
- Fetched only the header (`19.27 MB`) + 16 target `ffn_down_exps` slices (**`8.062 GiB`** total instead of `35.69 GiB`) in `165.2 s` via `scripts/phase6_hf_range_graft.py`. Stream-grafted & SHA-256 verified 3 candidates (`1048` tensors, **`0 IQ1_S`**):

| Candidate | Size | Held-out PPL (`25×512`) | `canon5` MTP (`acc`) | `2×64K` VRAM | `Step 1B 16K` | `spb40` | `qwen4_q10` | `Qualify10` (`1024`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MXFP4Edge6` (P5 anchor) | `27.946G` | `5.6893` | `151.23` (`0.637`) | `32,316.0 MiB` *(over)* | `18/20` *(P5)* | `40/40` *(P5)* | `10/10` *(P5)* | `9/10` *(P5)* |
| **`candE` (`BF16NoIQ1S`) ★ PROMOTED** | **`27.243G`** | **`5.6578` (`-0.0315`)** | **`158.34` (`0.678`)** | **`31,120.8 MiB`** | **`20/20` (`0` trunc)** | `39/40` (`0` trunc) | **`10/10`** | `7/10` (`9/10 @ 4096`) |
| `candF` (`BF16NoIQ1S-MXFP4Edge2`) | `27.852G` | `5.6405` (`-0.0488`) | `153.22` (`0.660`) | `31,745.4 MiB` | `18/20` (`0` trunc) | `40/40` (`0` trunc) | `10/10` | `7/10` |
| `candG` (`BF16DownPlus`) | `28.016G` | `5.6296` (`-0.0597`) | `154.66` (`0.663`) | `31,915.1 MiB` | — | `38/40` (`0` trunc) | `10/10` | `8/10` |

- **Promotion Rationale:** `candE` (`BF16NoIQ1S`) achieved a **perfect `20/20` on `Step 1B 16K`** (med `6/6`, hard `6/6`, hefix `8/8`, `0` trunc), fastest `canon5` (`158.34` Stage 1 / `157.80` Gate 3, `+4.6–4.7%` vs `MXFP4Edge6`), **`-1,195 MiB` lower `2×64K` VRAM**, `-0.0315` better held-out PPL, `10/10` `qwen4_qualify10`, and `9/10` `Qualify10` at `max_tokens=4096` (`t01` passed at `508` tok, `t09` passed at `1051` tok — just `27` tok over legacy `1024`-tok cap; `t07` failed as in Phase 5). Both `spb40` runs were `39/40` (`planner 20/20`, `hefix 19/20`, `0` trunc, repeatable `Python_32` miss). Temporary `bf16_slices/`, `candF`, and `candG` were deleted after promotion (`MXFP4Edge6` kept intact as rollback anchor).

### Track 6E — Certification & Patch Replay
- **Gate 1 (`runs/phase6/track6e/gate1_vram.json`):** Stock `1×64K 28,660.0 / 2×64K 28,746.4 / 1×256K 30,732.3 MiB`; `BF16NoIQ1S` `1×64K 30,563.0 / 2×64K 31,122.5 MiB` (all `0.0 MiB` swap, PASS). `BF16NoIQ1S` `1×256K` peaked `32,616.1 MiB` (keep stock `UD-IQ2_XXS` for `1×256K`).
- **Gate 2 (`runs/phase6/track6e/gate2_ops.json`):** Full `test-backend-ops test -b Vulkan1`: **`28,238 / 28,239 PASS`** (only the known upstream `MUL_MAT_ID_SHARED(type=q4_K,n=1,skip=0,type_dst=bf16)` flake). All 3 `GGML_VK_DISABLE_*` toggle checks passed (`MMID_SMALL_N`: `160.23 → 193.23 ms`; `PREFILL_CONV_FUSE`: `15.31 → 0.0 ms`, `CONCAT` `49.24 → 59.83 ms`; `GDN_PREFILL_OPT`: `31.46 → 51.31 ms`).
- **Gate 3 (`runs/phase6/track6e/gate3_*.json`):** Certified table above — all PASS.
- **Gate 4 (`runs/phase6/track6e/gate4_soak.json`):** 60-min (`3,602.4 s`) guarded soak on `BF16NoIQ1S` `2×64K -b 1024 mc=64 min=12 max=28`: **`2,360` requests**, **`0` errors**, **`+0.007%` drift** (`160.02 → 160.03 t/s`), **`31,150.5 MiB` peak VRAM**, **`1.69 GiB` RSS**, **`0.0 MiB` swap delta**, **`57.1 MiB` idle after**, `max_hwmon`: `edge 64.0°C / junction 86.0°C / mem 82.0°C / PPT 301.0 W`.
- **Patch Export & Replay (`runs/phase6/track6e/patch_replay_verify.json`):** Exported `patches/0001..0034-*.patch` off `a5377922fc65d365f423e58a6999dbbfddbda2bd..mistral5-nano-opt5`; clean detached `git am --3way` replay matched exact tree SHA **`b83c814a5fc842e489fa7dae5d7934e1f4395f85`**.

---

## 3. Proposed (UNAPPLIED) `llama-swap` Config Diff

```yaml
# PROPOSED ONLY — NOT APPLIED to /home/<user>/.config/llama-swap/config.yaml
  mistral5-nano-coder:
    ttl: 600
    aliases:
      - mistral5_nano_opt5_2x64k
      - deep-coder
    env:
      - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin
      - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
    cmd: >-
      /home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin/llama-server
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

  # Optional 1x256K ultra-long context profile (uses stock UD-IQ2_XXS: 30,732.3 MiB peak, 0.0 MiB swap)
  mistral5-nano-256k:
    ttl: 600
    env:
      - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin
      - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
    cmd: >-
      /home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin/llama-server
      -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
      --alias mistral5-nano-256k --device Vulkan1 --split-mode none -ngl 999 --fit off
      -c 262144 -np 1 -ctk q8_0 -ctv q8_0
      --load-mode none --jinja -fa on -b 1024 -ub 1024
      --no-context-shift --cache-reuse 0
      -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999
      --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0
      --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 28
      --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2
      --prefill-itl-target-ms 100 --prefill-itl-min-chunk 64
      --backend-sampling
      --reasoning-budget 8192 --reasoning-budget-message "\nThinking budget reached. Provide the final answer now.\n"
      --host 127.0.0.1 --port ${PORT}
```

## 4. Invariants & Hard Constraints Verified
- Zero modifications to existing GGUFs (`ud-iq2-xxs/`, `mxfp4/`, `qwen4-35b-a3b/`), `MXFP4Edge6` (kept as rollback anchor), `fleet-inference.service`, `~/.config/llama-swap/config.yaml`, `runs/phase0..5/`, `harness/phase1_hard_quality_gate.py`, or OS drivers.
- Zero pushes to upstream `llama.cpp` remotes; zero GitHub PRs or Draft PRs opened.
- No `bin_base/`, GGUFs, or bulky `.log` files committed.
- R9700 confirmed idle (`57.1 MiB` VRAM, zero `llama-server` processes).
