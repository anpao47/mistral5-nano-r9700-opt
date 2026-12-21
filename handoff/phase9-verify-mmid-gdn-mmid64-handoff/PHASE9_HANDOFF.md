# Phase 9 Handoff — `mistral5-nano-opt8` (`pp3` Verify / `lm_head` / GDN Glue / `BM=64` MoE `down_proj` / `mc=32` QKV Concat / Upstream Rebase Check)

**Created:** 2026-12-21  
**Target host:** DISIRI (`ssh -o BatchMode=yes disiri ...`, AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`)  
**Starting baseline:** Certified **`mistral5-nano-opt7-rc1`** (live on `llama-swap`)

---

## 0. High-Level Track Order

1. **Track 9A — `pp3` Verify & Decode (`canon5 >= 165–170+ t/s`, `tg128 >= 123–126 t/s`):**
   - `9A-1`: Profile live `canon5` MTP verify `n=3` `lm_head` (`output.weight`, `q5_K m=262144 n=3`) vs `llama-bench -p 3`, `mmid_iq_w32` achieved bandwidth, and remaining `443` `pp3` sync barriers.
   - `9A-2`: `lm_head` `n=2..4` weight-sharing `q5_K` matvec (if live verify doesn't already share weight reads) + low-VGPR `mmid_iq_w32` coalescing / Wave64 / `ROWS` tuning without `acc_b[4]` VGPR bloat.
   - `9A-3`: GDN decode glue fusion (`RMS_NORM+SCALE` into `GDP_QKV_CONV_SILU`/`GATED_DELTA_NET`, or `Q8_1_x4` quant into `o_proj`-input `RMS_NORM+RESHAPE+MUL`) + extend `8A-3` `deferred_singles` wave-packing to `pp3` (`CPY`/`GET_ROWS`/`PAD`).
2. **Track 9B — Prefill (`BF16NoIQ1S >= 3,020+`, stock `>= 3,120+`) & `mc=32` Concurrent ITL:**
   - `9B-1`: `BM=64, BN=32, BK=32` `coopmat1` `MUL_MAT_ID` tile specifically for MoE `down_proj` (`m=768, k=4096`, `77.2 ms`; `LDS <= 32 KB`, independent scalar L1 loads + `vec4(unpack8)`).
   - `9B-2`: Lower `7A-1` `FUSED_QKV_CONCAT` `min_tok` gate `64 → 32` (`GGML_VK_DISABLE_QKV_CONCAT_32=1`) for `8C-1` `mc=32` overlap chunks (`0.93 ms` unfused `CONCAT` at `n_tok=32`), plus vectorize/fuse remaining unfused `HC_WRITE_MIX`/`HC_READ_RMS_NORM` pairs at `pp1024`.
3. **Track 9C — Strictly Local Driver Check & Upstream Rebase Dry-Run (NO external push, NO PR/Draft PR):**
   - Check Mesa/RADV `VK_EXT_cooperative_matrix_maintenance1` status on DISIRI (`vulkaninfo`) and run a read-only rebase dry-run of all 46 patches onto latest `origin/master` on a scratch worktree (updating `upstream-prep/` only if needed).
4. **Track 9D — Certification (Gates 1–4 incl. 60-min Soak), Patch Export + `git am --3way` Verify, Tag `mistral5-nano-opt8-rc1`, Report & Push.**

---

## 1. Starting Baseline (`mistral5-nano-opt7-rc1`, Live on `llama-swap`)

- **Host:** DISIRI (`ssh -o BatchMode=yes disiri ...`)
- **Outer repo:** `/home/<user>/Projects/mistral5-nano-r9700-opt` (`origin` `git@github.com:anpao47/mistral5-nano-r9700-opt.git`, `main` @ `4503ac8`, annotated tag `mistral5-nano-opt7-rc1`)
- **`llama.cpp`:** `/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp` branch `mistral5-nano-opt7` @ `8faf211b8a0f4f4b5bc490403871c6bd3dbdd941` (**46 patches** off `a5377922fc65d365f423e58a6999dbbfddbda2bd`, exact tree SHA **`feddf55530ded69ac43d3af4703467003dd96c73`**) — create local branch **`mistral5-nano-opt8`** off `8faf211b8`.
- **Frozen live `llama-swap` binaries (DO NOT MODIFY):** `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt7-rc1/bin/` (`llama-server` + `lib*.so*`).
- **Frozen rollback binaries (DO NOT MODIFY):** `builds/mistral5-nano-opt6-rc1/bin/` (Phase 7) and `builds/mistral5-nano-opt5-rc1/bin/` (Phase 6).
- **Live `llama-swap` config backup:** `/home/<user>/.config/llama-swap/config.yaml.bak-pre-opt7-rc1` (plus `.bak-pre-opt6-rc1`, `.bak-pre-opt5-rc1`).
- **Live `llama-swap` entries (`fleet-inference.service`, Tailscale `http://<DISIRI_HOST>:8000`):**
  - `mistral5-nano-coder` (aliases `mistral5_nano_opt7_2x64k`, `deep-coder`): `2×64K -b 1024 -ub 1024`, `--prefill-itl-target-ms 80 --prefill-itl-min-chunk 32`, `--spec-mtp-lookup-min 12 --spec-mtp-lookup-max 28`, `--spec-draft-n-max 2 --spec-draft-p-min 0.0`, `BF16NoIQ1S`.
  - `mistral5-nano-256k` (alias `mistral5_nano_opt7_1x256k`): `1×256K -b 1024 -ub 1024`, `--prefill-itl-target-ms 80 --prefill-itl-min-chunk 32`, stock `UD-IQ2_XXS`.
- **Models on disk (read-only):**
  - Promoted default: `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf` (`27.243 GiB`, `0 IQ1_S`)
  - Stock (read-only): `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`24.922 GiB`)
  - Phase 5 rollback anchor: `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4Edge6.gguf` (`27.946 GiB`)
  - External MTP (read-only): `/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.3 GiB`)
  - Default `DVM3`: `/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin`
- **All 8 Active Kill Switches (verified `8/8 PASS` in Phase 8 Gate 2):**
  - `GGML_VK_DISABLE_QKV_CONCAT_64=1` (`7A-1`)
  - `GGML_VK_DISABLE_PREFILL_CONV_NOCOPY=1` (`7C-1`)
  - `GGML_VK_DISABLE_FUSED_Q8_1=1` (`7B-1`/`7B-1b`)
  - `GGML_VK_DISABLE_MMID_ACT_FUSE=1` (`7C-2b`)
  - `GGML_VK_DISABLE_DECODE_MULTI_PROJ=1` (`7B-2`, also gates `8A-2b`)
  - `GGML_VK_DISABLE_DECODE_QKV_TRIPLE=1` (`8A-2b`)
  - `GGML_VK_DISABLE_FINE_SYNC=1` (`8A-3`)
  - `GGML_VK_DISABLE_MMID_DOWN_SUM_PREFILL=1` (`8B-2`)
- **Local Upstream PR Bundles (`upstream-prep/`, STRICTLY LOCAL — zero pushes/PRs):**
  - `01_gdn_nom1_coopmat1`, `02_mmid_small_n_selector`, `03_mmid_act_epilogue`, `04_hc_fused_q8_1` (all clean unified diffs, verified `git apply --check rc=0` on both `a5377922` and `origin/master` `6a72ead81`, 0 Vulkan file overlaps).

### Certified Phase 8 (`opt7-rc1`) Baseline Table vs Phase 9 (`opt8`) Targets

| Metric | Phase 8 Stock (`opt7-rc1`) | **Phase 8 `BF16NoIQ1S` (`opt7-rc1`)** | Phase 9 Target (`opt8`) |
|---|---:|---:|---:|
| `llama-bench d=0 pp512 / pp1024 / pp2048` | **`2,442.7 / 3,037.2 / 3,064.5`** | `2,361.9 / 2,949.4 / 2,965.9` | **`BF16 >= 3,020+`**, stock **`>= 3,120+`** (**9B**) |
| `llama-bench d=0 tg128` | `120.40` | `119.13` | **`>= 123–126 t/s`** (**9A**) |
| `llama-bench d=8192 pp1024 / pp2048 / tg128` | `2,800.8 / 2,748.2 / 114.99` | `2,726.1 / 2,676.7 / 114.30` | `>= 2,850 pp / >= 117 tg` |
| **`canon5` warm MTP** (`dmax=2`, `-np 1`) | `157.95` (`acc 0.6590`) | **`159.60` (`acc 0.6782`)** | **`>= 165–170+ t/s`** (**9A**) |
| `code_edit_spec` (`min=12, max=28`) | `419.65 t/s` | `380.68 t/s` | `>= 425 / 385 t/s` |
| `2×64K (80 ms, 32)` `conc_16k / conc_32k` ITL p99 | **`79.8 / 78.4 ms`** | **`81.9 / 81.3 ms`** | **`< 80 ms`** (**9B-2**) |
| `2×64K (80 ms, 32)` `dual_32k` wall | **`26.014 s`** | **`26.676 s`** | `< 26.5 s` BF16 / `< 26.0 s` stock |
| `stock_q10` / `promoted_qwen4_q10` | `10/10` | **`10/10`** | `10/10` |
| `promoted_step1b_16k` / `spb40` | — | **`153.19 t/s`** / **`40/40`** (`trunc=0`) | `>= 155` / `40/40` |
| `Qualify10 @ 1024` / `@ 4096 diag` | — | `7/10` (`t07,t09 PASS`, `t01 FAIL 378`) | parity or better |
| **Gate 1** VRAM & swap (5 required configs) | `28,189 / 28,748 / 30,732 MiB` | `30,565 / 31,124 MiB`, **`0.0` swap** | `< 32,300 MiB`, `0.0` swap |
| **Gate 2** Full `test-backend-ops -b Vulkan1` | **`28,239/28,239 PASS`, `rc=0`, 0 fails** | **`8/8` toggles PASS** | PASS + new toggles |
| **Gate 4** 60-min soak (`BF16NoIQ1S 2×64K`) | — | **`3,605 s`, `2,387` req, `0` err, `-0.074%` drift, `31,595.4 MiB`** | `0` err, `|drift| < 0.5%` |

---

## 2. Hard Invariants

1. **NEVER modify:** `builds/mistral5-nano-opt7-rc1/`, `builds/mistral5-nano-opt6-rc1/`, `builds/mistral5-nano-opt5-rc1/`, `/home/<user>/.config/llama-swap/config.yaml`, `config.yaml.bak-pre-opt7-rc1`, `config.yaml.bak-pre-opt6-rc1`, `fleet-inference.service`, `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/`, `mxfp4/`, `qwen4-35b-a3b/`, `BF16NoIQ1S`, `MXFP4Edge6`, `Qwen4_35B_A3B Optimization/`, `DISIRI_MODEL_OPTIMIZATION/`, `runs/phase0..8/`, `harness/phase1_hard_quality_gate.py`, or OS drivers.
2. **NO external upstream pushes or PRs:** Never push to `ggml-org/llama.cpp` or open any GitHub PR or Draft PR.
3. **GPU & build hygiene:** Always `export PATH="$PWD/.venv/bin:$PATH"` before `cmake --build build-vk`; verify `/sys/class/drm/card1/device/mem_info_vram_used < 524288000` before every GPU run; bind test servers to `127.0.0.1:18080`; pass `--device Vulkan1`; keep peak VRAM `< 32,300 MiB` and `0.0 MiB` swap delta; use `pkill -x llama-server` (never `pgrep -f`/`pkill -f`); never commit `bin_base/`, `builds/`, GGUFs, or bulky `.log` files; delete `/tmp/phase9_*`.

---

## 3. Track Details & Profiling Anchors (from Phase 8 `decode_verify_budget.json`)

### Track 9A — `pp3` Verify & Decode Optimization
- **Why this is #1:** Phase 8 proved external MTP draft overhead is only **`0.428 ms/round`** (`2.9%` of a `14.59 ms` round). **`97%` of `canon5` wall time is target `pp3` verify (`14.16 ms`).**
- **Key `pp3` / `tg16` hotspots:**
  - `lm_head` (`output.weight` `q5_K m=262144 k=3072`): **`0.901 ms`** (`8.2%` of `tg16`) and **`0.894 ms`** (`5.5%` of `pp3` — note in `llama-bench -p 3`, `n=1` because only the last logit is computed; check live `canon5` MTP verify where all `n=3` logits ARE computed!). Unlike 512-expert MoE, `output.weight` is dense, so all verify tokens share 100% of weight reads.
  - `pp3` MoE: `MMID_IQ_W32_RELU_SQR iq2_xxs` (`2.12 ms`), `MOE_DOWN_SUM iq2_s` (`1.64 ms`), `iq2_xs` (`0.85 ms`), `iq2_xxs` down (`0.52 ms`) — ~`5.1 ms` total.
  - `tg16` GDN glue: `RMS_NORM+SCALE` (`64×`, `0.341 ms`), `CPY` (`32×`, `0.188 ms`), `RMS_NORM+RESHAPE+MUL` (`32×`, `0.169 ms`), `MUL_MAT+ADD+SOFTPLUS+MUL` (`32×`, `0.169 ms`) — ~`0.87 ms` across `160` tiny launches.
  - `pp3` sync barriers: `8A-3` reduced `pp1` `553 → 521 (-32)` and `tg16` `493 → 462 (-31)`, but `pp3` stayed at `443 → 443 (0)`. Top transitions: `GET_ROWS → CPY` (`64×`), `SCALE → PAD` (`32×`), `MUL → PAD` (`32×`), `MUL → RMS_NORM` (`32×`).
- **Required kill switches:** Gate every new kernel/fusion behind `GGML_VK_DISABLE_*=1` and test bit-exact parity (`6/6` or `5/5`) + `test-backend-ops` + warm ABBA `llama-bench` & `canon5`.

### Track 9B — Prefill `BM=64` MoE `down_proj` & `mc=32` `FUSED_QKV_CONCAT`
- **Key `pp1024` hotspots (`BF16NoIQ1S`, `343.8 ms`):**
  - `MUL_MAT_ID` MoE is `162.7 ms` (`47.3%`) at `18–25 TFLOP/s` (vs `68 TFLOP/s` dense `q5_K`). `down_proj` (`m=768, k=4096`) is `~77 ms`: `BM=128` yields only `6` M-tiles/expert. Try **`BM=64, BN=32, BK=32`** (`LDS <= 32 KB`, preserving independent scalar L1/K-cache loads + `vec4(unpack8)`) gated by `GGML_VK_DISABLE_MMID_DOWN_BM64=1`.
  - `FUSED_QKV_CONCAT`: at `n_tok=32` (`8C-1` winning chunk), `64×` unfused `CONCAT` cost `0.928 ms`. Test lowering `7A-1` `min_tok` `64 → 32` gated by `GGML_VK_DISABLE_QKV_CONCAT_32=1`.
  - Unfused `HC_WRITE_MIX` (`19×`, `2.43 ms`) & `HC_READ_RMS_NORM` (`21×`, `1.11 ms`) at `pp1024`.

### Track 9C — Strictly Local Driver Check & Upstream Rebase Dry-Run
- Inspect `vulkaninfo` for `VK_EXT_cooperative_matrix_maintenance1` on `gfx1201`.
- Fetch `origin/master` read-only and dry-run rebasing `mistral5-nano-opt7` (46 commits) on a scratch branch/worktree (do NOT touch `mistral5-nano-opt7` or `mistral5-nano-opt8` unless explicitly beneficial and re-certified).

### Track 9D — Certification, Export, Tag `mistral5-nano-opt8-rc1`, Report & Push
- Same 4 Gates as Phase 8 (`Gate 1` VRAM/swap, `Gate 2` full `test-backend-ops -b Vulkan1` + ALL Phase 7/8/9 kill switches, `Gate 3` full certified suite, `Gate 4` 60-min guarded soak on `BF16NoIQ1S 2×64K`), `git am --3way` exact tree SHA verification, `handoff/PHASE9_REPORT.md` (with proposed UNAPPLIED `llama-swap` diff), `runs/phase9/MANIFEST.json`, clean logs/temp dirs, commit & push `origin main` + tag `mistral5-nano-opt8-rc1`, verify R9700 idle `< 500 MiB`.

---

## 4. Reverted / Failed Approaches (Do Not Retry)

- **Phase 4 `4A`:** `GDP_GDN_R3` live MTP replay unlock (`dmax=2 -0.25%`, `dmax=3 -0.76%`, `0/5` parity).
- **Phase 5 `5B-1`:** `mul_mmq_cm1` INT8 WMMA for `IQ2_*/IQ1_S` (`+0.43%/+0.50% pp`, `0/5` parity drift).
- **Phase 5 `5B-3a`:** `concat_i128 uvec4` (neutral, HBM bandwidth bound).
- **Phase 5 `5B-3b`:** branchless `packed16 IQ2_*` in `mul_mm_funcs.glsl` (`-1.5%` VGPR pressure).
- **Phase 5 `5D`:** `BF16→MXFP4→IQ2_S/IQ2_XS` double-quant (`PPL 3.0497 → 3.2788/3.3033`).
- **Phase 6 `6B-1`:** `BM=32` (`32×16`) and `BN=16` (`64×16`/`128×16`) `MUL_MAT_ID` tiles.
- **Phase 6 `6B-3`:** `nom1_v16_w64` (`61.24 ms`) and `nom1_v32_w32` (Wave32 failed ops, empty outputs).
- **Phase 6 `6C-1a`:** `rows=2/4` on stock `mul_mat_vec_q*_q8_1` and `DMMV_WG_SIZE_LARGE` (`tg128 ~113.4`).
- **Phase 6 `6C-1b`:** `matvec_midbatch_q8_1 q4_K/q5_K/q6_K n=1..4` (`96` vs `48` VGPRs, broke fusion).
- **Phase 7 `7A-2`:** `candI`/`candJ`/`candK` grafts on `BF16NoIQ1S` (lowered MTP `acc_rate` `0.6782 → 0.6474–0.6624`; `candK > 32,000 MiB`).
- **Phase 7 `7C-2`:** `BK=64` `MUL_MAT_ID` coopmat1 (`LDS > 32 KB` on RDNA4 Wave32 `128×32`, regressed `+10.1% / +14.2%`).
- **Phase 7 `7B-3`:** MTP `dmax=3` (`149.05–149.44 t/s`, `acc 0.5423` vs `dmax=2` `159.15 t/s`, `acc 0.6782`) and coding-calibrated `DVM3` (`-0.02%`).
- **Phase 8 `8A-2a`:** Batch-shared `mmid_iq_w32` for `n=2..4` (`pp2 -3.86%/-4.00%`, `pp3 -7.85%/-7.65%`, `canon5 d2 -3.08%/-3.03%`, VGPR bloat across 512 mostly-unique experts).
- **Phase 8 `8B-1`:** `BK=32` quad-shared `subgroupShuffle` + `f16vec4` `IQ*` fast unpack (`pp1024 -18.31%` stock / `-16.62%` BF16).
- **Phase 8 `8B-1b`:** Subgroup `controlBarrier` in `mul_mm.comp` store epilogue (`pp1024 -10.74%/-9.43%`, `pp2048 -11.32%/-9.78%`).
