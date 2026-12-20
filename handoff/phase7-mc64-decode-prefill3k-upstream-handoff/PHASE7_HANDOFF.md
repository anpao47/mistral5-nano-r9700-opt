# Phase 7 Handoff — `mistral5-nano-opt6` (Tracks `7A → 7B → 7C → 7D → 7E`)

This handoff continues the Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) optimization campaign on **DISIRI** (`AMD Radeon AI PRO R9700`, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`) from the certified, live-deployed **`mistral5-nano-opt5-rc1`** baseline (`4aceaf6`).

1. **Track 7A — Interactive `mc=64` QKV Fusion & Quality Polish (`< 95 ms` ITL p99, `20/20` Step 1B + `40/40` spb40):** Lower `ggml_vk_can_fuse_qkv_concat` gate `128 → 64` + surgical BF16 slice upgrade using `BF16NoIQ1S`'s `1.15 GiB` VRAM headroom.
2. **Track 7B — Decode Breakthrough (`158 → 168–172+ t/s`):** Cut dispatch/barrier overhead (fuse/skip `quantize_q8_1`, same-type multi-projection decode matvec keeping `GDP_QKV_CONV_SILU` `32/32` intact) + re-ablate MTP `dmax=3` and coding-tuned `DVM3` on `BF16NoIQ1S` (`acc 0.678`).
3. **Track 7C — Prefill Push (`2,884 → 3,050–3,200+ pp`):** Eliminate `6B-2`'s `~7 ms` `copyBuffer` + `K=64` double-buffered / LUT-cached `IQ2_*` coopmat1 `MUL_MAT_ID`.
4. **Track 7D — Local Upstream `llama.cpp` PR Prep Package (`upstream-prep/`):** Self-contained, clean upstream-ready patch series for `6B-3` (`NO_M1` chunked coopmat1 GDN prefill, #1 PR candidate) and `6B-1` (`MUL_MAT_ID` tokens/expert narrow-N tile, #2) — **strictly local, NO upstream push, NO PR/Draft PR!**
5. **Track 7E — Certification (Gates 1–4 incl. 60-min Soak), Patch Export + `git am` Verify, Tag `mistral5-nano-opt6-rc1`, Report & Push**

---

## 1. Starting Baseline (`mistral5-nano-opt5-rc1`, Live on `llama-swap`)

- **Host:** `DISIRI` (`ssh -o BatchMode=yes disiri '...'`)
- **Outer repo:** `/home/<user>/Projects/mistral5-nano-r9700-opt` (`origin` `git@github.com:anpao47/mistral5-nano-r9700-opt.git`, `main` @ `4aceaf6`, tag `mistral5-nano-opt5-rc1`)
- **`llama.cpp`:** `/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp` branch `mistral5-nano-opt5` @ `6115b5d22` (**34 patches** off `a5377922fc65d365f423e58a6999dbbfddbda2bd`, exact tree SHA **`b83c814a5fc842e489fa7dae5d7934e1f4395f85`**) — create local branch **`mistral5-nano-opt6`** off `6115b5d22`.
- **Frozen live `llama-swap` binaries (DO NOT MODIFY):** `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt5-rc1/bin/` (`llama-server` + `lib*.so*`).
- **Live `llama-swap` entries (cut over from `opt5-rc1`, backup at `/home/<user>/.config/llama-swap/config.yaml.bak-pre-opt5-rc1`):**
  - `mistral5-nano-coder` (`2×64K -b 1024 -ub 1024`, `--prefill-itl-min-chunk 64`, `--spec-mtp-lookup-min 12 --spec-mtp-lookup-max 28`, `BF16NoIQ1S`).
  - `mistral5-nano-256k` (`1×256K -b 1024 -ub 1024`, stock `UD-IQ2_XXS`).
- **Models on disk:**
  - Promoted default: `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf` (`27.243 GiB`, `0 IQ1_S`)
  - Stock (read-only): `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`24.922 GiB`)
  - Phase 5 rollback anchor (keep untouched!): `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4Edge6.gguf` (`27.946 GiB`)
  - Raw MXFP4 donor (read-only): `/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`49.70 GiB`)
  - External MTP (read-only): `/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.3 GiB`)
  - `DVM3`: `/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin`

### Certified Phase 6 (`opt5-rc1`) Baseline Table

| Metric | Phase 5 `MXFP4Edge6` | Phase 6 Stock (`opt5`) | **Phase 6 `BF16NoIQ1S` (`opt5`)** | Phase 7 Target (`opt6`) |
|---|---:|---:|---:|---:|
| `llama-bench d=0 pp512 / pp1024 / pp2048` | `2,015 / 2,479 / 2,491` | **`2,349 / 2,877 / 2,884`** | `2,274 / 2,791 / 2,794` | **`>= 3,050–3,200+ pp` stock** (**7C**) |
| `llama-bench d=0 tg128` | `116.02` | `117.08` | `116.18` | `>= 122–125 t/s` (**7B**) |
| `llama-bench d=8192 pp1024 / pp2048 / tg128` | `2,333 / 2,298 / 111.4` | `2,667 / 2,615 / 112.0` | `2,596 / 2,549 / 111.2` | `>= 2,850 pp / >= 115 tg` |
| `canon5` warm MTP (`dmax=2`, `-np 1`) | `150.81 t/s` | `156.45 t/s` (`acc 0.659`) | **`157.80 t/s` (`acc 0.678`)** | **`>= 168–172+ t/s`** (**7B**) |
| `code_edit_spec` (`min=12, max=28`) | `297.62 t/s` | **`398.77 t/s`** | `366.10 t/s` | `>= 400+ t/s` |
| `2×64K` `conc_16k / conc_32k` ITL p99 (`mc=64`) | `173.0 / 172.0 ms` | **`100.7 / 100.3 ms`** | **`104.8 / 104.0 ms`** | **`< 95 ms`** (**7A**) |
| `2×64K` `dual_32k` wall (`mc=64`) | `28.88 s` | **`26.70 s`** | `27.29 s` | `< 25.5 s` |
| `hermes_cache` cold 5.6K / warm | `3,526 ms` | `3,288 / 103 ms` | `3,315 / 105 ms` | `< 3,100 ms / ~100 ms` |
| `Step 1B 16K` (`rb8192`, `temp=0`, `seed=42`) | `18/20 @ 151.09` | — | **`20/20 @ 151.95`** (`0` trunc) | **hold `20/20`** (**7A**) |
| `spb40` (`rb8192`, `conc=2`, `temp=0.6`) | `40/40` | — | `39/40` (`Python_32`, `0` trunc) | **`40/40`** (**7A**) |
| `qwen4_qualify10` | `10/10` | `10/10 @ 156.51` | `10/10 @ 158.88` | hold `10/10` |
| `Qualify10` (`-np 1`, `rb8192`) | `9/10` (`t07@1024`) | — | `9/10 @ 4096` (`7/10 @ 1024`) | `>= 9/10` |
| Held-out PPL (`25×512` disjoint) | `5.6893 +/- 0.1788` | — | **`5.6578 +/- 0.1780`** | **`< 5.65`** (**7A**) |
| `2×64K -b 1024` Peak VRAM (`0.0` swap) | `31,984 MiB` (`32,316` opt5) | `28,746.4 MiB` | **`31,122.5 MiB`** (`31,323` spb) | **`< 32,300 MiB`** |
| 60-min Soak | `2,440 req / 0 err / +0.143%` | — | **`2,360 req / 0 err / +0.007%`** | `0 err / |drift| < 0.5%` |

---

## 2. Hard Invariants & Do-Not-Retry List

1. **NEVER modify:** `builds/mistral5-nano-opt5-rc1/` (live serving binaries!), `ud-iq2-xxs/`, `mxfp4/`, `qwen4-35b-a3b/`, `BF16NoIQ1S` (keep as Phase 6 rollback anchor until Phase 7 promotes a winner!), `MXFP4Edge6`, `fleet-inference.service`, `/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/Projects/Qwen4_35B_A3B Optimization/`, `/home/<user>/Projects/DISIRI_MODEL_OPTIMIZATION/`, `runs/phase0..6/`, `harness/phase1_hard_quality_gate.py`, or OS drivers/kernel/firmware. Write Track 7A custom quants strictly to `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/`.
2. **NEVER push** to external upstream `llama.cpp` remotes. **NEVER open** a GitHub PR or Draft PR (`ggml-org/llama.cpp` 1-PR limit includes drafts!). Track 7D is **local preparation only**.
3. **GPU hygiene:** Bind test servers to `127.0.0.1:18080`, verify `/sys/class/drm/card1/device/mem_info_vram_used < 524288000` before every GPU run, pass `--device Vulkan1`, `export PATH="$PWD/.venv/bin:$PATH"` before `cmake --build build-vk`, keep peak VRAM `< 32,300 MiB` and `0.0 MiB` swap delta, use `pkill -x llama-server` (never `pgrep -f`/`pkill -f`), and never commit `bin_base/`, `builds/`, GGUFs, or bulky `.log` files.
4. **Do NOT retry reverted/failed approaches:**
   - Phase 4 `4A`: `GDP_GDN_R3` live MTP replay unlock (`dmax=2 -0.25%`, `dmax=3 -0.76%`, `0/5` parity).
   - Phase 5 `5B-1`: INT8 `mul_mmq_cm1` IQ2/IQ1 (`+0.43–0.50%`, `0/5` parity drift).
   - Phase 5 `5B-3a`: `concat_i128` uvec4 (neutral).
   - Phase 5 `5B-3b`: branchless `packed16` IQ2 in `mul_mm_funcs.glsl` (`-1.5%` VGPR pressure).
   - Phase 5 `5D`: `BF16 → MXFP4 → IQ2_S/XS` double-quant (`PPL 3.0497 → 3.2788/3.3033`).
   - Phase 6 `6B-1`: `BM=32` (`32×16`) and `BN=16` (`64×16`/`128×16`) `MUL_MAT_ID` tiles.
   - Phase 6 `6B-3`: `nom1_v16_w64` (`61.24 ms`) and `nom1_v32_w32` (Wave32 failed `test-backend-ops`, empty outputs).
   - Phase 6 `6C-1a`: `rows=2/4` on stock `mul_mat_vec_q*_q8_1` and `DMMV_WG_SIZE_LARGE` (`tg128 ~113.4`).
   - Phase 6 `6C-1b`: `matvec_midbatch_q8_1` `q4_K/q5_K/q6_K` `n=1..4` (`96` vs `48` VGPRs, broke epilogue fusion, regressed `tg128/pp2/pp3`).
   - Phase 6 `6C` note: `GGML_VK_MMVQ_MODE=-1/0/1` are all within noise. Stock LM head already hits **`619.0 GB/s`** (`96.7%` of R9700 `640 GB/s` peak).

---

## 3. Track 7A — Interactive `mc=64` QKV Fusion & Quality Polish

1. **`7A-1` — Lower `ggml_vk_can_fuse_qkv_concat` Gate `128 → 64`:**
   - Now that `--prefill-itl-min-chunk 64` is live, lowering `ggml_vk_can_fuse_qkv_concat`'s minimum token gate from `128 → 64` unlocks `5C-3` / `6B-2` fused prefill QKV+conv+SiLU during concurrent `mc=64` prefill chunks.
   - Gate behind `GGML_VK_DISABLE_QKV_CONCAT_64=1` (or extend existing toggle cleanly).
   - **Verify:** `pp64` warm ABBA vs Phase 6 baseline (`705.43 +/- 82.53 t/s` in `runs/phase6/track6b/bench_base_pp64.json`), `test-backend-ops -b Vulkan1 -o MUL_MAT,SSM_CONV,CONCAT`, `5/5` greedy parity, and `bench_concurrent_itl.py` (`mc=64`, target **`conc_16k / conc_32k` ITL p99 `< 95 ms`** and higher `s1_pp`).
2. **`7A-2` — Surgical BF16 Quality Polish Using `1.15 GiB` VRAM Headroom:**
   - `BF16NoIQ1S` (`27.243 GiB`) scored **`20/20` Step 1B 16K** and `39/40` `spb40` (`Python_32` repeatable miss), with **`~1,150 MiB` free** under `32,300 MiB` (`31,150.5 MiB` soak peak).
   - Reuse `scripts/phase6_hf_range_graft.py` (HTTP `Range`, never download full 35–38 GiB files!) to test 2–3 tight surgical upgrades on top of `BF16NoIQ1S` (staying `<= 28.05 GiB` / `< 32,000 MiB` `2×64K` VRAM):
     - **Candidate I (`BF16NoIQ1S-EdgeIQ3S1`):** `BF16NoIQ1S` + `blk.8` `IQ2_XXS → IQ3_S` (`+264 MiB`, est `~27.50 GiB`, `~31,410 MiB`).
     - **Candidate J (`BF16NoIQ1S-EdgeIQ3S2`):** `BF16NoIQ1S` + `blk.8,9` `IQ2_XXS → IQ3_S` (`+528 MiB`, est `~27.76 GiB`, `~31,670 MiB`).
     - **Candidate K (`BF16NoIQ1S-MX8` or `UD-IQ3_XXS` `blk.5,8` `MXFP4`):** Optional if `I/J` leave speed/quality headroom (`+420 MiB` each; check exact VRAM `< 32,300 MiB`).
   - **Verify:** Disjoint `25×512` held-out PPL vs `BF16NoIQ1S` (`< 5.6578`), `canon5 >= 156 t/s`, **`Step 1B 16K = 20/20`**, **`spb40 = 40/40`** (`0` trunc), `qwen4_qualify10 = 10/10`, `Qualify10 >= 9/10` (`4096`-tok), `2×64K` VRAM `< 32,300 MiB`, `0.0` swap. Keep `BF16NoIQ1S` if none strictly beats it on **both** `Step 1B` and `spb40` without regressing speed.

---

## 4. Track 7B — Decode Breakthrough (`158 → 168–172+ t/s`)

Track 6C established that single-op `MUL_MAT_VEC` is already near R9700's physical bandwidth ceiling (`619 / 640 GB/s` on LM head), and small dense projections (`q4_K/q5_K/q6_K`, `3072×3072/4096/4608`, `3072×1536`) are **dispatch/barrier latency-bound** (`4–10 us`/op). Target **fewer launches/barriers** and **higher accepted tokens/verify pass**:

1. **`7B-1` — Fuse / Skip `quantize_q8_1` + Sync Barriers (`GGML_VK_DISABLE_FUSED_Q8_1=1`):**
   - Profile `quantize_q8_1` + barrier count and time in `n=1,2,3` decode (`GGML_VK_PERF_LOGGER=1` + `GGML_VK_SYNC_LOGGER=1`).
   - Fuse `quantize_q8_1` into the preceding `RMS_NORM` / `MUL` / `SILU` epilogue (or eliminate redundant `quantize_q8_1` when `src1` is already quantized/shared across consumers like `q/k/v`!). Target: save `~40–90` dispatches/barriers (`~0.4–0.7 ms/step`).
2. **`7B-2` — Same-Type Multi-Projection Decode Matvec (`GGML_VK_DISABLE_DECODE_MULTI_PROJ=1`):**
   - Keep **`GDP_QKV_CONV_SILU` `32/32` intact** (Phase 5 `5C-3` proved colliding with it breaks parity!).
   - Fuse independent same-quant projections sharing `src1` (e.g., `q5_K` `wq + wv`, `q8_0` `a + b` / `z`, or `q5_K` `gate/up` where unfused) into single dispatches reading `src1` once via `vk_multi_mat_vec` row-offset routing. Keep stock `48`-VGPR inner loop untouched so zero occupancy regression!
3. **`7B-3` — Re-Ablate MTP `dmax=3` & Coding-Tuned `DVM3` on `BF16NoIQ1S`:**
   - `BF16NoIQ1S` raised MTP draft acceptance rate from `0.637` (`MXFP4Edge6`) → **`0.678`**.
   - Re-ablate `--spec-draft-n-max 2 vs 3` (and `--spec-draft-p-min 0.0 / 0.05 / 0.10`) on `canon5`, `code_edit_spec`, and `qwen4_qualify10`.
   - Optionally evaluate a refreshed coding-weighted `DVM3` profile using `scripts/build_nemochonk_dvm3_coding.py` (keep zero benchmark overlap!).
4. **Acceptance Gate (Track 7B):** Every kept change must pass `test-backend-ops -b Vulkan1` on affected ops, `5/5` greedy parity (or `|ΔPPL| < 0.01`), warm ABBA net-positive on `canon5` / `tg128` / `pp2` / `pp3` with zero `pp1024/pp2048` regression.

---

## 5. Track 7C — Prefill Push Beyond `3,000+ pp` (`2,884 → 3,050–3,200+ pp`)

1. **`7C-1` — Eliminate `6B-2`'s `~7 ms` `copyBuffer` (`GGML_VK_DISABLE_PREFILL_CONV_NOCOPY=1`):**
   - `6B-2` staged `GDP_PREFILL_CONV_SILU` output into the dead `conv_input` buffer and issued `copyBuffer` (`~7 ms` across 32 layers) because `ggml_gallocr` aliased `qkv_in` with `mixed_dst`.
   - Fix via safe buffer non-aliasing (e.g., graph/alloc lifetime tweak or reading `qkv_in` strictly into registers/LDS before overwriting or redirecting `mixed_dst`'s downstream consumers to `conv_input`!). Target: save `~5–7 ms` (`+1.5–2.2%` `pp1024/pp2048`).
2. **`7C-2` — `MUL_MAT_ID` `K=64` Double-Buffered / LUT-Cached `IQ2_*` Coopmat1 (`GGML_VK_DISABLE_MMID_K64=1`):**
   - `MUL_MAT_ID` is still **`~150 ms` (~42% of prefill)** even after `6B-1`'s `-20.5%` cut.
   - Explore `K=64` double-buffered staging (keeping LDS `<= 65,536 B`), pre-packed grid LUT in LDS/const, or `IQ2_S`/`IQ2_XS` unroll tuning inside the winning Wave32 `128×32` `4sg (64×16)` tile. (Remember: do NOT retry `BM=32`, `BN=16`, or INT8 `mul_mmq_cm1`.)
   - **Acceptance Gate (Track 7C):** Warm ABBA net-positive on `pp512/pp1024/pp2048` (target **`>= 3,050 pp`** stock), zero `tg128`/`canon5` regression, `MUL_MAT_ID` / `SSM_CONV` `test-backend-ops` PASS, `5/5` parity (or `|ΔPPL| < 0.005`).

---

## 6. Track 7D — Local Upstream `llama.cpp` PR Prep Package (`upstream-prep/`)

**STRICTLY LOCAL — DO NOT push to `ggml-org/llama.cpp` or open any PR or Draft PR!**
1. Under `/home/<user>/Projects/mistral5-nano-r9700-opt/upstream-prep/`, prepare two clean, minimal, standalone patch bundles rebased cleanly against upstream `a5377922fc65d365f423e58a6999dbbfddbda2bd`:
   - **`01_gdn_nom1_coopmat1/` (`6B-3` — #1 recommended PR candidate):** `NO_M1` LDS-staged Wave64 chunked BF16 coopmat1 `GATED_DELTA_NET` prefill (`1.79×` faster on RADV without `VK_EXT_cooperative_matrix_maintenance1`). Include clean diff, `test-backend-ops -o GATED_DELTA_NET` `105/105` evidence, PPL `Δ=-0.0022`, and a draft PR description Markdown.
   - **`02_mmid_small_n_selector/` (`6B-1` — #2 candidate):** `MUL_MAT_ID` tokens/expert tile selector fix + Wave32 `128×32×32` narrow-N tile (`+7–14% pp`, `1,780/1,780` PASS, `5/5` exact parity). Include clean diff and draft PR description Markdown.
2. Verify each standalone patch applies cleanly with `git apply --check` against `a5377922fc65d365f423e58a6999dbbfddbda2bd`.

---

## 7. Track 7E — Certification, Patch Export, Report, Tag & Cleanup

1. **Gate 1 (`runs/phase7/track7e/gate1_vram.json`):** `1×64K`, `2×64K -b 1024`, `1×256K` VRAM `< 32,300 MiB` & `0.0 MiB` swap (keep stock for `1×256K`).
2. **Gate 2 (`runs/phase7/track7e/gate2_ops.json`):** Full `test-backend-ops test -b Vulkan1` (only known upstream `MUL_MAT_ID_SHARED(q4_K,n=1,skip=0,bf16)` flake allowed) + toggle checks for every new kept `GGML_VK_DISABLE_*` flag.
3. **Gate 3 (`runs/phase7/track7e/`):** Full certified suite on promoted quant & stock (`llama-bench -r 5` `d=0/8192`, `canon5`, `code_edit_spec`, `hermes_cache`, `bench_concurrent_itl.py` `mc=64/128`, `qwen4_qualify10`, `Step 1B 16K`, `spb40`, `Qualify10` @ `1024` & `4096`).
4. **Gate 4 (`runs/phase7/track7e/gate4_soak.json`):** 60-min (`3600 s`) guarded soak on promoted `2×64K` (`0` err, `|drift| < 0.5%`, `< 32,300 MiB`, `0.0` swap, idle `< 500 MiB` after).
5. **Patch Export & Replay:** Export `patches/0001..00XX-*.patch` off `a5377922fc65d365f423e58a6999dbbfddbda2bd..mistral5-nano-opt6`, replay with `git am --3way` in a clean temp worktree, verify exact `HEAD^{tree}` match (`patch_replay_verify.json`), remove temp worktree.
6. **Report, Manifest, Cleanup, Tag & Push:** Write `handoff/PHASE7_REPORT.md` (with proposed unapplied `llama-swap` config diff — do NOT touch live `config.yaml`!) + `runs/phase7/MANIFEST.json`, remove bulky `.log` files and `/tmp/phase7_*`, confirm R9700 idle (`< 500 MiB`, no stray test `llama-server`), commit & push `origin main` + annotated tag `mistral5-nano-opt6-rc1`.
