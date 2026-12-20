# Phase 6 Handoff — `mistral5-nano-opt5` (Tracks `6A → 6B → 6C → 6D → 6E`)

**Objective:** Close the remaining prefill, decode, concurrent-ITL, and quality gaps on **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)** on **DISIRI**'s AMD Radeon AI PRO R9700 (`Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`) by executing:
1. **Track 6A — Sub-120 ms Concurrent ITL (`align64` + `min-chunk 64`) & Prompt-Lookup Tuning**
2. **Track 6B — Prefill Kernel Optimization (`2,491 → ~2,900–3,100+ pp`):** Small-N `MUL_MAT_ID` (`BN=16/32`), prefill `SSM_CONV` direct prefix read (`-32× CONCAT`), and `GATED_DELTA_NET` 64-CU saturation
3. **Track 6C — Decode Bandwidth Optimization (`156 → ~165+ t/s` Stock):** Wave32 zero-spill `q4_K`/`q5_K`/`q6_K` `n=1..4` `MUL_MAT_VEC` + optional fused decode QKV matvec
4. **Track 6D — BF16-Sourced Unsloth `UD-Q2_K_XL` Surgical Grafting (`Step 1B 18/20 → 19/20`, 0 `IQ1_S`, `< 32,300 MiB` VRAM)** via selective HTTP `Range` fetch (~6.3–9.0 GiB instead of 35.69 GiB!)
5. **Track 6E — Certification (Gates 1–4 incl. 60-min Soak), Patch Export + `git am` Verify, Tag `mistral5-nano-opt5-rc1`, Report & Push**

**Key Rule on GitHub PRs:** **DO NOT open any GitHub PR or GitHub Draft PR** (`ggml-org/llama.cpp` enforces a 1-PR-at-a-time limit that counts drafts).

---

## 1. Certified Starting Baseline (`mistral5-nano-opt4-rc1` @ `53f2b58` / `88eab3060`)

| Metric | Phase 4 `opt2-rc1` (stock) | Phase 5 `opt4-rc1` (stock) | Phase 5 `opt4-rc1` (`MXFP4Edge6`) | `qwen4-35b-a3b` (`opt19-rc1` ref) | Phase 6 Target |
|---|---:|---:|---:|---:|---|
| **`llama-bench` `pp1024` / `pp2048`** (`d=0`, `-b 1024`) | `~2,290 pp` | **`2,482.29 / 2,487.83`** | **`2,478.73 / 2,491.38`** | — | **`>= 2,900–3,100 pp`** (**6B**) |
| **`llama-bench` `tg128`** (`d=0`) | `~113.5 t/s` | **`117.04 t/s`** | **`116.02 t/s`** | — | **`>= 123–126 t/s`** (**6C**) |
| **`llama-bench` `d=8192` `pp1024` / `pp2048` / `tg128`** | — | `2,321.33 / 2,285.28 / 112.00` | `2,332.63 / 2,297.65 / 111.39` | — | No regression |
| **`canon5` warm MTP** (`dmax=2`, `-np 1`) | `150.51 t/s` | **`155.56–156.08 t/s`** | `150.81 t/s` | — | **`>= 163–165 t/s` stock / `~160+` upgraded** (**6C**) |
| **`Step 1B 16K`** (`rb8192`, `temp=0`, `seed=42`) | `17/20 @ 150.61` | — | **`18/20 @ 151.09`** (`0` trunc) | `11/20` (`t1`) / `13/20` (`v22_t3`) | **`19/20`** (**6D**) |
| **`spb40`** (`rb8192`, `conc=2`, `temp=0.6`) | `40/40` (`192.83 s`) | — | **`40/40`** (`200.85 s`, `0` trunc) | `37/40` / `39/40` | Hold **`40/40`** |
| **`qwen4_qualify10`** | `10/10 @ 155.58` | **`10/10 @ 156.85`** (`23.37 s`) | **`10/10 @ 156.32`** (`23.66 s`) | `10/10 @ 221.19` | Hold **`10/10`** |
| **`Qualify10`** (`rb8192`, `temp=0`) | `9/10 @ 164.11` | — | **`9/10 @ 159.22 t/s`** | — | Hold **`>= 9/10`** |
| **Held-out PPL** (`25×512`) | `3.0497 +/- 0.0825` | `3.0497 +/- 0.0825` | **`3.0158 +/- 0.0815`** | — | **`< 3.00`** (**6D**) |
| **`2×64K` `idle_32k` `pp` / `tg` / `p99`** | `1,893.6 / 94.15 / 64.6 ms` | `1,999.7 / 129.62 / 17.95 ms` | `2,021.1 / 135.81 / 16.80 ms` | `4,204.9 / 183.6 / 15.7 ms` | **`>= 2,400 pp`** (**6B**) |
| **`2×64K` `conc_16k` / `conc_32k` ITL p99** | `215.9 / 216.6 ms` (`30` stalls) | `175.2 / 175.3 ms` | `173.0 / 172.0 ms` | `115.8 / 116.0 ms` (`0` stalls) | **`< 120 ms` (`0` stalls `>200ms`)** (**6A**) |
| **`2×64K` `dual_32k` wall** | `32.515 s` | `28.722 s` | `28.884 s` | `18.371 s` | **`< 24 s`** (**6B**, note **6A** tradeoff) |
| **`code_edit_spec`** (`lookup_max=22`, `nothink`) | `216.5 t/s` (`5/6` empty) | **`319.16 t/s`** (`6/6` valid) | **`297.62 t/s`** (`6/6` valid) | `622.11 t/s` | **`>= 350+ t/s`** (**6A**) |
| **`hermes_cache` `cold_5.6k` / `warm` / `aux`** | `4,476 / 118.5 ms` | `3,576.2 / 105.2 ms` (`15,127`) | `3,526.5 / 102.6 ms` (`15,127`) | `2,064 / 52.4 ms` | **`< 3,000 ms` cold** (**6B**) |
| **Peak VRAM (`2×64K -b 1024`) / Swap Δ** | `28,793.8 MiB / 0.0` | `28,701.2–28,899.8 MiB / 0.0` | `31,798.1–31,983.6 MiB / 0.0` | `26,754–28,292 MiB / 78–443` | **`< 32,300 MiB / 0.0`** |
| **Gate 4 60-min Soak** | — | — | `2,440` req, `0` err, `+0.143%` drift, `31,827.5 MiB`, `0.0` swap | — | `0` err, `< 0.5%` drift, `0.0` swap |

### Measured Phase 5 Kernel Profiles
- **Prefill (`pp2048_ub2`, `~400–420 ms` total, `runs/phase5/track5b/pp_profile_5b.txt` + `5C-3`):**
  - `MUL_MAT_ID` (`IQ2_*`/`IQ1_S`, `n_expert=512, n_used=10, batch=1024`, ~20 tok/expert): **`172.2 ms` (~43%)** → **Track 6B-1**
  - `GATED_DELTA_NET` (chunked coopmat `gated_delta_net_cm_v32`, `48` WGs on `64` CUs): **`49.3 ms` (~12.3%)** → **Track 6B-3**
  - `FUSED_QKV_CONCAT` (dense `q4_K`/`q5_K`/`q6_K`): **`47.2 ms`/ubatch** (already 68–79 TFLOPS)
  - `SCALE+TANH+SCALE+RELU+SQR`: **`16.73 ms`** (down from `35.64 ms` via `5B-2`)
  - Remaining `CONCAT` (`32×`, `build_conv_state`): **`13.7 ms` (~3.4%)** → **Track 6B-2**
- **Steady-state `p=2` MTP Decode (`runs/phase5/track5c/5c2_mtp_profile.txt`):**
  - Dense `MUL_MAT_VEC` `q4_K`/`q5_K`/`q6_K` (`n=2..3`, excl. LM head): **`~4.6 ms` (~39%)** at ~50–55% of R9700's `640 GB/s` → **Track 6C**
  - `MUL_MAT_VEC q5_K 262144×3072` LM head: **`897.6 us`** (when full vocab fallback fires)
  - `CPY` (`128×`): `419.24 us`, `GET_ROWS` (`97×`): `428.96 us` (recurrent state/rollback owned by `build_rs`/`build_conv_state_store`, audited in `5C-2`)
  - `GATED_DELTA_NET` (`32×`): `402.96 us`; `GDP_QKV_CONV_SILU` (`32×`): `186.64 us`
  - `HC_WRITE_MIX_READ*`: `212.28 us` fused (`52/72` on `p=2`, `72/72` on `p=1`) + `166.6 us` fallback

---

## 2. Environment, Hard Invariants & Reverted Approaches

### Environment
- **Target host:** **DISIRI** (`ssh -o BatchMode=yes disiri '...'`; `GYLF` has no R9700 GPU or models).
- **Outer repo:** `/home/<user>/Projects/mistral5-nano-r9700-opt` (`origin` `git@github.com:anpao47/mistral5-nano-r9700-opt.git`, `main` @ `53f2b58`, tag `mistral5-nano-opt4-rc1`).
- **`llama.cpp` repo:** `/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp` (upstream base `a5377922fc65d365f423e58a6999dbbfddbda2bd`, branch `mistral5-nano-opt4` @ `88eab3060`, **30 patches**, tree SHA `c6b1deced73f91aec87151ec78b2759709ade629`). Create local branch **`mistral5-nano-opt5`** off `88eab3060`.
- **Build command:** Always `cd /home/<user>/Projects/mistral5-nano-r9700-opt && export PATH="$PWD/.venv/bin:$PATH" && cmake --build build-vk -j --target <targets>`.
- **Disk & RAM:** `~153 GiB` free on `/`, `59.2 GiB` RAM, R9700 `32,624 MiB` GDDR6 (`32,300 MiB` hard VRAM ceiling).
- **Models on disk (READ-ONLY except `custom-ud-iq2-plus/`):**
  - Stock `UD-IQ2_XXS`: `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`24.922 GiB`)
  - Raw `MXFP4` source: `/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`49.70 GiB`)
  - Phase 5 promoted `MXFP4Edge6`: `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4Edge6.gguf` (`27.946 GiB`)
  - External MTP: `/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.3 GiB`)
  - Default DVM3: `/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin`

### Hard Invariants
1. **NEVER modify:** existing GGUFs (`ud-iq2-xxs/`, `mxfp4/`, `qwen4-35b-a3b/`), `fleet-inference.service`, `/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/Projects/Qwen4_35B_A3B Optimization/`, `/home/<user>/Projects/DISIRI_MODEL_OPTIMIZATION/`, **`runs/phase0..5/`**, `harness/phase1_hard_quality_gate.py`, or OS drivers/kernel/firmware. Write ALL Track 6D custom quants strictly to `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/`.
2. **NEVER push** to external upstream `llama.cpp` remotes. **NEVER open** a GitHub PR or Draft PR.
3. Bind test servers to `127.0.0.1:18080`, verify `/sys/class/drm/card1/device/mem_info_vram_used < 524288000` before every GPU run, pass `--device Vulkan1`, never run concurrent GPU jobs, avoid self-matching `pgrep -f`/`pkill -f` over SSH (use `pkill -x llama-server`), keep peak VRAM `< 32,300 MiB` and `0.0 MiB` swap delta, and never commit `bin_base/`, GGUFs, or bulky `.log` files.
4. Keep `MXFP4Edge6` untouched as the Phase 5 rollback anchor until a Track 6D candidate beats it on every gate!

### Reverted Approaches — Do NOT Retry
1. **Phase 4 `4A` (`GDP_GDN_R3` replay unlock):** 32/32 fired, 105/105 ops, net negative (`dmax=2 -0.25%`, `dmax=3 -0.76%`), `0/5` greedy parity.
2. **Phase 5 `5B-1` (`mul_mmq_cm1` INT8 WMMA for `IQ2_*`/`IQ1_S`):** only `+0.43%/+0.50%` net pp, `0/5` parity drift (FP16 → INT8 `Q8_1`).
3. **Phase 5 `5B-3a` (`concat_i128` `uvec4`):** neutral (`CONCAT` is HBM bandwidth bound at ~640 GB/s).
4. **Phase 5 `5B-3b` (branchless `packed16` `IQ2_*` in `mul_mm_funcs.glsl`):** regressed `-1.5%` from VGPR pressure in `mul_mm.comp`.
5. **Phase 5 `5D` (`BF16 → MXFP4 → IQ2_S/IQ2_XS` double-quantization):** regressed held-out PPL (`3.0497 → 3.2788 / 3.3033`) due to double-quant + sparse 64-chunk imatrix noise. (Track 6D uses **true BF16-sourced** Unsloth `UD-Q2_K_XL` tensors directly!)

---

## 3. Track 6A — Sub-120 ms Concurrent ITL (`align64`) & Prompt-Lookup Tuning

1. **Sub-120 ms Concurrent ITL (`tools/server/server-context.cpp`, patch `0005`/`0025`):**
   - Change busy-aware ITL cap rounding from `(cap / 128) * 128` → `(cap / 64) * 64` and lower EWMA update floors (`n_prompt_in_view >= 32`, `n_prompt_queued >= 64`).
   - Run `bench_concurrent_itl.py` (`2×64K -b 1024`) comparing `--prefill-itl-min-chunk 64`, `96`, and `128` on stock `UD-IQ2_XXS` (and winner check on `MXFP4Edge6`).
   - Record exact `conc_16k/32k ITL p99`, `stalls > 200ms`, `s0_tg`, `s1_pp`, and `dual_32k` wall tradeoff (`runs/phase6/track6a/itl_chunk_ablation.json`).
   - **Target:** `conc_16k/32k ITL p99 < 120 ms` and `0` stalls `> 200ms` at `min-chunk 64` (keep `align64` in code so operators can choose `64` for interactive latency or `128` for peak `dual_32k` throughput!). Note: `5C-3` `FUSED_QKV_CONCAT` is gated at `x->ne[1] >= 128`; check `pp64` with `5C-3` enabled at `>= 64` vs `>= 128` if `min-chunk 64` is used.
2. **Prompt-Lookup Min/Max Ablation (`common/arg.cpp`, patch `0015`/`0026`):**
   - Widen `--spec-mtp-lookup-max` upper bound from `24 → 32` (verify dynamic `n_rs`/draft buffers stay safe).
   - Ablate `lookup_min` ∈ `{8, 10, 12}` × `lookup_max` ∈ `{22, 28, 32}` on `scripts/phase4_track4b_wrappers.py --suite ces` (`6/6` non-empty, exact edit-case parity). Keep winning defaults in `runs/phase6/track6a/lookup_ablation.json`.

---

## 4. Track 6B — Prefill Kernel Optimization (`2,491 → ~2,900–3,100+ pp`)

1. **`6B-1` — Small-N Coopmat1 `MUL_MAT_ID` Tile (`BN=16` / `BN=32`) (`~172 ms`, 43% of prefill):**
   - Files: `llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/{mul_mm.comp,mul_mm_funcs.glsl}` and `ggml-vulkan.cpp` (pipeline selection & `ggml_vk_mul_mat_id_q_f16`).
   - Diagnosis: With `n_expert=512, n_used=10, batch=1024`, each expert averages only **`~20` tokens** (`~10–30` across routing skew), wasting ~68% of `BN=64` tile compute/LDS/registers on padded columns.
   - Add a dedicated **`BN=16` or `BN=32`** `MUL_MAT_ID` coopmat1 specialization for `IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ1_S`/`MXFP4` (selected when avg/effective tokens per expert is small, e.g., `ne11 * nei0 / ne02 <= 32` — **NOT** `mul_mmq_cm1` INT8! Keep **FP16/FP32 exact accumulation** so parity & PPL stay clean!).
   - Gate behind `GGML_VK_DISABLE_MMID_SMALL_N=1`.
   - Also inspect `ids`/routing padding and workgroup dispatch overhead for `m=4096, k=768` (`up_exps`) and `m=768, k=4096` (`down_exps`).
2. **`6B-2` — Prefill `SSM_CONV` Direct `conv_state` Prefix Read (`-32× CONCAT`, `13.7 ms`):**
   - Files: `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp` and `vulkan-shaders/ssm_conv.comp` (or a small companion shader).
   - `5C-3` removed `64/96` prefill `CONCAT`s (`wq/wk/wv`); the remaining `32` (`13.7 ms` per 1024-tok ubatch = **`~3.4%` prefill**) are `build_conv_state` (`concat(conv_state, qkv, 1)` where `conv_state` is only `d_conv - 1 = 3` rows prepended to `1024` rows of `qkv`!).
   - Fuse `concat(conv_state, qkv, 1) → ssm_conv` on prefill (`n_tokens >= 128`) by reading the 3 prefix rows from `conv_state` when `t < d_conv - 1` and from `qkv` otherwise — **zero** 61 MB copy! Gate behind `GGML_VK_DISABLE_PREFILL_CONV_FUSE=1`.
3. **`6B-3` — `GATED_DELTA_NET` Prefill `64`-CU Saturation (`49.3 ms`, 12.3%):**
   - File: `llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net_cm_v32.comp` (and dispatch in `ggml-vulkan.cpp`).
   - Currently dispatches **`48` WGs on R9700's `64` CUs** (75% occupancy). Check splitting `V` (`S_v=64`) or `S_k=128` heads/sub-blocks across `2×` or `4×` WGs to hit `64`/`96` WGs (100% CU saturation) behind `GGML_VK_DISABLE_GDN_PREFILL_OPT=1`.
4. **Acceptance Gate (Track 6B):**
   - `test-backend-ops -b Vulkan1` targeted ops (`MUL_MAT`, `MUL_MAT_ID`, `SSM_CONV`, `GATED_DELTA_NET`, `CONCAT`) → **100% PASS**.
   - Warm ABBA (`pp512, pp1024, pp2048` with `-b 1024 -ub 1024`, `d=0` & `d=8192`, plus `tg128` & `canon5` MTP).
   - Exact `5/5` greedy parity (or `|ΔPPL| < 0.005` on 10×512 eval) and `0` decode regression.
   - Live `2×64K -b 1024`: `idle_32k pp`, `dual_32k` wall, `hermes cold_5.6k ms`.

---

## 5. Track 6C — Decode Bandwidth Optimization (`156 → ~165+ t/s` Stock)

1. **`6C-1` — RDNA4 Wave32 Zero-Spill `q4_K` / `q5_K` / `q6_K` `n=1..4` `MUL_MAT_VEC`:**
   - Dense projections in `p=2` MTP verify (`runs/phase5/track5c/5c2_mtp_profile.txt`) spend **`~4.6 ms` (~39% of decode)** at only **~50–55% of `640 GB/s`**:
     - `q4_K m=9216 n=2 k=3072`: `32× = 971.3 us` (`3.73 TFLOPS`)
     - `q5_K m=3072 n=2 k=4096`: `36× = 855.2 us` (`2.12 TFLOPS`)
     - `q5_K m=4608 n=2 k=3072`: `32× = 639.3 us` (`2.83 TFLOPS`)
     - `q5_K m=3072 n=2 k=3072`: `32× = 590.8 us` (`2.04 TFLOPS`)
     - `q5_K m=4096 n=2 k=3072`: `28× = 568.5 us` (`2.48 TFLOPS`, fused epilogue)
     - `q6_K m=3072 n=2 k=1536`: `31× = 506.2 us` (`1.16 TFLOPS`)
     - `q6_K m=1536 n=2 k=3072`: `32× = 462.0 us` (`1.31 TFLOPS`, fused `+SILU`)
   - Cross-reference existing patch `0004` (`matvec_midbatch_*_q8_1`, zero-spill Wave32!) and extend/tune `n=1..4` Wave32 `q4_K`/`q5_K`/`q6_K` matvec kernels (vectorized weight loads, shared `Q8_1` activation reads across `n=2..4`, eliminate VGPR spills, tuned `rows_per_wg` for RDNA4 64 CUs).
   - Gate behind `GGML_VK_DISABLE_MATVEC_W32_QK=1`.
2. **`6C-2` — Optional Fused Single-Dispatch Decode QKV Matvec (`n=1..4`):**
   - Only attempt if `6C-1` leaves clear headroom: fuse `wq` (`q5_K 3072×3072`) + `wk` (`q4_K 9216×3072`) + `wv` (`q5_K 4608×3072`) into one dispatch sharing `x` in VGPRs — **MUST keep `GDP_QKV_CONV_SILU` intact** (Phase 5 `5C-3` proved colliding with `GDP_QKV_CONV_SILU` breaks parity and regresses decode!). Gate behind `GGML_VK_DISABLE_DECODE_FUSED_QKV=1`.
3. **Acceptance Gate (Track 6C):**
   - `test-backend-ops -b Vulkan1 -o MUL_MAT` **100% PASS**.
   - Warm ABBA (`tg128`, `canon5` MTP `dmax=2`, `pp1024`/`pp2048` zero regression).
   - `5/5` parity (or `|ΔPPL| < 0.01` on 10×512 eval) and `qwen4_qualify10 10/10`.

---

## 6. Track 6D — True BF16-Sourced Unsloth `UD-Q2_K_XL` Surgical Grafting (`Step 1B 18/20 → 19/20`)

### Verified Hugging Face Source (Already Audited via HTTP `Range`!)
- **Repo:** `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (same exact Unsloth `imatrix_final.gguf`, `365,568` chunks, quantized directly from **BF16** — zero double-quantization!).
- **Primary donor URL:** `https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf` (`35.69 GiB`, `data_start ~= 19.27 MB`).
- **Secondary donor URL (reference):** `https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf` (`38.56 GiB`).

### Exact Verified `UD-Q2_K_XL` `ffn_down_exps` Map vs Local `UD-IQ2_XXS`

| Local `UD-IQ2_XXS` Type (Blocks) | `UD-Q2_K_XL` Type (Blocks) | Per-Tensor Size Δ |
|---|---|---:|
| `IQ1_S` (`300 MiB`): `[25, 27, 28, 29, 30, 32, 36, 37]` (8 blks) | **`IQ2_S`** (`492 MiB`) | `+192 MiB` × 8 = **`+1,536 MiB`** |
| `IQ1_S` (`300 MiB`): `[7, 33, 34]` (3 blks) | **`IQ2_XS`** (`444 MiB`) | `+144 MiB` × 3 = **`+432 MiB`** |
| `IQ1_S` (`300 MiB`): `[3, 4]` (2 blks) | **`Q2_K`** (`504 MiB`) | `+204 MiB` × 2 = **`+408 MiB`** |
| `IQ2_XXS` (`396 MiB`): `[8, 9, 10, 12, 13]` (5 blks) | **`IQ3_S`** (`660 MiB`) | `+264 MiB` × 5 = **`+1,320 MiB`** |

### Selective HTTP `Range` Download & Streaming Graft (`scripts/phase6_hf_range_graft.py`)
**Do NOT download the full `35.69 GiB` file!** Only `~6.3 GiB` (for Candidate E) or `~8.3 GiB` (for E + 3 `IQ3_S` tensors in Candidate G) is needed:
1. Fetch bytes `0..20,971,519` of `UD-Q2_K_XL.gguf` via HTTP `Range` to parse exact `data_start`, tensor `ttype`, `dims`, `n_bytes`, and `offset` for all target `ffn_down_exps` tensors.
2. Download ONLY the target tensor byte slices via HTTP `Range` into `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/bf16_slices/` (with resume/retry + exact byte-length assertions!).
3. Stream-graft into copies of read-only `UD-IQ2_XXS.gguf` (reusing the verified streaming logic from `scripts/phase5_5d_graft.py` — verify untouched tensors are byte-exact and total tensor count = `1048`!):
   - **Candidate E (`NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf`, `~27.24 GiB`, `+2.32 GiB`, est `~31,150 MiB` `2×64K` VRAM):** All **13 `IQ1_S`** `ffn_down_exps` replaced from `UD-Q2_K_XL` (`8× IQ2_S` + `3× IQ2_XS` + `2× Q2_K`) → **0 `IQ1_S` tensors left**, **`~700 MiB` smaller than `MXFP4Edge6`!**
   - **Candidate F (`NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S-MXFP4Edge2.gguf`, `~27.85 GiB`, est `~31,750 MiB` `2×64K` VRAM):** Candidate E with blocks `3, 4` upgraded from `Q2_K` (`504 MiB`) → raw local `MXFP4` (`816 MiB`, `+312 MiB`×2 = `+624 MiB`). Avoids any `Q2_K` decode overhead if `MOE_DOWN_SUM` (`0012`) lacks a `Q2_K` Wave32 fast path!
   - **Candidate G (`NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16DownPlus.gguf`, `~28.01 GiB`, est `~31,910 MiB` `2×64K` VRAM):** Candidate E + 3 of the 5 `IQ2_XXS` `ffn_down_exps` (`8, 9, 10` → `IQ3_S` from `UD-Q2_K_XL`, `+792 MiB`). *(Or if `MXFP4` blocks `3, 4` beat `Q2_K` and VRAM allows, pick the best combo under `32,300 MiB`!)*
   - *(Note: check `blk.3,4` `Q2_K` performance in `GGML_VK_PERF_LOGGER=1`! Also verify `UD-IQ3_XXS` `blk.5,8` `MXFP4` / `blk.3,4,7` `IQ3_XXS` only if Candidate E–G need more headroom.)*
   - Delete temporary `bf16_slices/` and non-winning candidate GGUFs after screening to keep disk clean.
4. **Acceptance Gate (Track 6D):**
   - **Held-out PPL (`25×512`, `/tmp/phase5d_heldout_eval.txt` or freshly generated disjoint slice):** Must cleanly beat `MXFP4Edge6` (`< 3.0158`).
   - **`canon5` warm MTP (`dmax=2`, `-np 1`):** Neutral or faster than `MXFP4Edge6` (`>= 150.8 t/s`, ideally `~155–160+ t/s` with `6C`).
   - **`Step 1B 16K` (`rb8192`, `temp=0`, `seed=42`):** **`>= 18/20` (target `19/20`)**, `0` trunc.
   - **`spb40` (`rb8192`, `conc=2`, `temp=0.6`):** Must hold **`40/40`**, `0` trunc.
   - **`qwen4_qualify10`:** Must hold **`10/10`**.
   - **`2×64K -b 1024` (`bench_concurrent_itl.py`):** Peak VRAM **`< 32,300 MiB`**, swap delta **`0.0 MiB`**, `4/4` needles PASS.

---

## 7. Track 6E — Certification, Patch Export, Report, Tag & Cleanup

1. **Gate 1:** `1×64K`, `2×64K -b 1024`, `1×256K` VRAM `< 32,300 MiB` & `0.0 MiB` swap delta (keep stock `UD-IQ2_XXS` for `1×256K` if promoted custom quant exceeds `32,300 MiB` at `1×256K`).
2. **Gate 2:** Full `test-backend-ops -b Vulkan1` (only known upstream `MUL_MAT_ID_SHARED(q4_K,n=1,skip=0,bf16)` flake allowed) + toggle checks for every kept `GGML_VK_DISABLE_*` flag.
3. **Gate 3:** `llama-bench -r 5` (`d=0` & `d=8192`, `-b 1024 -ub 1024`), `canon5` warm MTP, `Qualify10`, `Step 1B 16K`, `spb40`, `qwen4_qualify10`, `bench_concurrent_itl.py` (at both `min-chunk 64` and `128`), `code_edit_spec`, `hermes_cache`.
4. **Gate 4:** 60-min (`3600 s`) guarded soak on promoted `2×64K` model (`0` errors, `|drift| < 0.5%`, `< 32,300 MiB` VRAM, `0.0 MiB` swap delta).
5. Re-export `patches/0001..00XX*.patch` off `a5377922fc65d365f423e58a6999dbbfddbda2bd` and verify sequential `git am` replay yields an **exact matching tree SHA** (`runs/phase6/track6e/patch_replay_verify.json`).
6. Write **`handoff/PHASE6_REPORT.md`** (with updated **unapplied** `llama-swap` config diff) and **`runs/phase6/MANIFEST.json`**.
7. Clean bulky `.log` files in `runs/phase6/`, commit & push `origin main`, create & push annotated tag **`mistral5-nano-opt5-rc1`**.
8. Confirm `card1` VRAM `< 500 MiB`, zero stray `llama-server` processes, clean `git status` in both repos, and all hard invariants untouched.
