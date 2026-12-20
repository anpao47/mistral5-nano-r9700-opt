# Phase 5 Handoff — Prefill Speedup, Concurrent ITL / Non-Thinking UX, Decode Glue Fusion, and Selective Higher-Bit Quant

**Target Campaign**: `mistral5-nano-opt4` (Tracks **`5A → 5B → 5C → 5D → 5E`**)
**Starting Baseline**: **`mistral5-nano-opt2-rc1`** (outer repo `main` @ `abdae79`, tag `mistral5-nano-opt2-rc1`, `llama.cpp` branch `mistral5-nano-opt2` @ `510856e28`, **24 patches** off upstream `a5377922fc65d365f423e58a6999dbbfddbda2bd`)
**Primary Model (Regime B, 100% VRAM `Vulkan1`)**: `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`24.904 GiB`) + external MTP `/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.3 GiB`) + `LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin`
**MXFP4 Source Model (READ-ONLY for Track 5D)**: `/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`49.70 GiB`: `56` `MXFP4` MoE tensors `44.625 GiB`, `394` `Q8_0` dense tensors `4.900 GiB`)
**Comparison Model (Read-Only Reference)**: `qwen4-35b-a3b-coder` (`opt19-rc1`, `/home/<user>/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt19-rc1/bin/llama-server`)
**Key Rule on GitHub PRs**: **DO NOT open any GitHub PR or GitHub Draft PR** (`ggml-org/llama.cpp` enforces a 1-PR-at-a-time limit that counts drafts!). Local PR #1 draft (`01-vulkan-parallel-argmax-f32.patch`) already lives in `patches/upstream_candidates/PR_DRAFT_01.md`.

---

## 1. Certified Starting Baseline (`mistral5-nano-opt2-rc1` @ `abdae79` / `510856e28`)

### Phase 4 `2×64K` Head-to-Head Summary

| Metric | `mistral5-nano 2×64K` (`b1024`) | `qwen4-35b-a3b-coder opt19-rc1` (`t1` / `v22_t3`) | Gap / Target |
|---|---:|---:|---|
| **Peak VRAM (`2×64K`)** | **`28,793.8 MiB`** (`3,506 MiB` free) | `26,754` (`t1`) / `28,292` (`v22_t3`) MiB | Spend up to `+2.7 GiB` in **5D** |
| **Peak Host RSS / Swap Δ** | **`2.28–4.52 GiB` / `0.0 MiB`** | `21.52–21.56 GiB` / `77.7–443.0 MiB` | Keep `0.0 MiB` swap |
| **`idle_32k` prefill / decode** | `1,893.6 pp` / `94.15 tg` (`p99 64.6 ms`) | **`4,204.9 pp` / `183.6 tg`** (`p99 15.7 ms`) | **5B** targets **`>= 2,400 pp`** |
| **`concurrent_16k` s0 `tg` / p99 / stalls`>200ms`** | `71.52 t/s` / `215.9 ms` / **`30`** | **`162.81 t/s` / `115.8 ms` / `0`** | **5A-1** targets **`< 120 ms` / `0` stalls** |
| **`concurrent_32k` s0 `tg` / p99 / stalls`>200ms`** | `72.25 t/s` / `216.6 ms` / **`30`** | **`147.67 t/s` / `116.0 ms` / `0`** | **5A-1** targets **`< 120 ms` / `0` stalls** |
| **`dual_32k` wall** | `32.515 s` (`b512`: `37.215 s`) | **`18.371 s`** | **5B** lowers significantly |
| **`structured_planning_bugfix_40`** (`rb8192`, `conc=2`, `temp=0.6`) | **`40/40 (100%)`** (`192.83 s`, `0` trunc) | `37/40` (`t1`) / `39/40` (`v22_t3`, `266.0 s`) | Hold `40/40` |
| **`Step 1B 16K`** (`rb8192`, `temp=0`, `seed=42`) | **`17/20 (85%)`** (`0` trunc, `150.61 t/s`) | `11/20` (`t1`, `8` trunc) / `13/20` (`v22_t3`, `5` trunc) | **5D** targets **`18–19/20`** |
| **`qwen4_qualify10`** | **`10/10`** (`155.58 mean / 147.82 agg`, `24.85 s`) | `10/10` (`221.19 mean / 203.99 agg`, `14.66 s`) | Hold `10/10`, lift `tg` |
| **`hermes_cache`** (`cold` / `warm` / `sys_mut` / `aux`) | `4,476` / `118.5` / `336.8 ms` / PASS (`15,127`) | `2,064` / `52.4` / `251.4 ms` / PASS (`16,732`) | **5B** halves `cold` ms |
| **`code_edit_spec`** (`lookup_max`) | `216.5 t/s` (`max=14`, 5/6 empty due to thinking) | **`622.11 t/s`** (`max=22`) | **5A-2 + 5A-3** target **`400–500+ t/s`** |
| **`canon5` warm MTP (`dmax=2`, `-np 1`)** | **`150.51 t/s`** (`opt2-rc1`) | — | **5C** targets `+5–8%` |

### Certified `510856e28` Serialized `p=2` Decode Hotspots (`12,449.3 us`, `runs/phase3/track3c/3c1u_prof_ON.log`)

- **Compute/Bandwidth Core (~61%):** `MMID_IQ_W32_RELU_SQR iq2_xxs` `1,029.3 us` (8.3%), `MUL_MAT_VEC q4_K 9216×3072` `948.1 us` (7.6%), `q5_K 262144×3072` LM-head `891.8 us` (7.2%), `q5_K 3072×4096` `700.6 us` (5.6%), `q5_K 4608×3072` `588.8 us` (4.7%), `MOE_DOWN_SUM iq1_s` `581.6 us` (4.7%), `q5_K 4096×3072` `544.0 us` (4.4%), `MOE_DOWN_SUM iq2_s` `449.8 us` (3.6%), `q5_K 3072×3072` `430.1 us` (3.5%), `MMID_IQ_W32_RELU_SQR iq2_xs` `411.1 us` (3.3%), `MOE_DOWN_SUM iq2_xxs` `256.0 us` (2.1%).
- **Glue / Fusion Targets:** **`CPY`** `438.5 us` (128×, 3.5%), **`GET_ROWS`** `368.8 us` (97×, 3.0%), **`HC_READ_RMS_NORM`** `326.2 us` (101×, 2.6%), **`HC_WRITE_MIX`** `286.1 us` (72×, 2.3%).
- **Note from Phase 4 Track 4A:** `GDP_GDN_R3` (`0020`) was unlocked to `32/32` live replay hits (`105/105` ops), but warm ABBA was net negative (`dmax=2`: `-0.25%`, `dmax=3`: `-0.76%`, `0/5` greedy parity from FP32 reduction order drift) and cleanly reverted. **Do NOT retry `GDP_GDN_R3` in Phase 5.**

---

## 2. Environment & Hard Invariants

1. **Target host:** Local host `GYLF` has **no R9700 GPU and no models**. **ALL commands run on `DISIRI`** via `ssh -o BatchMode=yes disiri '...'`.
2. **Outer repo:** `/home/<user>/Projects/mistral5-nano-r9700-opt` (`origin` `git@github.com:anpao47/mistral5-nano-r9700-opt.git`).
3. **`llama.cpp` repo:** `/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp` (base `a5377922fc65d365f423e58a6999dbbfddbda2bd`, `opt2` branch `mistral5-nano-opt2` @ `510856e28`). Create local branch **`mistral5-nano-opt4`** off `510856e28`.
4. **Build rule:** Always `export PATH="$PWD/.venv/bin:$PATH"` before `cmake --build build-vk`.
5. **GPU safety:** Bind test servers to `127.0.0.1:18080`, verify `/sys/class/drm/card1/device/mem_info_vram_used < 524288000` (`500 MiB`) before every GPU run, pass `--device Vulkan1`, never run concurrent GPU jobs. Avoid self-matching `pgrep -f` / `pkill -f` over SSH (use `ps -eo pid,comm,args | grep "[l]lama-server"` or `pkill -x llama-server`).
6. **Never modify:**
   - Existing GGUF files in `~/Models/mistral5-nano/ud-iq2-xxs/` or `~/Models/mistral5-nano/mxfp4/` or `~/Models/qwen4-35b-a3b/` (write any Track 5D custom quant strictly to a **new** directory `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/`!)
   - `fleet-inference.service` or `/home/<user>/.config/llama-swap/config.yaml`
   - `/home/<user>/Projects/Qwen4_35B_A3B Optimization/` or `/home/<user>/Projects/DISIRI_MODEL_OPTIMIZATION/`
   - `runs/phase0..4/` or `harness/phase1_hard_quality_gate.py`
   - OS drivers, kernel, or firmware
7. **Git safety:** Never push to external upstream `llama.cpp` remotes. **NEVER open a GitHub PR or Draft PR.** Never commit `bin_base/`, model files, or bulky raw `.log` dumps.
8. **Promotion ceilings:** Peak VRAM `< 32,300 MiB`, `0.0 MiB` swap delta, `100%` `test-backend-ops -b Vulkan1` pass on all modified ops, warm ABBA + `GGML_VK_DISABLE_*` toggle for every kept kernel.

---

## 3. Track 5A — Concurrent ITL, `lookup-max`, & Non-Thinking UX (Quick Serving Wins)

These three fixes target the biggest practical UX gaps observed in Phase 4 Track 4B with low risk and small diffs:

### 5A-1: `align128` + `--prefill-itl-min-chunk 128` (Patch `0005` Follow-Up)
- **Root cause:** In `patches/0005-server-add-busy-aware-prefill-ITL-cap-for-concurrent.patch` (`tools/server/server-context.cpp`), chunk rounding uses `cap = (cap / 256) * 256;` and `2×64K` runs with `--prefill-itl-min-chunk 256`. At `1,894 pp`, a 256-token prompt chunk takes `~135–216 ms`, directly causing all **`30` stalls `> 200 ms`** (`p99 = 215.9 ms`) in `bench_concurrent_itl.py`.
- **Change:** Change rounding to `(cap / 128) * 128` (while keeping `min_chunk >= 64` validation in `common/arg.cpp`), and benchmark `--prefill-itl-min-chunk 128` (and `192` if useful) with `--prefill-itl-target-ms 100` on `2×64K -b 1024 -ub 1024`.
- **Target:** Concurrent `16K`/`32K` ITL p99 **`216 ms → < 120 ms`**, **`0` stalls `> 200 ms`**, `<= +5%` `dual_32k` wall.

### 5A-2: Widen `--spec-mtp-lookup-max` `3..15 → 3..24` (Patch `0015` Follow-Up)
- **Root cause:** `patches/0015-speculative-port-strict-prompt-lookup-fast-path-and-.patch` rejects values `> 15` (`if (value < 3 || value > 15)` in `common/arg.cpp`; update `common/speculative.cpp` doc/bounds if any, and confirm `rs_seq` sizing `n_rs = max(n_rs, mtp_lookup_max)` works cleanly).
- **Change:** Widen allowed range to `3..24` so `--spec-mtp-lookup-max 22` works identically to Qwen4 `opt19-rc1`. Verify VRAM impact on `2×64K -b 1024` (still well under `32,300 MiB`).

### 5A-3: Fix `enable_thinking: false` Fast-Path for NemoChonk
- **Root cause (proven in Phase 4):** NemoChonk's GGUF Jinja chat template (`len=10,060`) uses **`reasoning_effort`** (`['low', 'high', 'max']`, default `'high'`, line `131`) and completely ignores `chat_template_kwargs.enable_thinking = false`! As a result, `bench_code_edit_spec.py` (5/6 cases) and `bench_concurrent_itl.py` needle checks burned their tight `max_tokens` budgets inside `reasoning_content` and returned empty `content`.
- **Change (do NOT modify the GGUF!):**
  - Inspect how `tools/server/server-chat.cpp` / `server-task.cpp` handles `chat_template_kwargs.enable_thinking == false` and `reasoning_effort`.
  - Test passing `reasoning_effort: "low"` and/or automatically setting `reasoning_budget = 0` when a client sends `enable_thinking: false` (via a server flag or clean template override file in `profiles/nemochonk_chat_template_nothink.jinja` if needed — prefer checking `reasoning_effort: "low"` + `reasoning_budget: 0` first!).
  - Re-run `bench_code_edit_spec.py` (`off` vs `lookup_max=14` vs `lookup_max=22`, **all 6/6 non-empty + SHA-256 bit-exact!**) and `bench_concurrent_itl.py` (**`4/4` needle checks PASS!**).

---

## 4. Track 5B — Prefill Kernel Optimization (`1,894 → ~2,400+ pp`)

Prefill is the single largest remaining speed gap vs Qwen4 (`1,894` vs `4,205 pp`).

1. **Profile `pp1024` and `pp2048` on `UD-IQ2_XXS` (`Vulkan1`):**
   - Run `GGML_VK_PERF_LOGGER=1` with `llama-bench -p 1024 -n 0 -b 1024 -ub 1024 -r 3` and `llama-bench -p 2048 -n 0 -b 1024 -ub 1024 -r 3` (record exact top 20 prefill kernels in `runs/phase5/track5b/pp_profile.txt`).
   - Identify exact time share of `MUL_MAT_ID` (`iq2_xxs`, `iq2_xs`, `iq2_s`, `iq1_s`), `MUL_MAT` (`q4_K`, `q5_K`, `q6_K`, `q8_0`), `FLASH_ATTN_EXT`, and `GATED_DELTA_NET` prefill.
2. **Optimize Top `IQ2_XXS` / `IQ2_XS` / `IQ2_S` / `IQ1_S` Prefill Shaders:**
   - Files: `llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/{mul_mm_funcs.glsl,mul_mm.comp,mul_mmq.comp,mul_mmq_cm1.comp,mul_mmq_cm1_funcs.glsl,mul_mmq_funcs.glsl,dequant_iq*.comp}`.
   - Cross-reference read-only Qwen4 patch `/home/<user>/Projects/Qwen4_35B_A3B Optimization/patches/upstream_candidates/04-vulkan-iq3s-iq3xxs-load-vec-a8.patch` (`LOAD_VEC_A=8` packed 16-bit loads + branchless sign decoding, which gave Qwen4 `+6.4%` prefill on `gfx1201`).
   - Gate behind `GGML_VK_DISABLE_IQ2_PREFILL_OPT=1`.
   - Also check `mul_mmq_cm1` tile/subgroup selection & `mul_mm_id` workgroup tiling for NemoChonk's `n_expert=512, m=4096/768, k=768/4096`.
3. **Acceptance Gate:**
   - `test-backend-ops -b Vulkan1 -o MUL_MAT` and `-o MUL_MAT_ID` → **100% PASS** (excluding only known upstream `MUL_MAT_ID_SHARED(q4_K,n=1,skip=0,bf16)` flake if reproduced).
   - Warm ABBA (`A1_OFF / B1_ON / B2_ON / A2_OFF`) on `llama-bench` `p512 / p1024 / p2048` (`-b 1024 -ub 1024`), `bench_concurrent_itl.py` (`idle_32k pp` & `dual_32k` wall), and `hermes_cache` (`cold_5.6k ms`).
   - Verify zero decode regression (`tg128`, `canon5` warm MTP) and exact greedy parity.

---

## 5. Track 5C — Remaining Decode Glue, QKV Fusion & Coding `DVM3`

From the `12,449.3 us` serialized `p=2` decode step (`510856e28`), target the cleanest remaining non-roof overhead strictly behind `GGML_VK_DISABLE_*` toggles:

1. **`5C-1` — Chain/Fuse `HC_WRITE_MIX` (`286 us`, 72×) → `HC_READ_RMS_NORM` (`326 us`, 101×) = `612 us` (`4.9%`):**
   - Inspect `ggml-vulkan.cpp:{9540..9610, 10310..10355, 18099..18105}`, `hc_write_mix.comp`, and `hc_read_rms_norm_1024.comp`.
   - Where `HC_WRITE_MIX` feeds directly into the next sub-block's `HC_READ_RMS_NORM` (`n_embd=3072`, 3 streams), fuse into one kernel keeping the mixed residual in registers/LDS (no intermediate global round-trip, removes ~64 dispatches/step). Toggle: `GGML_VK_DISABLE_HC_CHAIN=1`.
2. **`5C-2` — Audit & Trim `CPY` (`438 us`, 128×) + `GET_ROWS` (`369 us`, 97×) = `807 us` (`6.5%`):**
   - Log exact tensor names/shapes of the 128 `CPY` and 97 `GET_ROWS` dispatches in a single `p=2` verify step (`runs/phase5/track5c/cpy_getrows_audit.txt`).
   - Eliminate or fuse any redundant state copies / uncoalesced gathers (especially recurrent/GDP/indexer bookkeeping).
3. **`5C-3` — Fused Dense QKV Projection (`q5_K 3072` `430 us` + `q4_K 9216` `948 us` + `q5_K 4608` `589 us` = `1,967 us`, `15.8%`):**
   - Share `attn_norm` activation loads/quantization (`q8_1`) across the 3 projections on all 32 GDP layers, eliminating 64 dispatches + duplicate activation quant overhead (`~150–250 us` target). Toggle: `GGML_VK_DISABLE_FUSED_QKV=1`.
4. **`5C-4` — Coding-Calibrated `DVM3` + Optional Quantized MTP Sidecar Ablation:**
   - Re-profile `DVM3` tier hit rates (32K / 64K / 128K / full-262K fallback) on `Step 1B` + `spb40` coding traces; rebuild `profiles/draft_vocab_nemochonk_dvm3_coding.bin` via `scripts/build_nemochonk_dvm3.py` if tier-1/2 hit rate improves meaningfully.
   - *(Optional)* Test quantizing a **copy** of `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` into `custom-ud-iq2-plus/` (e.g., `Q4_K`/`IQ4_XS`/`Q2_K` draft experts) to save `~1–1.5 GiB` VRAM and speed up draft steps — keep ONLY if acceptance rate holds and `canon5` improves!
5. **Acceptance Gate (per sub-track):** `test-backend-ops` 100% PASS on touched ops, `5/5` exact greedy parity (or documented tiny tolerance if FMA/reduction order changes with **zero** accuracy loss), warm ABBA net positive on `canon5` (`dmax=2`) and `Qualify10`. Revert any neutral/regressing sub-track cleanly.

---

## 6. Track 5D — Higher-Bit Selective Quant Using `3.5 GiB` Unused VRAM Headroom

**Why this is exciting:** At `2×64K -b 1024`, `UD-IQ2_XXS` (`24.904 GiB`) peaks at `28,793.8 MiB` — leaving **`3,506 MiB` (`3.42 GiB`) of unused VRAM** below the `32,300 MiB` ceiling. Yet `UD-IQ2_XXS` still contains **13 `IQ1_S` (`1.56 bpw`) `ffn_down_exps` tensors** (`3.809 GiB`) and **5 `IQ2_XXS` `ffn_down_exps` tensors** (`1.93 GiB`) — the highest-sensitivity layers for coding precision!

### Exact Measured `UD-IQ2_XXS` MoE Map (`24.904 GiB` total)
- **`IQ1_S` `ffn_down_exps` (13 tensors, `300.0 MiB` each = `3.809 GiB`):** blocks **`3, 4, 7, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37`**
- **`IQ2_XXS` `ffn_down_exps` (5 tensors, `396.0 MiB` each = `1.93 GiB`):** blocks **`8, 9, 10, 12, 13`**
- **`IQ2_XXS` `ffn_up_exps` (20 tensors, `396.0 MiB` each = `7.73 GiB`):** blocks `4, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37`
- **Already high-precision (keep untouched!):** `Q5_K` dense/output (`1.582 GiB`), `Q4_K` dense/embd (`1.015 GiB`), `Q6_K` (`0.237 GiB`), `Q8_0` (`0.156 GiB`), `IQ2_S` `ffn_down_exps` (9 tensors, `4.324 GiB`), `IQ2_XS` (`9` tensors, `3.902 GiB`).
- **Source weights on disk (READ-ONLY):** `/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`49.70 GiB`: `56` `MXFP4` MoE tensors `44.625 GiB`, `394` `Q8_0` dense `4.900 GiB`, `518` `F32` `0.174 GiB`).

### Surgical Hybrid Quantization Procedure (ZERO modification to existing GGUFs!)
1. Output directory: **`/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/`**. Check free disk space first (`df -h ~`, need `>= 60 GiB` free if holding two candidates).
2. Build `llama-quantize` and `llama-imatrix` (`export PATH="$PWD/.venv/bin:$PATH" && cmake --build build-vk -j --target llama-quantize llama-imatrix`).
3. **Importance Matrix (`imatrix`):**
   - Generate a coding + general calibration corpus (~200–400 chunks covering Python/C++/JSON/tool-calls/math) and compute `imatrix` against **`NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`** (check if `llama-imatrix` fits on GPU+CPU or CPU-only within DISIRI's `59.2 GiB` RAM — keep `swap` safe; check `unsloth` official BF16/GGUF `imatrix` availability only if local computation is too slow, never overwrite existing files).
4. **Surgical Tensor Grafting (Python `gguf` writer or `llama-quantize --tensor-type` + graft):**
   - Preserve Unsloth's original `UD-IQ2_XXS` tensors byte-for-byte everywhere EXCEPT the targeted `ffn_down_exps` tensors, which are re-quantized from the **`MXFP4`** source using our `imatrix` (avoid double-quantizing `IQ1_S → IQ2_S`!).
   - **Candidate A (`UD-IQ2_XXS-NoIQ1S.gguf`, `~27.34 GiB`, `+2.44 GiB`):**
     - All **13 `IQ1_S` `ffn_down_exps`** (`3, 4, 7, 25, 27..30, 32..34, 36, 37`) upgraded **`MXFP4 → IQ2_S`** (`300 → 492 MiB`, `+192 MiB`/tensor = **`+2,496 MiB`** total).
     - Estimated `2×64K -b 1024` peak VRAM: **`~31,290 MiB`** (`~1,010 MiB` headroom below `32,300 MiB`).
   - **Candidate B (`UD-IQ2_XS-DownPlus.gguf`, `~27.58 GiB`, `+2.68 GiB`):**
     - Candidate A's 13 `IQ2_S` upgrades **plus** all **5 `IQ2_XXS` `ffn_down_exps`** (`8, 9, 10, 12, 13`) upgraded **`MXFP4 → IQ2_XS`** (`396 → 444 MiB`, `+48 MiB`/tensor = **`+240 MiB`** extra).
     - Eliminates **100% of `IQ1_S` AND `IQ2_XXS` in `ffn_down_exps`**. Estimated `2×64K -b 1024` peak VRAM: **`~31,530 MiB`** (`~770 MiB` headroom).
   - *(Note: `MOE_DOWN_SUM` in patch `0012` already accelerates `IQ2_S` and `IQ2_XS` natively! Also verify `test-backend-ops` and `MTP` sidecar compatibility with the grafted GGUF.)*
   - *(Alternative if `MXFP4 → IQ2_S` hits slightly lower quality than Unsloth's BF16-derived `IQ1_S`: test upgrading `ffn_down_exps` to `IQ2_XXS` first or check exact KLD/perplexity vs stock `UD-IQ2_XXS` before running `Step 1B 16K`!)*
5. **Acceptance Gate (Track 5D):**
   - Measure **perplexity / KLD** vs stock `UD-IQ2_XXS` on a coding+general held-out text slice (must improve cleanly over `UD-IQ2_XXS`!).
   - **`Step 1B 16K`** (`rb8192`, `temp=0`, `seed=42`): target **`>= 18/20`** (`0` trunc, vs `17/20` baseline).
   - **`structured_planning_bugfix_40`** (`rb8192`, `conc=2`, `temp=0.6`): must hold **`40/40`** (`0` trunc).
   - **`Qualify10`** + **`canon5` warm MTP** + **`2×64K -b 1024`** (`bench_concurrent_itl.py`): peak VRAM **`< 32,300 MiB`**, swap delta **`0.0 MiB`**, acceptable speed delta (`<= -4%` decode for a real quality win, ideally neutral/faster due to fewer `IQ1_S` fallbacks or better accept rate!).

---

## 7. Track 5E — Certification, Patch Export, Report, Tag & Cleanup

1. If any `llama.cpp` code changes (`5A–5C`) are kept:
   - Run **Gate 1** (`1×64K`, `2×64K -b 1024`, `1×256K` VRAM `< 32,300 MiB` + `0.0 MiB` swap delta).
   - Run **Gate 2** (full `test-backend-ops -b Vulkan1` + toggle parity).
   - Run **Gate 3** (`llama-bench r=5` `d=0` & `d=8192`, `canon5` warm MTP, `Qualify10`, `Step 1B 16K`, `bench_concurrent_itl.py`, `bench_code_edit_spec.py`, `bench_structured_planning_bugfix.py`).
   - Run **Gate 4** (60-min guarded soak with `0` errors, `< 0.5%` drift, `0.0 MiB` swap delta).
   - Re-export `patches/0001..00XX*.patch` off `a5377922fc65d365f423e58a6999dbbfddbda2bd` and verify sequential `git am` replay yields a byte-identical tree SHA.
   - Create and push annotated tag **`mistral5-nano-opt4-rc1`**.
2. Write **`handoff/PHASE5_REPORT.md`** (with updated **unapplied** `llama-swap` config diff) and **`runs/phase5/MANIFEST.json`**.
3. Commit & push `origin main` (clean bulky `.log` files first; never commit `bin_base/` or GGUFs).
4. Confirm `card1` VRAM `< 500 MiB`, no stray `llama-server` processes, and all hard invariants untouched.
