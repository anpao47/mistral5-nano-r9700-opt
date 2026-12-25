# Phase 17 Handoff — Dense `IQ3_S`/`IQ3_XXS` `MUL_MAT_VEC` (`opt16`) & Paired Hard Coding/Reasoning Eval

**Target host:** DISIRI (`ssh -o BatchMode=yes disiri ...`, `<DISIRI_HOST>`, AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `64 MiB` Infinity Cache; Gate 1 hard ceiling **`< 32,300 MiB`**, per-process `VmSwap == 0.0 MiB`, `card1` idle **`< 500 MiB`**; headless `amdgpu` runpm disabled via `/etc/udev/rules.d/91-disiri-r9700-no-runpm.rules`).
**Local checkout (GYLF):** `/home/<user>/workspace/mistral5-nano-opt` (remote: `anpao47/mistral5-nano-r9700-opt`, private; on DISIRI: `/home/<user>/Projects/mistral5-nano-r9700-opt`).
**Latest certified baseline (staged, ready to promote):** **`mistral5-nano-opt15-rc1`** (`main` tag `mistral5-nano-opt15-rc1` @ `fdda6b7`)
- `llama.cpp` branch: `mistral5-nano-opt15` @ **`e7258b480e3a59ff51a9f3f305d2d97b4c04cf63`** (**64 patches** off upstream `cbe12fcef`, exact tree SHA **`4fbae0b5b8e97d2b591959ac7a9214cba3f27926`**, 25 kill switches, `28,574/28,574` `test-backend-ops -b Vulkan1` PASS, `3/3` backends).
- Frozen binaries: `builds/mistral5-nano-opt15-rc1/bin/` (`28` files; note `build-info.cpp` prints `8e8b4d770` build 170 since `16D-3` compiled immediately before committing `e7258b480`).
- Live `llama-swap` (`fleet-inference.service` @ `http://<DISIRI_HOST>:8000`) is still running **`builds/mistral5-nano-opt14-rc1/bin/`** (`3ef90f100`, 61 patches) until the user approves applying the `PHASE16_REPORT.md` `config.yaml` diff. **Do NOT modify live `config.yaml` without explicit user sign-off.**

### Certified Model Profiles Entering Phase 17
| Alias / Profile | Model File | Context / Mode | PPL (WT-2, 25c) | `canon5` Speed | `llama-bench` `d0/d8192 tg128` | Gate 1 / Peak VRAM | Soak |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`mistral5-nano-max`** *(proposed)* | `/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf` (`30,599.4 MiB` GPU, `1,536.0 MiB` CPU `token_embd`) | `2×64K`, `d=0`, `-b 1024 -ub 1024`, `--load-mode none --cache-ram 0` | **`6.5940 ± 0.2081`** | **`142.67` g / `138.46` s** (`opt15`) | **`133.29 / 127.29 t/s`** | `32,030.5` G1 / `32,199.2` G3 (`0.0` swap) | `2,286` req, `0` err, `32,084.1 MiB`, `-0.014%` drift |
| **`mistral5-nano-coder`** *(live)* | `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf` (`27,446.0 MiB` GPU) | `2×64K`, `d=2` MTP + DVM3, `-b 1024 -ub 1024` | `7.3552 ± 0.2383` | **`195.47` g** (`opt15`, `acc 0.6750`) / `181.20` s (`opt14`) | `124.70 / 119.23 t/s` (`d=0`) | **`31,274.8`** G1 (`opt15`, `-445.4` vs `opt14`) | `2,761` req, `0` err (`opt14`) |
| `mistral5-nano-256k` *(live)* | `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` | `1×256K`, `d=2` MTP + DVM3 | — | `188.15` g (`1×16K`, `opt14`) | `125.76 / 120.02 t/s` (`d=0`) | `30,855.2` G1 (`opt15`) | — |
| `mistral5-nano-vision` *(live)* | `stock UD-IQ2_XXS` + `mmproj/mmproj-F16.gguf` | `1×64K`, `d=0` | — | — | — | `30,135.6` G1 (`opt15`) | — |

### Build Environment on DISIRI (`build-vk` Already Configured)
```bash
cd /home/<user>/Projects/mistral5-nano-r9700-opt
export VULKAN_SDK=/home/<user>/.local/vulkan-sdk/1.4.363.0/x86_64
export PATH="$PWD/.venv/bin:$VULKAN_SDK/bin:$PATH"
export LD_LIBRARY_PATH="$VULKAN_SDK/lib:${LD_LIBRARY_PATH:-}"
# If ever re-configuring build-vk from scratch:
# cmake -B build-vk -S llama.cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON \
#   -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so.1 -DLLAMA_BUILD_TESTS=ON
```
*(Incremental shader + C++ rebuilds take ~35–40s on the 9950X; full clean Release build takes ~1m20s.)*

---

## 1. Track 17A — Dense `IQ3_S` / `IQ3_XXS` `MUL_MAT_VEC` Optimization (`mistral5-nano-opt16`, `0` Extra VRAM)

### Why This Is the #1 Kernel Target
Phase 16 `GGML_VK_PERF_LOGGER=1` (`tg32` on `GSQ-RCO-IQ2_S-WabQ8`, `Total time = 10,835.5 us` before `16D-2/16D-3`) revealed that dense **`IQ3_S` + `IQ3_XXS` `MUL_MAT_VEC`** accounts for **`~2,725 us/step` (~25% of total step time!)** and runs **35–47% slower than `IQ4_XS`** despite reading **20% fewer bytes**:

| Op / Shape (per decode step on `GSQ-RCO-IQ2_S`) | Calls | Avg `us` | Total `us` | Reference `iq4_xs` `us` | Slowdown vs `iq4_xs` |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `MUL_MAT_VEC iq3_s m=9216 n=1 k=3072` | `19` | `43.63` | **`828.88`** | `29.66` | **`+47.1%`** |
| `MUL_MAT+SILU MUL_MAT_VEC iq3_s m=1536 k=3072` | `23` | `13.12` | **`301.84`** | `13.30` | — |
| `MUL_MAT_VEC iq3_s m=4608 n=1 k=3072` | `23` | `13.04` | **`299.88`** | `18.44` | — |
| `MUL_MAT_VEC iq3_s m=3072 n=1 k=3072` | `18` | `16.31` | **`293.60`** | `12.09` | **`+34.9%`** |
| `MUL_MAT+SCALE+TANH+SCALE+RELU+SQR iq3_s m=4096 k=3072` | `15` | `16.79` | **`251.88`** | `17.21` | — |
| `MUL_MAT_VEC iq3_s m=3072 n=1 k=4096` | `15` | `16.16` | **`242.40`** | `20.38` | — |
| `MUL_MAT_VEC iq3_s m=3072 n=1 k=1536` | `12` | `10.40` | **`124.80`** | `11.09` | — |
| **`iq3_s` subtotal** | **`125`** | — | **`~2,343.28`** | — | **~21.6% of step** |
| `MUL_MAT_VEC iq3_xxs m=9216 n=1 k=3072` | `5` | `35.98` | **`179.88`** | `29.66` | `+21.3%` |
| `MUL_MAT+SILU MUL_MAT_VEC iq3_xxs m=1536 k=3072` | `5` | `12.30` | **`61.52`** | — | — |
| `MUL_MAT_VEC iq3_xxs m=3072 n=1 k=3072` | `4` | `14.62` | **`58.48`** | `12.09` | `+20.9%` |
| `MUL_MAT_VEC iq3_xxs m=4608 n=1 k=3072` | `2` | `20.30` | **`40.60`** | `18.44` | `+10.1%` |
| `MUL_MAT_VEC iq3_xxs m=3072 n=1 k=1536` | `3` | `10.19` | **`30.56`** | — | — |
| `MUL_MAT+SCALE+TANH+SCALE+RELU+SQR iq3_xxs m=4096 k=3072` | `1` | `14.88` | **`14.88`** | — | — |
| **`iq3_xxs` subtotal** | **`20`** | — | **`~385.92`** | — | **~3.6% of step** |
| **Combined `IQ3_S` + `IQ3_XXS` dense matvec target** | **`145`** | — | **`~2,729.20`** | — | **~25.2% of step** |

*(Note: verify updated `opt15` baseline timings first via `GGML_VK_PERF_LOGGER=1` on `IQ2_S-TrimR1-WabQ8`, because `TrimR1` changes 3 MoE tensors only and `16D-2/16D-3` already cut `lm_head` and `MOE_DOWN_SUM`.)*

### Verified Root Cause in `llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/`
All plain, `+SILU`, and `+SCALE+TANH+SCALE+RELU+SQR` dispatches route through **`mul_mat_vec_iq3_s.comp`** and **`mul_mat_vec_iq3_xxs.comp`** (which include `mul_mat_vec_base.glsl`):
1. **LDS Copy + Barrier Per Workgroup:** Both shaders call `init_iq_shmem(gl_WorkGroupSize)` unconditionally in `main()`, copying `iq3s_grid[512]` (2 KB) / `iq3xxs_grid[256]` (1 KB) into shared memory and stalling on `barrier()` before reading a single weight byte — even though **`iq_grid[IQ3S_GRID_OFFSET / 4u + ...]`** and **`iq_grid[IQ3XXS_GRID_OFFSET / 4u + ...]`** are already bound and L1-cached via `IQ_GRID_BINDING` (proven in `16D-3` `MOE_DOWN_SUM`, which cut `iq3_s` `-29.4%` and `iq3_xxs` `-33.4%` with zero LDS!).
2. **Low-Efficiency F32 Path:** Both use F32 activations (`TPB = 8`, `NL = 4`, 8 scalar `fma`s per loop) instead of either higher-occupancy Wave32/Wave64 zero-LDS or the **`mul_mat_vecq` (`Q8_1` `dotPacked4x8EXT`)** integer dot-product path (`DATA_A_IQ4_XS` already lives at `mul_mat_vecq_funcs.glsl:501` and hits `29.66 us` on `m=9216`, and `matmul_iq3_s_q8_1` already exists for MMQ!).

### Ordered Sub-Tracks (Branch `mistral5-nano-opt16` off `e7258b480`)

#### 17A-1 — Bit-Exact Zero-LDS L1-Cached `iq_grid` + `TPB`/`NUM_ROWS`/WG Tuning
- Target files: `mul_mat_vec_iq3_s.comp`, `mul_mat_vec_iq3_xxs.comp`, `mul_mat_vec_base.glsl` / `types.glsl` (keep `dequant_*` and `mul_mm` untouched via `#define IQ3_NO_LDS` or a spec constant), `ggml-vulkan.cpp`.
- Replace `iq3s_grid[...]` / `iq3xxs_grid[...]` with `iq_grid[IQ3S_GRID_OFFSET / 4u + ...]` / `iq_grid[IQ3XXS_GRID_OFFSET / 4u + ...]` and skip `init_iq_shmem` + `barrier()`.
- Sweep `TPB` (`8` vs `16` vs `32`) and `NUM_ROWS` (`1, 2, 4`) / WG size on `m=9216, k=3072` and `m=3072, k=3072` on `gfx1201`.
- **Kill switch (26th):** `GGML_VK_DISABLE_IQ3_MATVEC_NOLDS=1` (routes back to unmodified LDS shader/variant).
- **Keep bar:**
  - `test-backend-ops test -b Vulkan1 -o MUL_MAT` PASS ON and OFF (`3,698/3,698`).
  - **`5/5` bit-exact SHA-256 greedy parity** on `canon5` (`IQ2_S-TrimR1-WabQ8`).
  - Warm ABBA (`OFF → ON → ON → OFF`) speedup **`>= +1.5%`** on `canon5 d0` or `llama-bench d0_tg128` (`>= -150 us/step`).

#### 17A-2 — `mul_mat_vecq` `Q8_1` `dotPacked4x8EXT` Fast Path for `IQ3_S` & `IQ3_XXS` *(A/B vs `17A-1`)*
- Target files: `mul_mat_vecq_funcs.glsl` (mirror `DATA_A_IQ4_XS` at line 501, reading `iq_grid[IQ3*_GRID_OFFSET / 4u + ...]` zero-LDS and packing 4 signed int8 grid values with `sign` XOR/negate into `int32_t` for `dotPacked4x8EXT` against `cache_b_qs`), `ggml-vulkan.cpp` (dispatch `mul_mat_vecq` for `GGML_TYPE_IQ3_S` / `GGML_TYPE_IQ3_XXS` when `n <= 4` and fused epilogue is supported, checking whether `SILU` and `SCALE+TANH+SCALE+RELU+SQR` are supported by `mul_mat_vecq`!).
- **Kill switch (27th):** `GGML_VK_DISABLE_MMVQ_IQ3=1`.
- **Strict non-bit-exact guard (unlike `17A-1`, `Q8_1` vs F32 changes rounding):**
  - `test-backend-ops test -b Vulkan1 -o MUL_MAT` PASS ON and OFF.
  - **WikiText-2 PPL** (`-c 512 --chunks 25`, `IQ2_S-TrimR1-WabQ8`): **`|ΔPPL| <= 0.005`** vs `6.5940 ± 0.2081`.
  - **Quality non-regression:** `Step 1B 16K >= 19/20`, `Qualify10 >= 8/10 @ 1024` (`10/10 @ 4096`).
  - **Keep bar:** Only keep `17A-2` over `17A-1` if it adds **`>= +2.5%` (`>= +3.5 t/s`)** net warm ABBA speedup over `17A-1` with **zero** PPL/quality regression and **zero** regression on `BF16NoIQ1S` (`195.47 t/s`). Target: **`~152–158 t/s` greedy / `~147–153 t/s` sampled** on `IQ2_S-TrimR1-WabQ8` `d=0` (`0` extra VRAM)!

#### 17A-3 — Optional Quick Audit of `IQ2_S` / `IQ2_XS` / `IQ2_XXS` Dense `MUL_MAT_VEC`
- Only `~310 us/step` total on `GSQ-RCO-IQ2_S` (`iq2_s m=9216`: `4×30.17=120.68`, `iq2_xs m=9216`: `2×35.98=71.96`, etc.). Only inspect/patch if `PERF_LOGGER` shows `>= 60 us/step` recoverable after `17A-1`/`17A-2`.

---

## 2. Track 17B — Paired Non-Saturated Hard Coding & Reasoning Shootout (`mistral5-nano-max` vs `mistral5-nano-coder`)

### Motivation
`Step 1B 16K` (`19–20/20`) and `spb40` (`39–40/40`) are near ceiling on both models, so they cannot measure the real-world accuracy gap between **`IQ2_S-TrimR1-WabQ8` (`6.5940` PPL, `2×64K d=0`)** and **`BF16NoIQ1S` (`7.3552` PPL, `2×64K d=2` MTP)** (recall ISTA-DASLab reported **`+10.1` TB 2.1 / `+8.0` DeepSWE 1.1** for `IQ2_S` vs `IQ2_XS`).

### Existing Datasets Already on DISIRI (Read-Only, Zero Downloads!)
Located at: `/home/<user>/Projects/Qwen4_35B_A3B Optimization/runs/phase13_opt13/13c2/datasets/`
- **`aime_2025.json`** — `n = 30` math competition problems (exact `\boxed{}` integer grading).
- **`lcb_test6.jsonl`** — LiveCodeBench v6 stratified (`n = 60`: `20` easy / `20` medium / `20` hard; isolated subprocess grading against all public + private tests).
- Existing reference grader to reuse read-only (do NOT modify anything under `Qwen4_35B_A3B Optimization/`):
  - `/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_lcb_aime_paired.py` (`extract_aime_answer`, `load_lcb_tests`, `grade_lcb_problem`, `select_datasets`).

### Evaluation Script (`scripts/phase17_17b_hard_eval.py`)
Build a clean standalone paired harness (checkpointing per-problem JSON so long runs are resumable) that evaluates **both arms serially on `:18080`** using identical `2×64K` production flags (with the finalized `opt16` binary if 17A wins, or `builds/mistral5-nano-opt15-rc1/bin/`):
- **Arm A (`max`):** `IQ2_S-TrimR1-WabQ8.gguf`, `2×64K`, `d=0`, `-b 1024 -ub 1024`, `--load-mode none --cache-ram 0`.
- **Arm B (`coder`):** `BF16NoIQ1S.gguf`, `2×64K`, `d=2` MTP + DVM3, `-b 1024 -ub 1024`, `--load-mode none --cache-ram 0`.
- **Recommended slices & settings:**
  1. **AIME 2025 (`n = 30`)** — sampled (`temperature=0.6, top_p=0.95, top_k=20`, deterministic per-problem seed, `max_tokens=16384`, `--reasoning-budget 12288` or `8192`, `concurrency=2`).
  2. **LiveCodeBench v6 (`n = 60` stratified: `20` easy / `20` medium / `20` hard; or `n = 40` medium+hard if prioritizing wall time)** — run **greedy (`temp=0.0`)** on `medium+hard` (`n=40`) and/or **sampled (`temp=0.6, top_p=0.95, top_k=20`)** matching `bench_lcb_aime_paired.py` (`max_tokens=16384`, `--reasoning-budget 12288`, `concurrency=2`).
- **Required metrics in `runs/phase17/track17b/hard_eval_summary.json`:**
  - Exact pass rate by slice (`AIME25 n=30`, `LCB Easy / Medium / Hard / Total`).
  - **McNemar paired discordant counts** (`max_only_pass`, `coder_only_pass`, `both_pass`, `both_fail`, exact two-sided binomial p-value).
  - Truncation counts (`finish_reason == "length"`), mean/median thinking tokens, mean `tok/s`, **total wall-clock time-to-solution** (showing whether `max`'s better reasoning uses fewer tokens to offset `coder`'s `195 t/s`!), peak VRAM (`< 32,300 MiB`), and `proc_vmswap_mib` (`0.0`).

### Default Coding Alias Decision Rule
- If **`mistral5-nano-max`** beats `coder` by **`>= +4` problems** (or `>= +5 pp` combined with strong McNemar signal) **OR** matches/exceeds wall-clock time-to-solution due to shorter thinking traces → recommend promoting `mistral5-nano-max` as default `deep-coder` alias (while keeping `mistral5-nano-coder` as fast `195 t/s` MTP alias).
- If `max` and `coder` are statistically tied (`|Δ| <= 2` problems) → keep the clean two-tier split (`mistral5-nano-max` for max-accuracy/deterministic `d=0`, `mistral5-nano-coder` for max-speed `195 t/s` `d=2` MTP).

---

## 3. Track 17C — Conditional Certification (`mistral5-nano-opt16-rc1`) & `PHASE17_REPORT.md`

- **If Track 17A commits winning kernel(s) on `mistral5-nano-opt16`:**
  1. Run **Gate 1** (`phase16_gate1_vram.py` equivalent: all 5 profiles `< 32,300 MiB`, `proc_vmswap = 0.0`, `idle < 500 MiB`).
  2. Run **Gate 2** (full `28,574/28,574` `test-backend-ops -b Vulkan1` + new `17A` kill switch(es) + inherited kill switches + `BF16NoIQ1S` `canon5 d2` non-regression vs `195.47 t/s`).
  3. Run **Gate 3** (full `phase16_16c_eval.py` suite on `IQ2_S-TrimR1-WabQ8` with `opt16`, verifying `peak_vram < 32,300 MiB`, `0.0` swap, PPL, `llama-bench`, `canon5`, `Step 1B 16K`, `spb40`, `qwen4_q10`, `hermes`, `itl`, `Qualify10 @ 1024/@ 4096`).
  4. Run **Gate 4** (60-min guarded soak on `IQ2_S-TrimR1-WabQ8`, `0` errors, `proc_vmswap = 0.0`, flat VRAM `< 32,300 MiB`).
  5. Freeze `builds/mistral5-nano-opt16-rc1/bin/` (**commit before final build** or verify `build-info.cpp` matches HEAD SHA!), export `patches/opt16/` (`65+` patches off `cbe12fcef`), record HEAD & tree SHA, clean `/tmp`, tag `mistral5-nano-opt16-rc1`.
- **If Track 17A yields no net win over `opt15-rc1`:** Leave `opt15-rc1` binaries and `llama.cpp` untouched (revert any non-winning experiments cleanly), and report Track 17A findings + Track 17B paired hard-eval decision.
- Write **`handoff/PHASE17_REPORT.md`** with an **UNAPPLIED** proposed `/home/<user>/.config/llama-swap/config.yaml` diff.

---

## 4. Suggested Execution Order & Starting Commands
```bash
# 1. Verify card1 idle and confirm current opt15 baseline PERF_LOGGER breakdown on TrimR1-WabQ8
ssh -o BatchMode=yes disiri '
  cat /sys/class/drm/card1/device/mem_info_vram_used &&
  cd /home/<user>/Projects/mistral5-nano-r9700-opt &&
  git -C llama.cpp status -sb && git -C llama.cpp log -1 --oneline &&
  git -C llama.cpp checkout -B mistral5-nano-opt16 e7258b480 &&
  LD_LIBRARY_PATH=build-vk/bin GGML_VK_PERF_LOGGER=1 build-vk/bin/llama-bench \
    -m /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf \
    -ngl 99 -dev Vulkan1 -fa 1 -p 0 -n 16 -r 1 2>&1 | grep -E "MUL_MAT_VEC iq3|Total time:|tg16" | tail -n 30
'

# 2. Verify Qwen4 read-only dataset paths for Track 17B
ssh -o BatchMode=yes disiri '
  ls -lh "/home/<user>/Projects/Qwen4_35B_A3B Optimization/runs/phase13_opt13/13c2/datasets/"
'
```
*(Remember: `llama-bench` does NOT run `LMHEAD_SCREEN`, so always measure real server speedup on `canon5` as well!)*

---

## 5. Operational Invariants & Do-Not-Retry Reminders
- **Never** modify live `/home/<user>/.config/llama-swap/config.yaml` or disturb port `8000` without explicit user sign-off; **0** external `llama.cpp` pushes/PRs.
- **Never** overwrite or delete `/home/<user>/Models/mistral5-nano/{ud-iq2-xxs,mxfp4,custom-ud-iq2-plus,mmproj,gsq-rco}/`, `builds/mistral5-nano-opt14-rc1/`, `builds/mistral5-nano-opt15-rc1/`, or anything under `/home/<user>/Projects/Qwen4_35B_A3B Optimization/`.
- Use `pkill -x llama-server` (never `pkill -f`), enforce `card1` idle `< 500 MiB` before every GPU run, keep `peak_vram_mib < 32,300.0`, and enforce per-process `VmSwap == 0.0 MiB` (note desktop apps on DISIRI may cause small system swap noise).
- **Do-not-retry reminders:** No LDS copy of `iq3s_grid` (read `iq_grid` directly via L1 cache), no `Q8_0` F32 matvec (failed greedy parity in Phase 15B-2B), no double-quantization, no `F16` MoE router, no un-cached dynamic `n=3↔4` graph switching, no on-device verify expert dedup, and do not revisit `mtp-Q8_0.gguf`.
- Every new kernel MUST sit behind its own `GGML_VK_DISABLE_*=1` kill switch and pass TBO ON/OFF before keeping.
