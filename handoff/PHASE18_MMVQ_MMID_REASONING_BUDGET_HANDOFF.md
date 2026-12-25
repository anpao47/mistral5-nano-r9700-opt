# Phase 18 Handoff — `mistral5-nano-max` Concurrency/MoE Kernel Track (`opt16`) & Optional Reasoning-Budget Quality Track

**Target host:** DISIRI (`ssh -o BatchMode=yes disiri ...`, `<DISIRI_HOST>`, AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `64 MiB` Infinity Cache, `warp size: 64`, `65,536 B` LDS/CU; Gate 1 hard ceiling **`< 32,300 MiB`**, per-process `VmSwap == 0.0 MiB`, `card1` idle **`< 500 MiB`**; headless `amdgpu` runpm disabled via `/etc/udev/rules.d/91-disiri-r9700-no-runpm.rules`).
**Local checkout (GYLF):** `/home/<user>/workspace/mistral5-nano-opt` (remote: `anpao47/mistral5-nano-r9700-opt`, private; on DISIRI: `/home/<user>/Projects/mistral5-nano-r9700-opt`).
**Active live production release:** **`mistral5-nano-opt15-rc1`** (`main` tag `mistral5-nano-opt15-rc1` @ `fdda6b7`; Phase 17 report @ `807cc1d`)
- `llama.cpp` baseline: `mistral5-nano-opt15` @ **`e7258b480e3a59ff51a9f3f305d2d97b4c04cf63`** (**64 patches** off upstream `origin/master @ cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`, archived in `patches/opt15/`, exact tree SHA **`4fbae0b5b8e97d2b591959ac7a9214cba3f27926`**, 25 kill switches, `28,574/28,574` `test-backend-ops -b Vulkan1` PASS, `3/3` backends).
- Frozen live binaries: `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt15-rc1/bin/` (`28` files, self-contained `ldd`, `47 MiB`).
- **Live DISIRI serving (`fleet-inference.service` @ `http://<DISIRI_HOST>:8000`):** Serves **ONLY** **`mistral5-nano-max`** (`GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf`, `2×64K`, `d=0`, `-b 1024 -ub 1024`, `--load-mode none --cache-ram 0`, **`--reasoning-budget 8192`**, `ttl: 600`; verified live `32,032.4 MiB` VRAM, `0.0` swap).
- **Live GYLF routing:** LiteLLM (`litellm-proxy` @ `http://127.0.0.1:4000/v1`, `max_tokens: 24576`, `timeout: 300`) routes both `disiri-coder` (Hermes `coder`) and `disiri-reviewer-heavy` (Hermes `reviewer-heavy`) to `openai/mistral5-nano-max`. **Do NOT modify live `/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/stack/litellm/config.yaml`, or `/home/<user>/.hermes/` without explicit user sign-off.**

### Models Currently Retained on DISIRI HDD (`303 GiB` Free After Post-Phase 17 Cleanup)
| Status | Model File | Context / Mode | PPL (WT-2, 25c) | `opt15` Speed (`canon5` / `llama-bench`) | Gate 1 / Peak VRAM | Soak |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **LIVE (`mistral5-nano-max`)** | `/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf` (`31.4 GiB`, `30,599.4 MiB` GPU, `1,536.0 MiB` CPU `token_embd`) | `2×64K`, `d=0`, `-b 1024 -ub 1024`, `--reasoning-budget 8192` | **`6.5940 ± 0.2081`** | **`142.67` g / `138.46` s** (`canon5 d0`); **`133.29 / 127.29 t/s`** (`d0/d8192 tg128`) | `32,030.5` G1 / `32,199.2` G3 (`0.0` swap) | `2,286` req, `0` err, `32,084.1 MiB`, `-0.014%` drift |
| **RESERVE (`vision`, unserved)** | `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`24.9 GiB`) + `/home/<user>/Models/mistral5-nano/mmproj/mmproj-F16.gguf` (`3.1 GiB`) | `1×64K`, `d=0` *(exact stanza archived in `config.yaml.bak-opt15-multi-20261225`)* | — | — | `30,135.6` G1 (`0.0` swap) | — |

*(Note: `custom-ud-iq2-plus/`, `mxfp4/`, `builds/mistral5-nano-opt14-rc1/`, `llama.cpp/`, `build-vk/`, and `.venv/` were intentionally removed during post-Phase 17 disk cleanup. **Track 18B requires zero rebuild** and runs directly on `builds/mistral5-nano-opt15-rc1/bin/`. **Track 18A** bootstraps a clean `llama.cpp` checkout + lightweight `~120 MiB` `cmake`/`ninja` venv in ~2 minutes via the commands below.)*

---

## 0. Build Environment Bootstrap on DISIRI *(Required Only for Track 18A)*

Do **not** install ROCm packages (all Vulkan builds use Mesa RADV + the local Vulkan SDK at `/home/<user>/.local/vulkan-sdk/1.4.363.0/x86_64`). Bootstrap a minimal `cmake` + `ninja` venv with `uv` and reconstruct `opt15` bit-identically from `patches/opt15/`:

```bash
ssh -o BatchMode=yes disiri 'set -euo pipefail
cd /home/<user>/Projects/mistral5-nano-r9700-opt

# 1. Minimal ~120 MiB build venv (cmake + ninja only, no ROCm)
if [ ! -x .venv-build/bin/cmake ]; then
  /home/<user>/.hermes/tools/uv-0.13.5-linux-x64/uv venv .venv-build
  /home/<user>/.hermes/tools/uv-0.13.5-linux-x64/uv pip install --python .venv-build/bin/python cmake ninja
fi

# 2. Reconstruct llama.cpp @ mistral5-nano-opt15 (64 patches off cbe12fcef)
if [ ! -d llama.cpp/.git ]; then
  git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
  git -C llama.cpp checkout -B mistral5-nano-opt15 cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4
  git -C llama.cpp am --3way ../patches/opt15/*.patch
fi
TREE=$(git -C llama.cpp rev-parse "HEAD^{tree}")
echo "Reconstructed tree SHA: $TREE"
test "$TREE" = "4fbae0b5b8e97d2b591959ac7a9214cba3f27926"
git -C llama.cpp checkout -B mistral5-nano-opt16 mistral5-nano-opt15

# 3. Configure Release Vulkan build
export VULKAN_SDK=/home/<user>/.local/vulkan-sdk/1.4.363.0/x86_64
export PATH="$PWD/.venv-build/bin:$VULKAN_SDK/bin:$PATH"
export LD_LIBRARY_PATH="$VULKAN_SDK/lib:${LD_LIBRARY_PATH:-}"
cmake -B build-vk -S llama.cpp -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so.1 \
  -DLLAMA_BUILD_TESTS=ON
cmake --build build-vk --target llama-server llama-bench llama-perplexity test-backend-ops -j "$(nproc)"
'
```
*(Incremental shader + C++ rebuilds take ~35–40 s on the 9950X; full clean Release build takes ~1m20s. Delete `llama.cpp/`, `build-vk/`, and `.venv-build/` again at the end of Phase 18 after freezing `opt16-rc1` or reverting.)*

---

## 1. Track 18A — `mistral5-nano-max` Concurrency & MoE Kernel Track (`mistral5-nano-opt16`, `0` Extra VRAM)

### Why These Are the Highest-ROI Remaining Targets on `GSQ-RCO-IQ2_S-TrimR1-WabQ8`
Phase 17 proved that dense `IQ3_S`/`IQ3_XXS` `MUL_MAT_VEC` (`K=3072`, `nb=12`) is already near its RDNA4 F32 ceiling (and that adding `Q8_1` MMVQ to `IQ3` regressed wall-clock `-1.24%` to `-4.41%` by breaking GPU concurrency). Inspecting the full steady-state `opt15` `GGML_VK_PERF_LOGGER=1` profile (`runs/phase17/opt15_baseline_perf_logger.txt`, `10,795.8 us` serialized = **`10,097.8 us` excl. `lm_head`** vs `~7,010 us` real `canon5 d0` wall-clock = `142.67 t/s`) exposes **three genuinely unexploited bottlenecks specific to `mistral5-nano-max`**:

| Rank | Op Family on `GSQ-RCO-IQ2_S-TrimR1-WabQ8` | Calls/Step | Serialized `us` | Share (excl. `lm_head`) | Concrete Architectural Gap in `opt15` |
| :---: | :--- | ---: | ---: | ---: | :--- |
| **1** | **Dense `Q8_1` MMVQ (`Q8_0` `1,533.4 us` + `IQ4_XS` `752.2 us` + `Q4_K` `38.7 us`)** | `130` | **`2,324.4`** | **`23.0%`** | Single shared `ctx->prealloc_y` + `ggml_vk_sync_buffers` drains stall concurrent sibling waves (13 GDN layers mix `IQ4_XS`+`IQ3_S`, plus shared-expert overlap). Phase 17 already proved **`GGML_VK_DISABLE_MMVQ=1` jumps `opt15-rc1` by `+2.01 t/s` (`+1.41%`)** on `canon5 d0` (`142.46 → 144.47 t/s`) and **`+1.77 t/s` (`+1.32%`)** on warm `d0_tg128`! |
| **2** | **MoE UP `MUL_MAT_ID` (`IQ2_S` `625.0 us` + `IQ3_XXS` `591.5 us` + `IQ3_S` `108.2 us`)** | `24` *(of `28`)* | **`1,324.7`** | **`13.1%`** | (a) `14/28` MoE UP layers (`12 IQ3_XXS`, `2 IQ3_S`, **`699.7 us`**) miss `MMID_IQ_W32_RELU_SQR` completely and fall back to generic `mul_mat_vec_id` with LDS copy + barrier. (b) `10/28` `IQ2_S` layers (**`625.0 us`**, `62.50 us/layer` vs `49.56 us` for `IQ2_XS`!) copy an **8 KiB `iq2s_grid[1024]`** into LDS (`16` loads + `16` LDS stores + `barrier()` per thread) just to perform **`ROWS=4 × nb=3 = 12` lookups/thread** at `K=768`! |
| **3** | **MoE Router Critical Path (`F32 m=512 k=3072` `434.3 us` + `TOPK_MOE` `179.6 us`)** | `56` | **`613.9`** | **`6.1%`** | Sits squarely on the serial MoE dependency chain (`HC_READ → router → topk → MoE UP → MoE DOWN`). `MUL_MAT_VEC f32 m=512 k=3072` runs at `15.51 us` (`405 GB/s` = `63%` of R9700 `640 GB/s` peak vs `9.83 us` BW floor), followed by a separate `6.41 us` `TOPK_MOE` launch + barrier. |

*(Important methodological lesson from Phase 17: **NEVER** judge kernel wins solely from serialized `GGML_VK_PERF_LOGGER=1`. Always validate every candidate with `GGML_VK_PERF_LOGGER_CONCURRENT=1` AND uninstrumented warm ABBA on both `llama-bench d0_tg128` and `canon5 d0`!)*

### Ordered Sub-Tracks (Branch `mistral5-nano-opt16` off `e7258b480`)

#### 18A-1 — `Q8_1` MMVQ Concurrency Unlock (`prealloc_y` Multi-Slot Ring & Selective `n==1` Policy)
1. **Step 18A-1a (Baseline Diagnostic + Bit-Exact Multi-Slot `prealloc_y` Ring):**
   - First, run a zero-build `GGML_VK_PERF_LOGGER_CONCURRENT=1` diagnostic on `builds/mistral5-nano-opt15-rc1/bin/` comparing `default` vs `GGML_VK_DISABLE_MMVQ=1` vs `GGML_VK_DISABLE_FUSED_Q8_1=1` to attribute the `+2.01 t/s` (`+1.41%`) gain precisely between `ctx->prealloc_y` pipeline drains (`ggml_vk_sync_buffers`), `IQ4_XS` MMVQ, and `Q8_0` MMVQ (`1,533.4 us`).
   - Implement a lightweight **multi-slot `ctx->prealloc_y` ring (2–4 slots, `< 1 MiB` total VRAM)** in `ggml-vulkan.cpp` so independent `n <= 4` quantized consumers (e.g., `IQ4_XS` GDN projections, `ffn_up_shexp` overlapping `MOE_DOWN_SUM`, `Q8_0` dense layers) no longer serialize on a single shared `prealloc_y` slot or trigger spurious `ggml_vk_sync_buffers` drains.
   - **Kill switch (26th):** `GGML_VK_DISABLE_PREALLOC_Y_RING=1`.
   - **Keep bar (bit-exact):** `test-backend-ops test -b Vulkan1 -o MUL_MAT` (`3,698/3,698`) PASS ON/OFF, **`5/5` bit-exact `canon5` SHA-256 greedy parity**, and warm ABBA gain **`>= +0.75%`** on `canon5 d0` / `d0_tg128` with `0` extra VRAM (`< 1 MiB`).
2. **Step 18A-1b (Selective `n == 1` F32 vs `Q8_1` Policy — A/B Only If `18A-1a` Leaves `>= +0.8%` vs `GGML_VK_DISABLE_MMVQ=1`):**
   - Test routing dense `IQ4_XS` (`47` calls, `752.2 us`, `m < 65536` so `lm_head` stays untouched) and/or `Q8_0` (`80` calls, `1,533.4 us`) at `n == 1` to F32 `MUL_MAT_VEC` (preserving `Q8_1` MMVQ/midbatch for `n > 1` prefill), behind **`GGML_VK_DISABLE_RDNA4_N1_F32_POLICY=1`**.
   - **Strict non-bit-exact guard (`Q8_1 → F32` changes rounding — potentially *higher* accuracy since activations avoid Q8 quantization):**
     - TBO `MUL_MAT` `3,698/3,698` PASS ON/OFF.
     - WikiText-2 PPL (`-c 512 --chunks 25`): **`|ΔPPL| <= 0.005`** vs `6.5940 ± 0.2081` (negative ΔPPL / improvement is welcomed).
     - Quality non-regression: `Step 1B 16K >= 19/20`, `Qualify10 >= 8/10 @ 1024` (`10/10 @ 4096`).
     - Keep over `18A-1a` only if it adds **`>= +1.2%` (`>= +1.7 t/s`)** net warm ABBA speedup on `canon5 d0` AND zero regression on `pp1024`/`d8192`.

#### 18A-2 — Zero-LDS Wave32 `MMID_IQ_W32_RELU_SQR` for `IQ2_S`, `IQ3_XXS`, and `IQ3_S` (`24/28` MoE UP Layers, Bit-Exact!)
- **Target files:** `mul_mat_vec_id_iq_w32.comp`, `ggml-vulkan-types.h`, `ggml-vulkan.cpp`, `vulkan-shaders-gen.cpp`.
- **Two surgical upgrades (`0` extra VRAM):**
  1. **Zero-LDS `IQ2_S` (`10/28` layers, `625.0 us`):** Replace `iq2s_grid[1024]` (`8 KiB` LDS copy + `barrier()` per WG) with direct L1-cached `iq_grid[IQ2S_GRID_OFFSET / 4u + ...]` via `IQ_GRID_BINDING` (also A/B `IQ2_XS` `4 KiB` LDS vs zero-LDS on its 2 layers — keep LDS if `IQ2_XS` prefers it). Unlike dense `IQ3_S` (`K=3072`, `nb=12`, 2 KiB table), MoE UP has `K=768` (`nb=3`, only `12` lookups/thread!) where copying `1,024 × uvec2` (`8 KiB`) into LDS copies more entries per thread (`16`) than the shader ever reads (`12`) while halving WG occupancy!
  2. **Add Wave32 zero-LDS `IQ3_XXS` (`12/28` layers, `591.5 us`) & `IQ3_S` (`2/28` layers, `108.2 us`)** to `pipeline_mmid_iq_w32` (with `UNROLL_NB3=1` for `K=768`, reusing `16D-3`'s verified zero-LDS `iq_grid[IQ3*_GRID_OFFSET / 4u + ...]` decode + fused clamped `SCALE+TANH+SCALE+RELU+SQR` epilogue). Optionally check `IQ1_M` (`1/28` layer, `49.4 us`) only if trivial.
  3. Sweep `WG_SG` (`1` vs `2`) and `ROWS` (`2` vs `4`) for `IQ2_S`, `IQ3_XXS`, `IQ3_S` on `gfx1201`.
- **Kill switch (27th):** `GGML_VK_DISABLE_MMID_W32_IQ3_NOLDS=1` (routes `IQ2_S` back to LDS `mmid_iq_w32` and `IQ3_XXS`/`IQ3_S` back to generic `mul_mat_vec_id`).
- **Keep bar:** `test-backend-ops test -b Vulkan1 -o MUL_MAT_ID` (`1,780/1,780`) PASS ON/OFF, **`5/5` bit-exact `canon5` SHA-256 greedy parity** (if fused activation order matches existing `mul_mat_vec_id` / `MMID_IQ_W32_RELU_SQR`), `PERF_LOGGER_CONCURRENT=1` MoE UP cut `>= -120 us/step`, and positive warm ABBA on `canon5 d0` and `llama-bench d0_tg128`.

#### 18A-3 — Exact `F32` MoE Router (`m=512, k=3072`) Tuning / Fused Router+TopK (`613.9 us` Critical Path, Bit-Exact!)
- **Hard constraint:** Keep exact **`F32`** router weights and `F32` accumulation (**never** quantize/cast router to `F16` — Do-Not-Retry!).
- **Target:** `ffn_gate_inp` (`28 × 15.51 us = 434.3 us`, currently `405 GB/s` vs `640 GB/s` peak = `9.83 us` floor) + `TOPK_MOE_SIGMOID_NORM_BIAS` (`28 × 6.41 us = 179.6 us`) = **`613.9 us/step`** on the non-overlapable MoE serial path.
- **Experiments:**
  1. Benchmark tuned Wave64 `vec4` `ROWS=4` / unrolled `mul_mat_vec_f32` for `m=512, k=3072, n=1` to push closer to `600+ GB/s` (`~10.5 us/layer`).
  2. Test fusing the `512`-row `F32` matvec + `sigmoid + bias + top-10` selection (using `topk_moe_fast.comp`'s exact subgroup selection or a 2-phase barrier-free LDS reduction if `m=512` fits cleanly across 8 Wave64 subgroups / 1 WG or 2-stage) to eliminate the `28 × 6.41 us` launch + global logit write/read overhead.
- **Kill switch (28th):** `GGML_VK_DISABLE_MOE_ROUTER_OPT=1`.
- **Keep bar:** TBO `MUL_MAT` + `TOPK_MOE` PASS ON/OFF, **`5/5` bit-exact `canon5` SHA-256 parity** (identical top-10 expert IDs & routing weights), and `>= -80 us/step` concurrent wall-clock gain.

#### 18A-4 — Optional Stack & Upstream Audit *(Only If `18A-1`–`18A-3` Are Net Positive)*
- Check whether stacking Phase 17A-1's best bit-exact `IQ3_S` `2 KiB LDS TPB=16 ROWS=2 WG=64` (`+0.61%` warm, `~-45 us/step`, behind `GGML_VK_DISABLE_IQ3_MATVEC_TPB16=1`) adds clean incremental gain on top of `18A-1` + `18A-2` + `18A-3`.
- Audit `MUL_MAT_VEC q8_0` (`1,533.4 us`, `80` calls) under `GGML_VK_PERF_LOGGER_CONCURRENT=1` after `18A-1` to confirm no remaining bandwidth/occupancy bottleneck on `ffn_latent_up/down` or dense `ffn_up/down`.
- Read-only upstream check: `git -C llama.cpp log --oneline cbe12fcef..origin/master -- ggml/src/ggml-vulkan/` (do **not** rebase unless a clear high-value RDNA4 Vulkan win exists).

### Overall Track 18A Keep Bar (`mistral5-nano-opt16-rc1`)
- Combined warm ABBA gain **`>= +2.0%`** (**`>= +2.8 t/s`** on `canon5 d0`, targeting **`>= 145.5–150 t/s` greedy / `>= 141–145 t/s` sampled**, and **`>= 136–140 t/s`** on `llama-bench d0_tg128`) with **`0` extra VRAM** (`peak_vram < 32,300 MiB`, `VmSwap == 0.0 MiB`).
- If combined gain is `< +2.0%` → **NO-KEEP**: remove temporary `llama.cpp/`, `build-vk/`, `.venv-build/`, keep `builds/mistral5-nano-opt15-rc1/bin/` untouched, and report findings.

---

## 2. Track 18B *(Optional Quality Track)* — Production `--reasoning-budget` Sweep for `mistral5-nano-max`

*(This track is completely independent of Track 18A: it can run standalone on `builds/mistral5-nano-opt15-rc1/bin/`, or on `builds/mistral5-nano-opt16-rc1/bin/` if Track 18A certifies first.)*

### Data-Driven Motivation (From Phase 17B `hard_eval_records.json` at `rb=12288`)
Live production DISIRI (`llama-swap`) currently serves `mistral5-nano-max` with **`--reasoning-budget 8192`** (while GYLF LiteLLM sets `max_tokens: 24576`, `timeout: 300`, and each DISIRI slot holds `64K` context). However, Phase 17B's `n=90` hard eval (`AIME 2025 n=30` + `LiveCodeBench v6 n=60`) ran at **`--reasoning-budget 12288`** (`80/90 = 88.89%`, `0` truncations) and revealed a striking split:

| Thinking Token Bucket (`rb=12288`) | Problems | Pass | Fail | Pass Rate | Production Implication |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `[0, 2048)` | `31` | `30` | `1` | `96.8%` | All `LCB Easy` (`max=3,260`, `p50=332`) & simple coding turns finish naturally; raising `rb` adds **0 tokens** here. |
| `[2048, 4096)` | `14` | `14` | `0` | `100.0%` | — |
| `[4096, 6144)` | `9` | `9` | `0` | `100.0%` | — |
| `[6144, 8192)` | `4` | `3` | `1` | `75.0%` | Current live production ceiling (`8192`) cuts off everything below this row! |
| **`[8192, 10240)`** | **`4`** | **`4`** | **`0`** | **`100.0%`** | **`24/80` (`30.0%`) of passing problems needed `> 8,192` tokens** (`10` AIME, `4` LCB Med, `10` LCB Hard). |
| **`[10240, 12000)`** | **`2`** | **`2`** | **`0`** | **`100.0%`** | — |
| **`>= 12000` (hit `12288` cap)** | **`26`** | **`18`** | **`8`** | **`69.2%`** | **`8/10` (`80%`) of ALL failures hit the `12,288` ceiling** — including **ALL `6/6` LCB Hard failures (`100%`)** and **`2/3` AIME 2025 failures**! |

**Two critical open questions for production Hermes `coder` & `reviewer-heavy`:**
1. **How much accuracy is live `--reasoning-budget 8192` currently leaving on the table** compared to `12288` (`80/90`)? (We have never measured AIME25+LCBv6 at `rb=8192`!)
2. **Does raising `--reasoning-budget` to `16384` (within existing LiteLLM `max_tokens: 24576` and `timeout: 300`) recover several of those `8` budget-capped failures** (`6/6` LCB Hard + `2/3` AIME 2025) without pushing `p99` request latency past LiteLLM's `300 s` timeout or inflating routine coding turns?

### Existing Read-Only Datasets & Graders on DISIRI (Zero Downloads!)
Located at `/home/<user>/Projects/Qwen4_35B_A3B Optimization/runs/phase13_opt13/13c2/datasets/`:
- **`aime_2025.json`** (`n = 30`, exact `\boxed{}` integer grading)
- **`lcb_test6.jsonl`** (`n = 60` stratified: `20` Easy / `20` Medium / `20` Hard; isolated subprocess grading)
- Grader helpers (import read-only with `sys.dont_write_bytecode = True`; do **not** modify anything under `Qwen4_35B_A3B Optimization/`):
  - `/home/<user>/Projects/Qwen4_35B_A3B Optimization/scripts/bench_lcb_aime_paired.py`
  - Existing Phase 17 harness to extend/clone: `scripts/phase17_17b_hard_eval.py`

### Evaluation Script (`scripts/phase18_18b_reasoning_budget.py`)
Build a resumable per-problem checkpointing sweep harness running serially on `:18080` against `IQ2_S-TrimR1-WabQ8.gguf` (`2×64K`, `d=0`, `-b 1024 -ub 1024`, `--load-mode none --cache-ram 0`, `--reasoning-budget-message "Thinking budget reached. Provide the final answer now."`, `temp=0.6`, `top_p=0.95`, `top_k=20`, identical deterministic per-problem seeds as Phase 17B, `concurrency=2`):

1. **Primary Hard-Eval Sweep (`AIME 2025 n=30` + `LCB v6 n=60` = `90` problems per arm):**
   - **`rb=8192`** (`max_tokens=16384`) — **current live production baseline** *(mandatory)*
   - **`rb=12288`** (`max_tokens=16384`) — **Phase 17B baseline** (`80/90`, `2,889.4 s`, `0` truncations — reuse `runs/phase17/track17b/hard_eval_records.json` directly if evaluating on `opt15-rc1`, or re-run if `opt16-rc1` certifies!)
   - **`rb=16384`** (`max_tokens=24576`, matching live LiteLLM `max_tokens: 24576`) — **primary upgrade candidate** *(mandatory)*
   - **`rb=4096`** (`max_tokens=12288`) — *optional low-budget floor* (can run full `n=90` or targeted paired run on the `45` problems that exceeded `4,096` thinking tokens at `rb=12288`)
   - **`rb=20480`** (`max_tokens=28672`) — *conditional only* if `rb=16384` beats `rb=12288` by `>= +2` problems, still shows `>= 4` budget-capped failures, AND keeps `p99` request latency `< 240 s` (note: would also require raising LiteLLM `max_tokens` above `24576` and auditing `timeout: 300`).
2. **Agentic / Interactive Coding Sanity Gate (Winning Candidate vs Live `rb=8192`):**
   - Run **`Step 1B 16K`** (`n=20`), **`spb40`** (`n=40`, `c=2`), and **`Qualify10 @ 4096`** at the winning candidate `rb` vs `rb=8192` to verify `0` truncations, zero accuracy regression, and no median latency inflation on routine Hermes coding/tool turns.

### Required Metrics (`runs/phase18/track18b/reasoning_budget_summary.json`)
- Per-budget & per-slice (`AIME25`, `LCB Easy / Medium / Hard / Total`, `Overall`) pass rates.
- **Paired McNemar** discordant counts (`cand_only_pass`, `base_only_pass`, exact two-sided binomial `p`) vs live `rb=8192` and vs `rb=12288`.
- Budget-hit rate (`thinking_tokens >= rb - 32`), truncation count (`finish_reason == "length"`), mean/median/p90/p99 thinking & answer tokens.
- **Latency & timeout safety:** mean / p50 / p95 / **p99 per-request wall-clock seconds** (audited explicitly against GYLF LiteLLM `timeout: 300 s`), total wall-clock TTS (`c=2`), mean `tok/s`.
- Hardware invariants: `peak_vram_mib < 32,300.0`, `proc_vmswap_mib == 0.0`, `idle_vram_after_mib < 500.0`.

### Production `--reasoning-budget` Decision Rule
- **Hard constraints (all mandatory):**
  1. `0` truncations across `n=90` hard eval and `Step 1B` / `spb40`.
  2. `p99` single-request wall-clock **`< 240 s`** at `c=2` (preserving `>= 60 s` headroom below LiteLLM `timeout: 300 s`), AND `max_tokens >= rb + 4096` within LiteLLM's `max_tokens: 24576` (unless proposing an explicit matched LiteLLM diff).
  3. Median latency delta on `LCB Easy` & `Step 1B 16K` **`<= +10%`** vs `rb=8192`.
  4. `peak_vram_mib < 32,300.0` and `proc_vmswap_mib == 0.0`.
- **Selection rule:** Recommend the highest budget tier satisfying all hard constraints where stepping up adds **`>= +2` problems (`>= +2.2 pp`)** on `AIME25 + LCBv6` (`n=90`) over the prior tier. (If `rb=8192` ties `rb=12288` within `<= 1` problem, keep live `--reasoning-budget 8192` unchanged!)

---

## 3. Track 18C — Conditional Certification (`mistral5-nano-opt16-rc1`) & `PHASE18_REPORT.md`

- **If Track 18A commits winning kernel(s) (`>= +2.0%` net warm ABBA gain on `mistral5-nano-opt16`):**
  1. **Gate 1 (VRAM & `VmSwap`):** Validate both retained HDD profiles (`mistral5-nano-max` `2×64K d=0` + reserve `mistral5-nano-vision` `1×64K d=0`) — both **`< 32,300 MiB`**, `proc_vmswap == 0.0 MiB`, `idle < 500 MiB`. *(Retired `BF16NoIQ1S` / `MTP` profiles are no longer on HDD.)*
  2. **Gate 2 (TBO + Kill Switches):** Full `28,574/28,574` `test-backend-ops -b Vulkan1` (`3/3` backends) + ALL new `18A` kill switches (`GGML_VK_DISABLE_PREALLOC_Y_RING=1`, `GGML_VK_DISABLE_RDNA4_N1_F32_POLICY=1` if used, `GGML_VK_DISABLE_MMID_W32_IQ3_NOLDS=1`, `GGML_VK_DISABLE_MOE_ROUTER_OPT=1`, `GGML_VK_DISABLE_IQ3_MATVEC_TPB16=1` if used) + inherited kill switches (`disable_lmhead_screen_iq4_xs`, `disable_moe_down_iq3`, `disable_mmid_w32_opt`, `disable_fused_q8_1`, `disable_gdn_wab_fuse`, `disable_gdn_epilogue_fuse`, `disable_topk_moe_fast`).
  3. **Gate 3 (Full Eval Suite):** Run `phase16_16c_eval.py` suite on `IQ2_S-TrimR1-WabQ8` (`PPL`, `llama-bench`, `canon5`, `Step 1B 16K`, `spb40`, `qwen4_q10`, `hermes`, `itl`, `Qualify10 @ 1024/@ 4096`), enforcing `peak_vram < 32,300 MiB` and `0.0` swap.
  4. **Gate 4 (60-Min Guarded Soak):** 60-min soak on `IQ2_S-TrimR1-WabQ8`, `0` errors, flat VRAM `< 32,300 MiB`, `proc_vmswap == 0.0`.
  5. **Freeze & Clean:** **Commit BEFORE final Release build** so `build-info.cpp` matches HEAD SHA! Freeze `builds/mistral5-nano-opt16-rc1/bin/`, export `patches/opt16/` (`65+` patches off `cbe12fcef`), verify clean `git am --3way` tree-SHA match, tag `mistral5-nano-opt16-rc1`, and **delete temporary `llama.cpp/`, `build-vk/`, `.venv-build/`, and `/tmp` artifacts** on DISIRI.
- **If Track 18A yields `< +2.0%` net win:** Delete temporary `llama.cpp/`, `build-vk/`, `.venv-build/`, leave `builds/mistral5-nano-opt15-rc1/bin/` untouched, and report Track 18A + Track 18B findings.
- Write **`handoff/PHASE18_REPORT.md`** with **UNAPPLIED** proposed diff(s) for `/home/<user>/.config/llama-swap/config.yaml` (binary upgrade to `opt16-rc1` if certified, and/or `--reasoning-budget` update if Track 18B recommends changing `8192`) — plus an **UNAPPLIED** `/home/<user>/stack/litellm/config.yaml` diff only if `max_tokens`/`timeout` changes are warranted.

---

## 4. Suggested Execution Order & Starting Commands

```bash
# 1. Verify card1 idle (< 500 MiB; note live :8000 fleet-inference.service has ttl=600 — wait for auto-unload if warm!)
ssh -o BatchMode=yes disiri '
  VRAM=$(cat /sys/class/drm/card1/device/mem_info_vram_used)
  echo "card1 VRAM used: $((VRAM / 1048576)) MiB"
  ps -eo pid,comm,args | grep -E "llama-server|llama-swap" | grep -v grep || true
'

# 2. Zero-build Track 18A-1a diagnostic on frozen opt15-rc1 (default vs DISABLE_MMVQ vs DISABLE_FUSED_Q8_1)
ssh -o BatchMode=yes disiri '
  cd /home/<user>/Projects/mistral5-nano-r9700-opt
  BIN=builds/mistral5-nano-opt15-rc1/bin
  MODEL=/home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf
  for mode in default disable_mmvq disable_fused_q8; do
    echo "=== $mode ==="
    ENV_EXTRA=""
    [ "$mode" = "disable_mmvq" ] && ENV_EXTRA="GGML_VK_DISABLE_MMVQ=1"
    [ "$mode" = "disable_fused_q8" ] && ENV_EXTRA="GGML_VK_DISABLE_FUSED_Q8_1=1"
    env LD_LIBRARY_PATH="$BIN" GGML_VK_PERF_LOGGER_CONCURRENT=1 $ENV_EXTRA \
      "$BIN/llama-bench" -m "$MODEL" -ngl 99 -dev Vulkan1 -fa 1 -p 0 -n 16 -r 1 2>&1 \
      | grep -E "Total time:|tg16|MUL_MAT_VEC (iq4_xs|q8_0|f32)|MMID|MOE_DOWN" | tail -n 35
  done
'

# 3. Verify Qwen4 read-only dataset paths for Track 18B
ssh -o BatchMode=yes disiri '
  ls -lh "/home/<user>/Projects/Qwen4_35B_A3B Optimization/runs/phase13_opt13/13c2/datasets/"
'
```
*(Remember: `llama-bench` does NOT run `LMHEAD_SCREEN`, so always measure real server speedup on `canon5 d0` as well!)*

---

## 5. Operational Invariants & Do-Not-Retry Reminders

- **Live `:8000` Safety (CRITICAL):** Live `fleet-inference.service` (`:8000`) now serves `mistral5-nano-max` for Hermes `coder` & `reviewer-heavy` (`ttl: 600`).
  - **Never** modify `/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/stack/litellm/config.yaml`, `/home/<user>/.hermes/`, or restart/kill `:8000` `fleet-inference.service` without explicit user sign-off.
  - **Never** run blind `pkill -x llama-server` if `:8000` has an active process — track and terminate **only** the exact PID of your `:18080` test server (and verify `card1` idle `< 500 MiB` before every GPU run!).
  - **0** external `llama.cpp` pushes or PRs; push only to `origin` (`anpao47/mistral5-nano-r9700-opt`) if explicitly asked.
- **Preservation:** Never overwrite or delete `builds/mistral5-nano-opt15-rc1/`, `/home/<user>/Models/mistral5-nano/{gsq-rco,ud-iq2-xxs,mmproj}/`, `/home/<user>/.config/llama-swap/config.yaml.bak-opt15-multi-20261225`, or anything under `/home/<user>/Projects/Qwen4_35B_A3B Optimization/` (always set `sys.dont_write_bytecode = True` when importing Qwen4 helpers).
- **Hardware invariants:** Enforce `card1` idle `< 500 MiB` before every GPU run, `peak_vram_mib < 32,300.0`, and per-process `VmSwap == 0.0 MiB` (desktop apps on DISIRI may cause small system swap noise).
- **Kill-switch & verification discipline:** Every new kernel or dispatch policy MUST sit behind its own `GGML_VK_DISABLE_*=1` kill switch and pass `test-backend-ops` ON and OFF before keeping.
- **Do-Not-Retry Reminders (Updated Through Phase 17):**
  - **No dense `IQ3_S`/`IQ3_XXS` `MUL_MAT_VEC` zero-LDS** (Phase 17A-1 regressed `+151.1 us/step` on `K=3072, nb=12` due to RDNA4 32 KiB L1 thrash; note `MMID` `K=768, nb=3` with 8 KiB `iq2s_grid` is the opposite regime where LDS copy exceeds thread lookups).
  - **No dense `IQ3_S`/`IQ3_XXS` `mul_mat_vecq` (`Q8_1`) on shared `ctx->prealloc_y`** (Phase 17A-2 regressed real wall-clock `-1.24%` to `-4.41%` because `quantize_q8_1` + `ggml_vk_sync_buffers` serialized concurrent sibling waves).
  - **No `4 KiB` `f16`-packed grid LDS or `f16vec2` packed FMA** on `IQ3` dense matvec (Phase 17A-1 regressed occupancy/unpack).
  - **No `F16` MoE router** (keep `F32` exact weights & math in `18A-3`), no double-quantization, no un-cached dynamic `n=3↔4` graph switching, no on-device verify expert dedup.
