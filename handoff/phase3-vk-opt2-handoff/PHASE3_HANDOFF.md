# Phase 3 Handoff — Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) `opt2` on DISIRI R9700 (`Vulkan1`, `gfx1201`)

**Target Campaign**: `mistral5-nano-opt2` (Tracks **`3A → 3B → 3C → 3D → 3E → 3F`**)
**Starting Baseline**: **`mistral5-nano-opt1-rc1`** (outer repo `main` @ `cadfca0`, `llama.cpp` branch `mistral5-nano-opt1` @ `90c8609f0`, **18 patches** off upstream `a5377922fc65d365f423e58a6999dbbfddbda2bd`)
**Primary Model (Regime B, 100% VRAM `Vulkan1`)**: `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`24.90 GiB`, 40 trunk blocks: 32 GDP + 8 MQA, no embedded MTP, no `ffn_gate_exps`, experts: `13 IQ1_S / 25 IQ2_XXS / 9 IQ2_XS / 9 IQ2_S`) + standalone MTP `/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.3 GiB`) + nested `DVM3` profile (`profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin`, `264 MiB Q5_K`)
**High-Fidelity Reference (Regime A, `ROCm0` HIP)**: `/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`49.7 GiB`, Dual-Band)
**Realistic Phase 3 Target**: **`170–195 t/s`** canonical MTP decode (`200+ t/s` on prompt-lookup edits & JSON), near-zero empty-content thinking truncations, and optionally closing the `LCB-Hard` gap while staying 100% VRAM `< 32,300 MiB`.

---

## 1. Certified Phase 2 Baseline (`mistral5-nano-opt1-rc1` @ `90c8609f0`)

| Metric | Stock `a5377922fc` | `opt1-rc1` (`90c8609f0`) | Gain |
|---|---:|---:|---:|
| `llama-bench` `pp512 d=0` (`r=5`, no MTP) | 1,457.67 t/s | **1,913.73 t/s** | +31.29% |
| `llama-bench` `pp2048 d=0` (`r=5`, no MTP) | 1,513.32 t/s | **2,023.91 t/s** | +33.74% |
| `llama-bench` `tg128 d=0` (`r=5`, no MTP) | 95.56 t/s | **108.14 t/s** | +13.16% |
| `llama-bench` `pp512 / pp2048 / tg128 d=8192` | 1,438.49 / 1,438.44 / 92.63 | **1,893.73 / 1,882.95 / 103.87** | +31.6% / +30.9% / +12.1% |
| Canonical MTP 5-prompt sweep (`p_min=0.0`) | 109.31 t/s (`dmax=1`) | **142.74 t/s (`dmax=2`)** | +30.58% |
| `Qualify10` (`9/10` PASS both) | 94.34 t/s (no MTP) | **147.49 t/s** (peak **173.12 t/s**) | +56.34% |
| Prompt-lookup code edit (40-line `LedgerAccount`) | 164.75 t/s | **188.01 t/s** (`631/631` exact) | +14.12% |
| GPU grammar sampling (`--backend-sampling`) | 128.62 / 133.12 t/s | **132.64 / 137.42 t/s** (exact greedy) | +3.13% / +3.23% |
| Hermes `>=4K` prefix anchor (`turn2` mutated tail) | 870.2 ms TTFT (`0038` off) | **426.1 ms TTFT** (`cache_n=4608`, 89.8%) | **2.04× faster TTFT** |
| Hard Quality Gate (`n=20`, `max_tok=16384`, `temp=0`) | — | **`14/20`** (`14/14 = 100.0%` comp, `142.25 t/s`, `4.80 GiB` RSS, `0.0` swap) vs `MXFP4` HIP **`17/20`** (`68.24 t/s`, `52.07 GiB` RSS, `+0.9` swap) | `Hard comp gap = 2` |
| Long-context Needles (`4/4` EXACT PASS) | `29K/58K` only | `29K`: `1,653.29 pp / 52.32 tg` · `58K`: `1,575.60 pp / 130.08 tg` · `108K`: `1,375.06 pp / 47.50 tg` · `200K`: `1,134.76 pp / 120.36 tg` | +24.7% pp / +56.2% tg @ 58K |
| **Gate 1 — VRAM & D3cold** | ~28,380 MiB (`16K`) | `1×64K`: **27,893.1 MiB** (`4,406.9` headroom) · `2×64K`: **28,400.7 MiB** · `1×256K`: **29,729.1 MiB** · `0.94 GiB` RSS · `0.0` swap · D3cold `6.0 s` / wake `16.02 s` | **PASS** |
| **Gate 2 — Backend Ops & Parity** | `28,232/28,232` | **`28,238/28,239`** (100% modified ops; only pre-existing upstream `MUL_MAT_ID_SHARED` flake) | **PASS** |
| **Gate 4 — 60-min Guarded Soak** | — | `3,596.7 s`, `1,048` reqs, **`0` errors**, drift **`+0.347%`**, peak VRAM **`27,950.7 MiB`**, RSS `1.47 GiB`, swap **`0.0 MiB`**, idle `57.1 MiB`, `84°C` junc / `281 W` PPT | **PASS** |

*(Soak per-workload means: `probe_mergesort 134.96`, `code_lookup 130.45`, `json_gbnf 166.63`, `reasoning 133.61 t/s`.)*

---

## 2. Warm `p=3` MTP Verify Profile (`runs/phase2/track2c/prof_post_2c3_p3.err`, `17,955.5 us` total)

| Category | Ops / Details | Serialized Time | Share | Primary Track |
|---|---|---:|---:|---|
| **MoE Routed Experts** | `MMID_IQ_W32_RELU_SQR` (`2,741.5 us`: `iq2_xxs 1,959.4`, `iq2_xs 782.1`) + `MOE_DOWN_SUM` (`2,480.2 us`: `iq1_s 1,111.0`, `iq2_s 809.2`, `iq2_xxs 472.2`, `iq2_xs 87.9`) | **5,221.8 us** | **29.1%** | **3B** |
| **Dense Matvecs + Router** | `Q5_K` (`m=3072/4096/4608`, `~2,890 us`), `Q4_K` (`m=9216`, `1,022.8 us` + `12288`, `279.5 us`), `Q6_K` (`974.4 us`), `Q8_0` small GDP (`1,061.5 us`), `F32` router (`m=512`, `456.7 us`) | **~5,040+ us** | **28.1%** | **3C** |
| **GDP / Graph Plumbing** | `CPY` (`128 × 5.6 = 717.8`), `CONCAT` (`96 × 6.0 = 575.7`), `GET_ROWS` (`65 × 6.1 = 394.4`), `PAD` (`64 × 5.3 = 341.4`), `FILL` (`64 × 4.1 = 261.6`), `CONT` (`32 × 5.3 = 168.9`) — **481 dispatches** | **2,459.8 us** | **13.7%** | **3A-1** |
| **HC Read / Write** | `HC_READ_RMS_NORM` (`101 × 9.95 = 1,005.4 us`) + `HC_WRITE_MIX` (`72 × 3.23 = 232.2 us`) | **1,237.6 us** | **6.9%** | **3C** |
| **Target LM-Head** | `MUL_MAT_VEC q5_K m=262144 n=1 k=3072` (`893.2 us` at `n=1`; scales higher on `n=3..4` verify batches) | **893–2,100 us** | **5–11%** | **3D** |
| **SSM / Attention / Misc** | `RMS_NORM*` (`500.2 us`), `SSM_CONV+SILU` (`216.7 us`), `TOPK_MOE` (`192.2 us`), `MUL` (`206.8 us`), `GATED_DELTA_NET` (`136.0 us`), `FLASH_ATTN_EXT` (`75.9 us`) | **~1,328 us** | **7.4%** | — |

---

## 3. Hard Invariants & 4-Gate Promotion Criteria

1. **Non-destructive:** Never modify existing GGUFs, `fleet-inference.service`, `/home/<user>/.config/llama-swap/config.yaml`, `~/Models/qwen4-35b-a3b/`, `runs/phase0/`, `runs/phase1/`, `runs/phase2/`, `harness/phase1_hard_quality_gate.py`, OS drivers/kernel/firmware, or `/home/<user>/Projects/Qwen4_35B_A3B Optimization/`. Any experimental quant (Track 3E) must be written to a **new** file path.
2. **No upstream pushes:** Create local `llama.cpp` branch **`mistral5-nano-opt2`** off `mistral5-nano-opt1` (`90c8609f0`). Never push to external `ggml-org/llama.cpp`. Export patches into `patches/`.
3. **Isolation & Build:** Bind test servers to `127.0.0.1:18080`, verify `/sys/class/drm/card1/device/mem_info_vram_used < 524288000` (`< 500 MiB`) before every GPU run, pass `--device Vulkan1` (or `HIP_VISIBLE_DEVICES=0` for HIP), and `export PATH="$PWD/.venv/bin:$PATH"` before `cmake --build build-vk`.
4. **ABBA & Toggle Discipline:** Every new kernel/fusion gets a `GGML_VK_DISABLE_*` toggle, focused `test-backend-ops -b Vulkan1` check, greedy/logprob parity check, and counterbalanced ABBA benchmark. Revert anything that regresses throughput, parity, or memory ceilings.
5. **Promotion Ceilings (`mistral5-nano-opt2-rc1`):**
   - **Gate 1:** Peak VRAM `< 32,300 MiB`, `0.0 MiB` swap delta, clean D3cold idle/wake across `1×64K`, `2×64K`, `1×256K`.
   - **Gate 2:** `test-backend-ops -b Vulkan1` 100% PASS on all modified ops (only documented pre-existing `MUL_MAT_ID_SHARED` flake allowed) + deterministic greedy parity.
   - **Gate 3:** Final `llama-bench` (`r=5`), `Qualify10` (`>= 9/10`), `Step 1B 16K` (vs `MXFP4` HIP), and `29K/58K/108K/200K` exact needle recall.
   - **Gate 4:** 60-minute guarded soak (`< 32,300 MiB` VRAM, `0.0 MiB` swap, `|drift| < 1%`, zero errors).

---

## 4. Ordered Phase 3 Tracks (`3A → 3B → 3C → 3D → 3E → 3F`)

### Track 3A — GDP/Graph Plumbing Fusion & Thinking-Truncation Control (Quickest High-ROI Wins)
1. **`3A-1` — Eliminate/Fuse `481` Tiny Plumbing Dispatches (`2.46 ms`, `13.7%` of verify step):**
   - Start by capturing a fresh `GGML_VK_PERF_LOGGER=1` trace + node-level graph dump of one NemoChonk `p=3` verify step on `90c8609f0`.
   - Target the big clusters in `llama.cpp/src/models/nemochonk.cpp` and `ggml/src/ggml-vulkan/ggml-vulkan.cpp`:
     - `CPY` (`128×`, `718 us`) + `CONT` (`32×`, `169 us`)
     - `CONCAT` (`96×`, `576 us`) + `PAD` (`64×`, `341 us`) + `FILL` (`64×`, `262 us`)
     - `GET_ROWS` (`65×`, `394 us`)
   - Fuse `PAD`/`FILL`/`CONCAT`/`CPY` into adjacent `SSM_CONV`, `GATED_DELTA_NET`, or `HC_READ_RMS_NORM` / `HC_WRITE_MIX` kernels where legal, or remove redundant tensor copies/views in graph construction.
   - **Target:** **`-1.2 to -1.8 ms` (`+7–11%` across both MTP and non-MTP)**.
2. **`3A-2` — Zero-Overhead `--reasoning-budget` + `--backend-sampling` & Truncation Dial-In:**
   - Currently `llama.cpp/common/sampling.cpp:573-577` disables `--backend-sampling` whenever `rbudget` is active (and line ~784 asserts `!gsmpl->rbudget`).
   - Adapt the `0031` (`31728b5ce`) lazy-validation pattern so GPU backend sampling remains active while `[THINK]` is below the budget threshold, switching to CPU/forced `[/THINK]` injection only at budget exhaustion (keeping `GGML_ASSERT` safety intact).
   - Run a controlled sweep on the **6 `LCB-Hard` problems + `lcb_medium_3720` + `Qualify10`** comparing:
     - `reasoning_effort=medium` (default template override, keeps full GPU sampling)
     - `--reasoning-budget {2048, 4096, 8192}` + `--reasoning-budget-message "\nThinking budget reached. Provide the final answer now.\n"`
     - Live sampling defaults (`temp=0.4, top_p=0.95, min_p=0.02, presence_penalty=0.2`) vs `temp=0.0`
   - **Deliverable:** Recommended production `llama-server` flags that eliminate regular empty-content truncations without hurting `LCB-Med`/`HEFix`/`Qualify10` accuracy.

### Track 3B — Expert-Grouped `n=2..4` IQ MoE Kernels (`5.22 ms`, `29.1%` bucket)
- Current `MMID_IQ_W32_RELU_SQR` (`2,741.5 us`) and `MOE_DOWN_SUM` (`2,480.2 us`) launch `grid.z = n_tok` (`3` independent slices on `dmax=2`), fetching shared active expert weights from GDDR6 **2–3× redundantly**.
- Implement Wave32 **expert-grouped** `n_tok=2..4` kernels for `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, and `IQ2_S` (using `Qwen4_35B_A3B Optimization/patches/0069*` as a read-only pattern reference if helpful, plus a clean `GGML_VK_DISABLE_IQ_MOE_GROUPED` toggle):
  - Coalesce/group `(tok, slot)` pairs sharing the same `expert_id` so each active expert weight block is loaded **once** from GDDR6 and dotted against all matching tokens in registers.
  - Guard all fast-paths with `ctx->num_additional_fused_ops == 0` when intercepting bare `MUL_MAT_ID` (lesson from Phase 2 commit `90c8609f0`!).
- Re-run canonical MTP sweep `dmax=1..4` (`p_min=0.0`) to check if **`dmax=3`** flips ahead of `dmax=2`!
- **Target:** **20–35% less MoE GDDR6 traffic (`+8–14%` MTP `t/s`, targeting `160+ t/s`)**.

### Track 3C — `N=3..4` Fast Dense Matvec, GDP Small-Matvec Fusion & Wave32 `F32` Router (`5.04 ms` + `1.01 ms` buckets)
- Patch `0004` (RDNA4 zero-spill `q8_1` midbatch matvec) currently starts at `N=5..12`, missing our `N=3` (`dmax=2`) and `N=4` (`dmax=3`) verify sweet spot.
- Extend/tune Wave32 `q8_1` matvec for `N=3..4` covering:
  - `Q5_K` dense projections (`m=3072, 4096, 4608` — `~2.89 ms`)
  - `Q4_K` (`m=9216, 12288` — `~1.30 ms`)
  - `Q6_K` (`m=1536, 3072` — `~0.97 ms`)
- Fuse small GDP `q8_0` gate/alpha/beta projections (`m=24, 72, 256` — `~0.42 ms` + launch overhead) and add a Wave32 `F32` router matvec (`m=512, k=3072` — `0.46 ms`).
- Audit `HC_READ_RMS_NORM` (`101 × 9.95 us = 1.01 ms`) to reduce per-dispatch latency or fuse into downstream matvec input staging.
- **Target:** **`-0.8 to -1.4 ms` (`+5–8%`)**.

### Track 3D — Target Verifier LM-Head (`Q5_K`, `m=262144`) & Dynamic MTP Draft Depth
- **`3D-1` — Target LM-Head (`Q5_K`, `m=262144`, `k=3072`):**
  - Tune Wave32 row-tiling for `Q5_K` `m=262144, n=3..4` (amortizing `x` loads across verify tokens).
  - Test skipping full-vocab logit materialization where backend greedy argmax suffices (zero-copy single-token D2H).
  - **Target:** **`-0.5 to -1.0 ms` per verify step (`+3–6%`)**.
- **`3D-2` — Dynamic MTP Draft Depth:**
  - Add an adaptive draft-depth controller (`--spec-draft-adaptive`, default off until ABBA-proven) that drafts `d=3..4` when rolling acceptance `> 75%` (code edits, JSON, boilerplate) and backs off to `d=1..2` during uncertain reasoning.

### Track 3E — Quality/Quant Co-Design (Optional Selective `IQ1_S → IQ2_XXS` Upgrade)
- On `1×64K`, `UD-IQ2_XXS` has **`4,407 MiB` of free VRAM headroom** (`27,893 / 32,300 MiB`).
- Create a **NEW** experimental GGUF (e.g., `/home/<user>/Models/mistral5-nano/experimental/NemoChonk-Nano-95B-A7B-NoIQ1S.gguf` — check disk free first; NEVER overwrite existing GGUFs!) that upgrades **only the `13 IQ1_S` expert tensors** to `IQ2_XXS` (or `IQ2_XS`), targeting `~+1.5–1.8 GiB` VRAM (`~29.5 GiB` on `1×64K`, `~2.8 GiB` under ceiling).
- Re-run `harness/phase1_hard_quality_gate.py` (`max_tokens=16384`) and `1×64K` / `2×64K` VRAM checks to test whether eliminating `IQ1_S` cuts thinking chain length and closes the `LCB-Hard` gap vs `MXFP4` HIP while staying 100% all-VRAM.
- Also evaluate `UD-IQ2_XS` if downloaded/available and `< 32,300 MiB`.

### Track 3F — Full 4-Gate Certification, Patch Export & Release
1. Run all 4 gates (`1×64K`, `2×64K`, `1×256K` + D3cold; full `test-backend-ops -b Vulkan1` + greedy parity; final `llama-bench r=5` + `Qualify10` + `Step 1B 16K` + `29K/58K/108K/200K` needles; 60-min guarded soak).
2. Export full patch series `git -C llama.cpp format-patch a5377922fc65d365f423e58a6999dbbfddbda2bd..HEAD -o ../patches/` and verify sequential `git am` replay on a clean temp worktree.
3. Write `handoff/PHASE3_REPORT.md` + `runs/phase3/MANIFEST.json` (do NOT commit any `bin_base/` directories!).
4. Commit & push `origin/main`, tag & push **`mistral5-nano-opt2-rc1`**, verify `card1` VRAM idle (`< 500 MiB`), and present an updated proposed (unapplied) `llama-swap` / LiteLLM / Hermes cutover diff.

---

## 5. Known Pitfalls from Phase 2

- **`ctx->num_additional_fused_ops == 0` guard:** Any fast-path intercepting `GGML_OP_MUL_MAT_ID` inside `ggml_vk_mul_mat_id()` MUST check `ctx->num_additional_fused_ops == 0` so it does not hijack upstream `MUL_MAT_ID+ADD_ID+MUL` fusions (Phase 2 commit `90c8609f0` caught and fixed this in `MUL_MAT_FUSION`).
- **Absolute `RUNPATH` in copied binaries:** Binaries copied out of `build-vk/bin/` embed an absolute `RUNPATH` to `build-vk/bin/`. Always copy `lib*.so*` alongside executables AND pass explicit `LD_LIBRARY_PATH`.
- **Mistral `last_user_pos == -1`:** Mistral 5 Nano's template has no `message_delimiters`, so `spans.last_user_message_pos()` returns `-1` (Phase 2 commit `86eda0cdb` added a `slot.task->n_tokens() >= 4096` fallback).
- **`IQ1_S` signed ternary grid in GLSL:** Use `const int grid = int(iq1s_grid[...])` so `bitfieldExtract` sign-extends `{-1, 0, 1}` rather than zero-extending `{0, 1, 3}`.
- **Server CLI flags:** `--draft-max` / `--draft-p-min` were removed; use `--spec-draft-n-max` / `--spec-draft-p-min`. `--no-backend-sampling` does not exist (backend sampling is off by default; enable via `--backend-sampling`).
- **HIP `LD_LIBRARY_PATH`:** Always use `build_env("hip")` from `scripts/phase0_common.py` (includes `{ROCM_PREFIX}/lib:{ROCM_PREFIX}/lib/llvm/lib`) to avoid `libhipblas.so.3` `rc=127`.
- **Pre-existing upstream flake:** `MUL_MAT_ID_SHARED(type=q4_K,n=1,skip=0,type_dst=bf16)` intermittently fails with `[SWIGLU] NaN` (unrelated to NemoChonk; documented in `runs/phase2/track2a/mul_mat_id_shared_note.txt`).
- **Repo hygiene:** Remove temporary `bin_base/` dirs before `git add` so shared libraries are never committed into `runs/phase3/`.
- **SSH quoting:** Never nest escaped double quotes inside Python f-strings inside `ssh '...'`; stream files via `ssh disiri 'cat > path' << 'EOF'`.
