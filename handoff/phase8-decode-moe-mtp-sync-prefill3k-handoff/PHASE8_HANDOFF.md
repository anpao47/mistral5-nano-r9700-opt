# Phase 8 Handoff — `mistral5-nano-opt7` (Tracks `8A → 8B → 8C → 8D → 8E`)

This handoff continues the Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) optimization campaign on **DISIRI** (`AMD Radeon AI PRO R9700`, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`) from the certified, **live-deployed `mistral5-nano-opt6-rc1`** baseline (`0fd8793`).

1. **Track 8A — Decode MoE, MTP Draft & Sync Barrier Reduction (`159.5 → 165–170+ t/s`):** Profile the external MTP draft step + `n=1..3` `mmid_iq_w32` decode kernels, batch-share `IQ2_*` weight loads across verify columns, test heterogeneous `Q+K+V` triple-projection fusion atop `7B-2`, and reduce the `~585` graph-level `ggml_vk_sync_buffers` barriers via finer-grained tensor hazard tracking.
2. **Track 8B — Prefill `BF16NoIQ1S > 3,020+ pp` (`3,120+` Stock):** `BK=32` in-register `IQ2_*` unpack/LUT optimization for `MUL_MAT_ID` coopmat1 (strictly `<= 28 KB` LDS — never `BK=64`!) + fused MoE down-projection weighted accumulation on prefill.
3. **Track 8C — Sub-95 ms Concurrent ITL Tuning:** Sweep `--prefill-itl-target-ms {80, 90, 100}` × `--prefill-itl-min-chunk {32, 48, 64}` on `2×64K` `BF16NoIQ1S` & stock targeting `< 95 ms` `conc_16k/32k` p99 with `< 3%` `dual_32k` wall overhead.
4. **Track 8D — Local Upstream PR Bundle Refresh & Rebase Feasibility (STRICTLY LOCAL):** Add optional standalone local patch bundles under `upstream-prep/` (`03_mmid_act_epilogue` from `7C-2b`, `04_hc_fused_q8_1` from `7B-1`) verified with `git apply --check` on `a5377922`, plus a read-only rebase dry-run report if latest upstream `ggml-org/llama.cpp` is fetched locally. **NO upstream push, NO PR/Draft PR!**
5. **Track 8E — Certification (Gates 1–4 incl. 60-min Soak), Patch Export + `git am --3way` Verify, Tag `mistral5-nano-opt7-rc1`, Report & Push.**

---

## 1. Starting Baseline (`mistral5-nano-opt6-rc1`, Live on `llama-swap`)

- **Host:** `DISIRI` (`ssh -o BatchMode=yes disiri ...`)
- **Outer repo:** `/home/<user>/Projects/mistral5-nano-r9700-opt` (`origin` `git@github.com:anpao47/mistral5-nano-r9700-opt.git`, `main` @ `0fd8793`, annotated tag `mistral5-nano-opt6-rc1`)
- **`llama.cpp`:** `/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp` branch `mistral5-nano-opt6` @ `f1f4fb51fca48d38f985562079474d4d53bc5cf9` (**40 patches** off `a5377922fc65d365f423e58a6999dbbfddbda2bd`, exact tree SHA **`de1b86a554f15d6a014cf418ac120d6da5075679`**) — create local branch **`mistral5-nano-opt7`** off `f1f4fb51f`.
- **Frozen live `llama-swap` binaries (DO NOT MODIFY):** `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt6-rc1/bin/` (`llama-server` + `lib*.so*`).
- **Frozen Phase 6 rollback binaries (DO NOT MODIFY):** `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt5-rc1/bin/`.
- **Live `llama-swap` config backup:** `/home/<user>/.config/llama-swap/config.yaml.bak-pre-opt6-rc1`.
- **Live `llama-swap` entries (`fleet-inference.service`, Tailscale `:8000`):**
  - `mistral5-nano-coder` (alias `mistral5_nano_opt6_2x64k`, `deep-coder`): `2×64K -b 1024 -ub 1024`, `--prefill-itl-target-ms 100 --prefill-itl-min-chunk 64`, `--spec-mtp-lookup-min 12 --spec-mtp-lookup-max 28`, `--spec-draft-n-max 2 --spec-draft-p-min 0.0`, `BF16NoIQ1S`.
  - `mistral5-nano-256k` (alias `mistral5_nano_opt6_1x256k`): `1×256K -b 1024 -ub 1024`, stock `UD-IQ2_XXS`.
- **Models on disk (read-only):**
  - Promoted default: `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf` (`27.243 GiB`, `0 IQ1_S`)
  - Stock (read-only): `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`24.922 GiB`)
  - Phase 5 rollback anchor (untouched): `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4Edge6.gguf` (`27.946 GiB`)
  - External MTP (read-only): `/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.3 GiB`)
  - Default `DVM3`: `/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin`
- **Existing Phase 7 Kill Switches (all verified PASS in Gate 2):**
  - `GGML_VK_DISABLE_QKV_CONCAT_64=1` (`7A-1`, `c58949d8d`)
  - `GGML_VK_DISABLE_PREFILL_CONV_NOCOPY=1` (`7C-1`, `8cd6bd351`)
  - `GGML_VK_DISABLE_FUSED_Q8_1=1` (`7B-1`/`7B-1b`, `8b811aa5f`/`18c2bdfe9`)
  - `GGML_VK_DISABLE_MMID_ACT_FUSE=1` (`7C-2b`, `1265cdce0`)
  - `GGML_VK_DISABLE_DECODE_MULTI_PROJ=1` (`7B-2`, `f1f4fb51f`)
- **Existing Track `7D` Local Upstream Bundles (verified `git apply --check` rc=0 on `a5377922`):**
  - `upstream-prep/01_gdn_nom1_coopmat1/` (`6B-3` — PR #1 candidate)
  - `upstream-prep/02_mmid_small_n_selector/` (`6B-1` — PR #2 candidate)
  - `upstream-prep/apply_check_verify.json`

### Certified Phase 7 (`opt6-rc1`) Baseline Table vs Phase 8 (`opt7`) Targets

| Metric | Phase 7 Stock (`opt6-rc1`) | **Phase 7 `BF16NoIQ1S` (`opt6-rc1`)** | Phase 8 Target (`opt7`) |
|---|---:|---:|---:|
| `llama-bench d=0 pp512 / pp1024 / pp2048` | **`2,418 / 2,984 / 3,043`** | `2,347 / 2,931 / 2,944` | **`BF16 >= 3,020+`**, stock **`>= 3,120+`** (**8B**) |
| `llama-bench d=0 tg128` | `118.48` | `117.36` | **`>= 121–124 t/s`** (**8A**) |
| `llama-bench d=8192 pp1024 / pp2048 / tg128` | `2,789 / 2,740 / 113.3` | `2,712 / 2,668 / 112.5` | `>= 2,850 pp / >= 115 tg` |
| **`canon5` warm MTP** (`dmax=2`, `-np 1`) | `157.24 t/s` (`acc 0.659`) | **`159.46 t/s` (`acc 0.6782`)** | **`>= 165–170+ t/s`** (**8A**) |
| `code_edit_spec` (`min=12, max=28`) | **`415.57 t/s`** | `367.48 t/s` | `>= 420+ / >= 375+ t/s` |
| `2×64K conc_16k / conc_32k` ITL p99 (`mc=64`) | `101.2 / 100.9 ms` | `104.8 / 103.9 ms` | **`< 95 ms` p99** (**8C**) |
| `2×64K dual_32k` wall (`mc=64`) | **`26.094 s`** | **`26.574 s`** | `< 3%` overhead vs `opt6` |
| `hermes_cache` cold 5.6K / warm | `3,213.6 / 103.0 ms` | `3,261.5 / 103.3 ms` | hold or faster |
| `Step 1B 16K` (`BF16NoIQ1S`) | — | **`20/20 @ 153.02`** (`0` trunc) | **hold `20/20`** |
| `qwen4_qualify10` | `10/10 @ 157.52` | **`10/10 @ 159.92`** | **hold `10/10`** |
| `spb40` (`BF16NoIQ1S`) | — | `39/40` (`0` trunc, `100.81`) | **hold `>= 39/40`** |
| `Qualify10` (`BF16NoIQ1S`) | — | `7/10 @ 1024`, **`9/10 @ 4096`** | **hold `>= 9/10 @ 4096`** |
| `2×64K` Peak VRAM / Swap | `28,747.1 MiB / 0.0` | `31,123.1 MiB / 0.0` | **`< 32,300 MiB / 0.0`** |
| 60-min Soak (`3,605 s`) | — | `2,386 req / 0 err / -0.191% / 31,595.5 MiB` | **`0 err, |drift| < 0.5%`** |

---

## 2. Hard Invariants

1. **NEVER modify:**
   - `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt6-rc1/` (frozen live binaries!)
   - `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt5-rc1/` (rollback anchor!)
   - `/home/<user>/.config/llama-swap/config.yaml` and `/home/<user>/.config/llama-swap/config.yaml.bak-pre-opt6-rc1`
   - `fleet-inference.service`
   - `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/`, `mxfp4/`, `qwen4-35b-a3b/`, `BF16NoIQ1S`, `MXFP4Edge6`
   - `/home/<user>/Projects/Qwen4_35B_A3B Optimization/`, `/home/<user>/Projects/DISIRI_MODEL_OPTIMIZATION/`
   - `runs/phase0..7/`, `harness/phase1_hard_quality_gate.py`, or OS drivers.
   - Write any temporary custom quants strictly to `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/`.
2. **NO external upstream pushes or PRs:** Never push to external `llama.cpp` remotes; NEVER open a GitHub PR or Draft PR (`ggml-org/llama.cpp` 1-PR limit includes drafts).
3. **GPU & repo hygiene:** Bind test servers to `127.0.0.1:18080`, verify `card1` VRAM `< 500 MiB` (`524288000` bytes) before every GPU run, pass `--device Vulkan1`, `export PATH="$PWD/.venv/bin:$PATH"` before `cmake --build build-vk`, keep peak VRAM `< 32,300 MiB` and `0.0 MiB` swap delta, use `pkill -x llama-server` (never `pgrep -f`/`pkill -f`), delete temporary `.log` files and `/tmp/phase8_*` dirs, and never commit `bin_base/`, `builds/`, GGUFs, or bulky `.log` files.
4. **Do NOT retry reverted/failed approaches** listed in Section 4 and `state_phase8.json`.

---

## 3. Execution Tracks (`8A → 8B → 8C → 8D → 8E`)

### Track 8A — Decode MoE, MTP Draft Profiling & Barrier Reduction (`159.5 → 165–170+ t/s`)
- **`8A-1` (Per-Verify-Round Latency Budget):**
  - Profile both the **external MTP draft forward pass** (`mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` + host `draft-mtp` overhead per round) and the **`n=1..3` MoE `mmid_iq_w32` decode kernels** (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`) using `GGML_VK_PERF_LOGGER=1` and `GGML_VK_SYNC_LOGGER=1`.
  - Save full breakdown to `runs/phase8/track8a/decode_verify_budget.json`.
- **`8A-2` (MoE Verify Batching & Heterogeneous `Q+K+V` Fusion):**
  - Optimize `mmid_iq_w32` (`mul_mat_vec_id_iq_w32.comp`) for `n=1..3` verify batches by sharing weight unpack / LUT loads across active columns for the same routed expert (keep `5/5` bit-exact parity or `<= 0.001% RMS Δp`, toggle `GGML_VK_DISABLE_MMID_IQ_BATCH=1`).
  - Evaluate extending `7B-2` (`mul_mat_vecq_dual_q5_k.comp`) into a heterogeneous 3-projection **`Q+K+V` (`q5_K` + `q4_K` + `q5_K`) single-dispatch kernel** matching `BLOCK_SIZE = device->subgroup_size` (Wave64 on R9700 for bit-exact reduction order!) while keeping `GDP_QKV_CONV_SILU` **`32/32` intact** (toggle `GGML_VK_DISABLE_DECODE_QKV_TRIPLE=1`).
- **`8A-3` (Fine-Grained Graph Sync Barrier Reduction):**
  - Currently `~585` graph-level `ggml_vk_sync_buffers` barriers fire at `n=1` decode because `unsynced_nodes_read/written` flush conservatively. Implement finer-grained tensor hazard tracking (only syncing when an overlapping buffer actually collides, toggle `GGML_VK_DISABLE_FINE_SYNC=1`).
  - Verify `test-backend-ops -b Vulkan1 -o MUL_MAT,MUL_MAT_ID`, `5/5` parity (`dmax=0` & `dmax=2`), warm ABBA (`tg128`, `pp1/2/3`, `canon5` stock & `BF16NoIQ1S`).

### Track 8B — Prefill `BF16NoIQ1S > 3,020+ pp` (`3,120+` Stock)
- **`8B-1` (`BK=32` In-Register `IQ2_*` Fast Unpack):**
  - **Do NOT retry `BK=64`** (hit >32 KB LDS wall in `7C-2`). Optimize `IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ1_S` unpacking at `BK=32` keeping LDS strictly `<= 28 KB` (toggle `GGML_VK_DISABLE_MMID_IQ_FAST_UNPACK=1`). Verify `test-backend-ops -o MUL_MAT_ID`, KLD vs default, and warm ABBA `pp512/1024/2048`.
- **`8B-2` (Prefill MoE Down-Projection Weighted Accumulation Fusion):**
  - Profile the `MUL_MAT_ID` down-proj + router weight `MUL` + expert `ADD` chain at `pp1024`; fuse where safe without hurting occupancy or KLD (`GGML_VK_DISABLE_MMID_DOWN_SUM_PREFILL=1`).

### Track 8C — Sub-95 ms Concurrent ITL Scheduler Sweep
- Sweep `--prefill-itl-target-ms {80, 90, 100}` × `--prefill-itl-min-chunk {32, 48, 64}` on `2×64K` `BF16NoIQ1S` and stock using `bench_concurrent_itl.py`.
- Target: **`conc_16k/32k` ITL p99 `< 95 ms`** with `< 3%` `dual_32k` wall-time overhead vs `opt6-rc1` (`26.094 / 26.574 s`). Save to `runs/phase8/track8c/itl_sweep.json`.
- Also verify `FUSED_QKV_CONCAT` still covers `min_chunk` if lowering below `64` (note `7A-1` gate is `64`).

### Track 8D — Local Upstream PR Bundle Refresh & Rebase Feasibility (STRICTLY LOCAL)
- **Zero upstream pushes, zero GitHub PRs or Draft PRs.**
- Add standalone local patch bundles verified with `git apply --check` on `a5377922fc65d365f423e58a6999dbbfddbda2bd`:
  - `upstream-prep/03_mmid_act_epilogue/` (`7C-2b`, `1265cdce0`) + `PR_DESCRIPTION.md`
  - `upstream-prep/04_hc_fused_q8_1/` (`7B-1`/`7B-1b`, `8b811aa5f`+`18c2bdfe9`) + `PR_DESCRIPTION.md`
- Optionally run a read-only rebase dry-run report (`runs/phase8/track8d/rebase_feasibility.md`) if latest upstream `ggml-org/llama.cpp` is fetched locally (do not overwrite `mistral5-nano-opt7`).

### Track 8E — Certification, Patch Export, Report, Tag & Push
- **Gate 1:** VRAM & swap ceiling (`stock_{1x64k,2x64k,1x256k}`, `promoted_{1x64k,2x64k}` all `< 32,300 MiB`, `0.0` swap).
- **Gate 2:** Full `test-backend-ops test -b Vulkan1` (only known upstream `MUL_MAT_ID_SHARED q4_K n=1 skip=0 bf16` flake allowed; strip ANSI when checking!) + toggle checks for all Phase 7 & Phase 8 `GGML_VK_DISABLE_*` flags.
- **Gate 3:** Full certified suite (`llama-bench -r 5 d=0/8192`, `canon5`, `code_edit_spec`, `hermes_cache`, `bench_concurrent_itl.py mc=64/128` + winning Track 8C setting, `qwen4_qualify10`, `Step 1B 16K`, `spb40`, `Qualify10 @ 1024 & 4096`).
- **Gate 4:** 60-min (`3600 s`) guarded soak on `BF16NoIQ1S` `2×64K` (`0` err, `|drift| < 0.5%`, `< 32,300 MiB`, `0.0` swap, idle `< 500 MiB`).
- Export `patches/0001..00XX-*.patch` off `a5377922fc65d365f423e58a6999dbbfddbda2bd..mistral5-nano-opt7` and verify `git am --3way` exact tree SHA match (`runs/phase8/track8e/patch_replay_verify.json`).
- Write `handoff/PHASE8_REPORT.md` (with proposed UNAPPLIED `llama-swap` diff) + `runs/phase8/MANIFEST.json`, clean logs/temp dirs, commit & push `origin main` + annotated tag `mistral5-nano-opt7-rc1`, confirm R9700 idle `< 500 MiB`.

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
- **Phase 6 `6C-1b`:** `matvec_midbatch_q8_1 q4_K/q5_K/q6_K n=1..4` (`96` vs `48` VGPRs, broke fusion, regressed `tg128/pp2/pp3`).
- **Phase 7 `7A-2`:** `candI`/`candJ`/`candK` BF16/IQ3_S/MXFP4 grafts on top of `BF16NoIQ1S` (`blk.8`/`blk.9` upgrades consistently lowered MTP `acc_rate` `0.6782 → 0.6474–0.6624`; `candK` exceeded `32,000 MiB`).
- **Phase 7 `7C-2`:** `BK=64` `MUL_MAT_ID` coopmat1 (LDS > 32 KB slashed occupancy on RDNA4 Wave32 `128×32`, regressing `MUL_MAT_ID` `+10.1%` stock / `+14.2%` `BF16NoIQ1S`).
- **Phase 7 `7B-3`:** MTP `dmax=3` (`p_min=0.0/0.05/0.10`: `149.05–149.44 t/s`, `acc 0.5423` vs `dmax=2` `159.15 t/s`, `acc 0.6782`) and coding-calibrated `DVM3` (`-0.02%` neutral).
