# Phase 10 Handoff — `lm_head` Screening, Verify Deduplication, Infinity-Cache Speculative Draft, & Sparse `ReLU²` `w2` (`mistral5-nano-opt9`)

**Target host:** DISIRI (`ssh -o BatchMode=yes disiri ...`, AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `64 MiB` Infinity Cache)  
**Starting baseline:** Certified **`mistral5-nano-opt8-rc1`** (`llama.cpp` `017e0de75`, **48 patches**, exact tree SHA `8fa39b70b7defaf4a348f0a51f5d0cc5504bb8a4`)  
**Target branch / tag:** `llama.cpp` branch **`mistral5-nano-opt9`** off `017e0de75` → outer repo annotated tag **`mistral5-nano-opt9-rc1`**

---

## 0. High-Level Track Order

1. **Track 10A — Lossless 2-Stage 1-Bit Coarse-to-Fine 262K Target `lm_head` (`output.weight` `q5_K`, `GGML_VK_DISABLE_LMHEAD_SCREEN=1`):**
   - Port Aktor Lab `Wave-2` (`b95c6b305`) coarse-to-fine greedy screening (`+108 MiB` 1-bit sign + FP16 L1-scale shadow, top-48/2,048 blocks = `6,144` exact `q5_K` rows/token = `2.34%` of vocab).
   - Auto-bypass to exact full `output.weight` for non-greedy sampling, penalties, logit bias, grammar, explicit logits/logprobs, or `T > 8`.
   - **Targets:** `tg128 >= 129–131 t/s` (`+7–8%`), `canon5 >= 167–169 t/s` (`+4%`), `5/5` bit-exact greedy parity (`d0`/`d2`, stock & `BF16NoIQ1S`).
2. **Track 10B — On-Device Verify-Window Expert Deduplication (`T=2..6`, `GGML_VK_DISABLE_MMID_VERIFY_DEDUP=1`):**
   - `10B-1`: First profile unique-expert counts per layer at `T = 3, 4, 5` on `canon5` (proceed to `10B-2` only if pair reduction `>= 20%`).
   - `10B-2`: Adapt Strata `25e8ab62c` (`ncx_hip_experts_dedup.cuh`) Wave32 1-wave on-device grouper (`np <= 80`, zero host sync) + scalar-accumulator dedup `mmid_iq_w32` (loads each unique expert once across `1..4` tokens, eliminating Phase 8 `8A-2a` VGPR bloat while keeping bit-exact K-order).
3. **Track 10C — Speculative Decoding & Infinity-Cache Draft Proxy (`GGML_VK_DISABLE_MTP_FULL_ACCEPT_SKIP=1`, `GGML_VK_DISABLE_DRAFT_PROXY_HEAD=1`):**
   - `10C-1`: Audit `llama_memory_recurrent` / GDN rollback on full-accept verify rounds (`~45%` of `dmax=2` steps at `acc=0.6782`) and skip redundant state copy/restore (`2fd1fd7ab`).
   - `10C-2`: `15.5 MiB` `16,384` base + `512` dynamic context 2-bit proxy draft head (`3f5560e1c`) fitting **100% inside R9700's `64 MiB` Infinity Cache** (vs `66 MiB` static `DVM3` `32K` `q5_K` overflowing L3 on every draft step).
   - `10C-3`: Hybrid `MTP + SuffixDrafter::propose_after` lookup in the same verify window + confidence-gated adaptive depth `1..4` (renewal-reward gating against measured `verify_cost(k+1) - verify_cost(k)`).
4. **Track 10D — `85.6%`-Sparse `ReLU²` Column-Major `w2` (`MOE_DOWN_SUM`, `GGML_VK_DISABLE_SPARSE_W2=1`) + `@lasse_ai` Dead-Neuron Zeroing/Permutation:**
   - `10D-1`: Measure live `ReLU²` intermediate activation sparsity across all 28 MoE layers; build additive candidate GGUF `BF16NoIQ1S-SparseW2.gguf` (NEVER modify frozen `BF16NoIQ1S` or `ud-iq2-xxs`) with: (a) zeroed `1,272,835` dead `w1` rows, (b) per-expert tail permutation placing all dead `w2` columns at the end, and (c) column-major `[768, 4096, 512]` `ffn_down_exps` (`768 = 3×256` exact super-block multiple). Gate on PPL + `qwen4_q10` quality.
   - `10D-2`: Zero-LDS, zero-barrier warp-ballot sparse column-major `MOE_DOWN_SUM` (`subgroupBallot` + `findLSB`, `0` extra VRAM); verify `pp1024` transposed `coopmat1` prefill does not regress.
   - `10D-3` (optional): Per-expert ragged-`K` compaction (`~500 MiB` VRAM reclaim) — test whether `BF16NoIQ1S-SparseW2 1×256K` drops below the `32,300 MiB` ceiling (currently `32,616.1 MiB` on `BF16NoIQ1S`).
5. **Track 10E — Certification (Gates 1–4 incl. 60-min Soak), Patch Export + `git am --3way` Verify, Stage `builds/mistral5-nano-opt9-rc1/bin/`, Tag `mistral5-nano-opt9-rc1`, Report & Push.**

**Combined stretch target (stacked `10A + 10B + 10C + 10D`):** `tg128 >= 138–142+ t/s`, `canon5 >= 190–210+ t/s`, `BF16NoIQ1S-SparseW2 1×256K` fitting `< 32,300 MiB` if `10D-3` succeeds.

---

## 1. Starting Baseline (`mistral5-nano-opt8-rc1`)

- **Host:** DISIRI (`ssh -o BatchMode=yes disiri ...`, AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `64 MiB` Infinity Cache, `59.2 GiB` usable RAM)
- **Outer repo:** `/home/<user>/Projects/mistral5-nano-r9700-opt` (`origin` `git@github.com:anpao47/mistral5-nano-r9700-opt.git`, `main` @ `211a3ab`, annotated tag **`mistral5-nano-opt8-rc1`**)
- **`llama.cpp`:** `/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp` branch `mistral5-nano-opt8` @ **`017e0de755f7b2f1ca152d659163b3f061e125e1`** (**48 patches** off `a5377922fc65d365f423e58a6999dbbfddbda2bd`, exact tree SHA **`8fa39b70b7defaf4a348f0a51f5d0cc5504bb8a4`**) — create local branch **`mistral5-nano-opt9`** off `017e0de75`.
- **Staged Phase 9 binaries (DO NOT MODIFY):** `builds/mistral5-nano-opt8-rc1/bin/` (`llama-server` + `lib*.so*`).
- **Frozen live `llama-swap` binaries (DO NOT MODIFY):** `builds/mistral5-nano-opt7-rc1/bin/` (rollbacks: `builds/mistral5-nano-opt6-rc1/bin/`, `builds/mistral5-nano-opt5-rc1/bin/`).
- **Live `llama-swap` config (DO NOT MODIFY):** `/home/<user>/.config/llama-swap/config.yaml` (`fleet-inference.service`, `http://<DISIRI_HOST>:8000`; backups `.bak-pre-opt7-rc1`, `.bak-pre-opt6-rc1`).
  - `mistral5-nano-coder`: `BF16NoIQ1S`, `2×64K`, `--prefill-itl-target-ms 80 --prefill-itl-min-chunk 32`, `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 28`.
  - `mistral5-nano-256k`: stock `UD-IQ2_XXS`, `1×256K`, same ITL/MTP flags.
- **Models on disk (read-only):**
  - Promoted default: `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf` (`27.243 GiB`, `0 IQ1_S`)
  - Stock: `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`24.922 GiB`)
  - MXFP4 reference: `/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`50 GiB`)
  - External MTP: `/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.3 GiB`)
  - Default `DVM3`: `profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin`
- **Track 9C driver & upstream status:**
  - `mesa-vulkan-drivers=26.2.4-1ubuntu1~26.04.1`, `libvulkan1=1.4.341.0-1`, Vulkan API `1.4.354`.
  - `VK_KHR_cooperative_matrix`: **`true` (spec v2)**; `VK_EXT_cooperative_matrix_maintenance1`: **`false`**.
  - Rebase dry-run of all **48/48** commits onto `origin/master` (`38551e82b479a0275da98c5593b78124f5cd8593`, 40 ahead of `a5377922`): **CLEAN (`0` conflicts, `0` Vulkan overlaps, `9` non-Vulkan overlaps)**; `4/4` `upstream-prep/01..04` patches pass `git apply --check`.
- **Active Kill Switches (All 10/10 Verified in Phase 9 Gate 2):**
  - Phase 7/8 (8): `GGML_VK_DISABLE_QKV_CONCAT_64=1`, `GGML_VK_DISABLE_PREFILL_CONV_NOCOPY=1`, `GGML_VK_DISABLE_FUSED_Q8_1=1`, `GGML_VK_DISABLE_MMID_ACT_FUSE=1`, `GGML_VK_DISABLE_DECODE_MULTI_PROJ=1`, `GGML_VK_DISABLE_DECODE_QKV_TRIPLE=1`, `GGML_VK_DISABLE_FINE_SYNC=1`, `GGML_VK_DISABLE_MMID_DOWN_SUM_PREFILL=1`.
  - Phase 9 (2): `GGML_VK_DISABLE_MMID_W32_OPT=1` (`d2bd9e5ca`), `GGML_VK_DISABLE_MOE_DOWN_OPT=1` (`017e0de75`).

### Certified Phase 9 (`opt8-rc1`) Baseline Table

| Metric | Certified Phase 9 (`opt8-rc1`) |
|---|---:|
| `llama-bench d=0` stock `pp512 / pp1024 / pp2048 / tg128` | **`2,444.53 / 3,055.55 / 3,070.04 / 121.44`** |
| `llama-bench d=0` `BF16NoIQ1S` `pp512 / pp1024 / pp2048 / tg128` | **`2,367.98 / 2,953.28 / 2,966.92 / 120.15`** |
| `llama-bench d=8192` stock `pp512 / pp1024 / pp2048 / tg128` | **`2,425.58 / 2,808.37 / 2,760.69 / 115.84`** |
| `llama-bench d=8192` `BF16NoIQ1S` `pp512 / pp1024 / pp2048 / tg128` | **`2,335.44 / 2,731.29 / 2,678.62 / 114.72`** |
| `canon5` warm MTP (`dmax=2, -np 1`) stock / `BF16NoIQ1S` (`acc`) | **`160.02 (0.6590)` / `161.50 (0.6782)`** |
| `code_edit_spec` stock / `BF16NoIQ1S` (`12/12` SHA-256 bit-exact to P8) | **`419.88` / `368.01 t/s`** |
| `2×64K (t=80,mc=32)` ITL p99 `c16/c32` stock / `BF16NoIQ1S` (`dual_32k`) | **`79.0/77.9 ms (26.005 s)` / `81.3/80.6 ms (26.476 s)`** |
| `stock_q10` / `promoted_qwen4_q10` | **`10/10 (159.75)` / `10/10 (162.16 t/s)`** |
| `Step 1B 16K` (`BF16NoIQ1S`) | **`20/20` (`trunc=0`, `155.14 t/s`, `726.83 s`)** |
| `spb40` (`BF16NoIQ1S`, 2-conc) | **`40/40` (`trunc=0`, `104.99 t/s`, `198.29 s`)** |
| `Qualify10 @ 1024` (`BF16NoIQ1S`) | **`7/10` (`162.95 t/s`, `t07,t09 PASS @ 4096`)** |
| Gate 1 max required VRAM / swap (`promoted_1x256k` info) | **`31,595.4 MiB` / `0.0 MiB`** (`32,616.1 MiB` info) |
| Gate 2 `test-backend-ops -b Vulkan1` / kill switches | **`28,238/28,239` (`known_flake_only=True`*) / `10/10`** |
| Gate 4 60-min soak (`BF16NoIQ1S 2×64K t=80,mc=32`) | **`2,413 req / 0 err / -0.256% drift / 31,147.4 MiB / 0.0 swap / 57.1 MiB idle`** |

\*Pre-existing random upstream flake `MUL_MAT_ID_SHARED(type=q4_K,n=1,skip=0,type_dst=bf16)` SWIGLU NaN (verified ON `1/3` pass vs OFF `2/3` pass / `1/3` fail).

---

## 2. External Research Anchors (Verified Pre-Phase-10)

### A. `@lasse_ai` Dead-Neuron Audit (`https://x.com/lasse_ai/status/2134894635579310590`)
Exhaustively verified read-only across all **28 routed MoE layers (`58,720,256` neurons)** of DISIRI's local `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`:
- **Total dead `w2` (`ffn_down_exps`) columns:** **`1,272,835 / 58,720,256` (`2.168%`)** (vs `@lasse_ai` sampled `177K / 8.36M`).
- **Top 8 MoE layers (`blk.03..blk.12`) hold `93.83%`** (`1,194,262`) of all dead neurons:
  - Peak layer `blk.03` (HF `L05`): **`18.082%`** (`379,214 / 2,097,152`); **`E128 = 21.85%`** (exact match to 0.01%); worst expert **`E287 = 79.35%`** (`3,250 / 4,096`).
  - `blk.04` (`6.025%`), `blk.05` (`8.885%`), `blk.07` (`9.863%`), `blk.08` (`3.057%`), `blk.09` (`2.653%`), `blk.10` (`6.486%`), `blk.12` (`1.895%`).
  - `blk.13..blk.22`: `0.16%–0.90%`; `blk.23..blk.37`: `0.008%–0.108%`.
- **`w1` rows feeding dead `w2` cols:** **`1,272,835 / 1,272,835` (`100.000%` non-zero, `0` dead `w1` rows)**.
- **Nibble signs (`blk.03`, `291.2M` nibbles):** **`50.09%` `+0.0` (`0x0`) / `49.91%` `-0.0` (`0x8`)**.
- **Size:** **`0.967 GiB` (`990.5 MiB`)** `w1+w2` in MXFP4 (`0.484 GiB` `w2`-only); **`0.535 GiB` (`547.4 MiB`)** `w1+w2` in `BF16NoIQ1S` (`0.276 GiB` `w2`-only). Uniform-per-layer `min(dead)` is only `0.152%` (`69.3 MiB` MXFP4) — needs per-expert permutation/compaction.
- **MTP drafter (`blk.40`):** `779 / 2,097,152` (`0.0371%`, negligible).

### B. `aktor-lab/NemoChonk-95B-Basalt` (`Wave-2` `b95c6b305`, `Wave-3` `c71730144`)
- **Lossless 2-stage 1-bit coarse-to-fine 262K target `lm_head`:** `108.0 MiB` 1-bit sign + per-128-col FP16 L1-scale shadow, deterministic top-48 / `2,048` 128-row blocks (`6,144` rows = `2.34%` of vocab), exact full-precision refinement (`100.0%` recall `2,560/2,560`, `0/2,560` Plain greedy mismatches, `2.24×–3.89×` faster `lm_head`).
- **Determinism note (`Wave-3`):** NemoChonk greedy MTP determinism breaks if trunk dispatch paths change across verify widths `T = 1..8` (reduction-order boundaries).

### C. `Niko1221/Strata` `v0.2.36` (`25e8ab62c`, `2fd1fd7ab`, `3f5560e1c`) & PR `#10438`
- **PR `#10438` (`85.6%`-sparse `ReLU²` column-major `w2`):** Stores `w2` column-major (`[768, 4096, 512]`, `0` extra VRAM), uses zero-LDS warp-ballot skipping over `~85.6%` exact-zero `ReLU²` intermediates (`1.96×` cold-DRAM speedup on NVIDIA MXFP4, `cos = 1.0000000`, `mean_kl = 0.00110`).
- **Commit `25e8ab62c` (`ncx_hip_experts_dedup.cuh`):** AMD HIP Wave32 1-wave on-device grouper (`np <= 80`, zero host sync) + scalar-accumulator deduplicated verify expert kernel (fixes our Phase 8 `8A-2a` VGPR bloat while keeping bit-exact K-order).
- **Commit `3f5560e1c` (`ncx_dmtp.inc` + `ncx_spec2.inc`):** `15.47 MiB` L2-resident 2-bit dynamic proxy draft head (`16,384` base + `512` dynamic context tokens), dual-order `SuffixDrafter::propose_after` tail extension inside the same MTP verify window, and renewal-reward confidence-gated dynamic depth.
- **Commit `2fd1fd7ab`:** Skip rollback/state copy on full-accept verify rounds.

---

## 3. Hard Invariants

1. **Never modify:** `builds/mistral5-nano-opt8-rc1/`, `builds/mistral5-nano-opt7-rc1/`, `builds/mistral5-nano-opt6-rc1/`, `builds/mistral5-nano-opt5-rc1/`, `ud-iq2-xxs/`, `mxfp4/`, `qwen4-35b-a3b/`, `BF16NoIQ1S`, `MXFP4Edge6`, `fleet-inference.service`, `/home/<user>/.config/llama-swap/config.yaml`, `config.yaml.bak-pre-opt7-rc1`, `config.yaml.bak-pre-opt6-rc1`, `Qwen4_35B_A3B Optimization/`, `DISIRI_MODEL_OPTIMIZATION/`, `runs/phase0..9/`, `harness/phase1_hard_quality_gate.py`, or OS drivers.
2. **Never push** to external upstream `llama.cpp` remotes. **NEVER** open a GitHub PR or Draft PR.
3. **GPU & build hygiene:** Bind test servers to `127.0.0.1:18080`, verify `card1` VRAM `< 500 MiB` (`< 524,288,000` bytes) before every GPU run, pass `--device Vulkan1`, `export PATH="$PWD/.venv/bin:$PATH"` before `cmake --build build-vk`, keep peak VRAM `< 32,300 MiB` and `0.0 MiB` swap delta, use `pkill -x llama-server` (never `pgrep -f`/`pkill -f`), and never commit `bin_base/`, `builds/`, GGUFs, or bulky `.log` files.
4. **Commit discipline:** Every kept optimization requires its own `GGML_VK_DISABLE_*=1` kill switch, targeted TBO ON/OFF pass, `5/5` bit-exact greedy parity (`d0` & `d2`, stock & `BF16NoIQ1S` where applicable), and net warm ABBA speedup. Any new candidate GGUF (`BF16NoIQ1S-SparseW2.gguf`) must be **additive** and pass `stock_q10`/`qwen4_q10` `10/10`, `spb40` `40/40`, and PPL non-regression.

---

## 4. Reverted / Saturated Approaches (Do Not Retry)

- **Phase 4 `4A`:** `GDP_GDN_R3` live MTP replay unlock (`dmax=2 -0.25%`, `dmax=3 -0.76%`, `0/5` parity).
- **Phase 5 `5B-1`:** `mul_mmq_cm1` INT8 WMMA for `IQ2_*/IQ1_S` (`+0.43%/+0.50% pp`, `0/5` parity drift).
- **Phase 5 `5B-3a/b`:** `concat_i128 uvec4` (neutral); branchless `packed16 IQ2_*` (`-1.5%`).
- **Phase 5 `5D`:** `BF16→MXFP4→IQ2_S/XS` double-quant (`PPL 3.0497 → 3.2788/3.3033`).
- **Phase 6 `6B-1/3`:** `BM=32`/`BN=16` `MUL_MAT_ID` tiles; `nom1_v16_w64`/`v32_w32`.
- **Phase 6 `6C-1a/b`:** `rows=2/4` on stock `mul_mat_vec_q*_q8_1`; `matvec_midbatch_q8_1 n=1..4`.
- **Phase 7 `7A-2/7C-2/7B-3`:** `candI/J/K` grafts; `BK=64` `MUL_MAT_ID` coopmat1 (`LDS > 32 KB`); fixed MTP `dmax=3` (`149.44` vs `159.15`) and coding-calibrated `DVM3`.
- **Phase 8 `8A-2a/8B-1/8B-1b`:** Batch-shared `mmid_iq_w32` with `acc_b[4]` VGPR bloat (`-7.85% pp3`); `BK=32` quad-shared `IQ*` unpack (`-18.31%`); subgroup `controlBarrier` store epilogue (`-10.74%`).
- **Phase 9 `9A-2a`:** Custom `lm_head` `n=2..4` `q5_K` weight-sharing matvec (already at `539.3 GB/s` / `84.3%` peak, `rows=1` weight sharing — replace with Track `10A` screening instead).
- **Phase 9 `9A-3b`:** Extending `deferred_singles` to `CPY`/`GET_ROWS`/`FILL` (neutral: `pp1 521→521`, `pp3 443→443`).
- **Phase 9 `9A-3a`:** Q+K `RMS_NORM(128)+SCALE` fused into `gdp_qkv_conv_silu.comp` (`0/5` parity, `canon5 d2 -3.68%/-2.94%`).
- **Phase 9 `9B-1`:** `BM=64, BN=32, BK=32` `coopmat1` `MUL_MAT_ID` tile for `down_proj` (`-2.16%/-0.57%`).
- **Phase 9 `9B-2a`:** Lowering `FUSED_QKV_CONCAT` `min_tok: 64→32` (`1/5, 1/5, 1/5, 2/5` parity; ITL `dual_32k` neutral).
- **Phase 9 `9B-2b`:** Pinning `HC_WRITE_MIX` `s+u` alive past `HC_READ_RMS_NORM` (`0/5` parity, `pp3 -0.67%/-1.35%`, `pp2048 -0.19%/-0.08%`).
