# Phase 2 Report — Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) on DISIRI R9700 (`Vulkan1`, `gfx1201`)

**Branch / Tag**: `llama.cpp` branch `mistral5-nano-opt1` (`a5377922fc` → `90c8609f0`, **18 commits**) · repo tag **`mistral5-nano-opt1-rc1`**
**Primary Model (Regime B, 100% VRAM `Vulkan1`)**: `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`24.90 GiB`) + external `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.3 GiB`) + nested `DVM3` profile (`profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin`, `264 MiB Q5_K`)
**Reference Model (Regime A, `ROCm0` HIP)**: `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`50 GiB`, Dual-Band)
**Status**: **ALL 4 CERTIFICATION GATES PASS** (production configs untouched; proposed cutover diff below awaits operator approval)

---

## 1. Executive Summary — Headline Gains vs Stock `a5377922fc`

| Metric | Stock `a5377922fc` | `mistral5-nano-opt1` (`90c8609f0`) | Gain |
|---|---:|---:|---:|
| `llama-bench` `pp512 d=0` (no MTP) | 1,457.67 t/s | **1,913.73 t/s** | **+31.29%** |
| `llama-bench` `pp2048 d=0` (no MTP) | 1,513.32 t/s | **2,023.91 t/s** | **+33.74%** |
| `llama-bench` `tg128 d=0` (no MTP) | 95.56 t/s | **108.14 t/s** | **+13.16%** |
| `llama-bench` `pp512 d=8192` (no MTP) | 1,438.49 t/s | **1,893.73 t/s** | **+31.65%** |
| `llama-bench` `pp2048 d=8192` (no MTP) | 1,438.44 t/s | **1,882.95 t/s** | **+30.90%** |
| `llama-bench` `tg128 d=8192` (no MTP) | 92.63 t/s | **103.87 t/s** | **+12.12%** |
| Canonical MTP 5-prompt sweep (`p_min=0.0`) | 109.31 t/s (`dmax=1`) | **142.74 t/s (`dmax=2`)** | **+30.58%** |
| `Qualify10` mean decode (`9/10` both) | 94.34 t/s (no MTP) | **147.49 t/s** (peak **173.12 t/s**) | **+56.34%** |
| Prompt-lookup code edit (40-line `LedgerAccount`) | 164.75 t/s | **188.01 t/s** (`631/631` exact) | **+14.12%** |
| 60-min soak GBNF JSON decode | — | **166.63 t/s** (`n=262`) | — |
| Long-context `58K` needle (`1×64K`) | 1,263.5 pp / 83.3 tg | **1,575.60 pp / 130.08 tg** | **+24.7% pp / +56.2% tg** |
| Long-context `200K` needle (`1×256K`) | — | **1,134.76 pp / 120.36 tg** | **EXACT PASS** |
| Ready/Peak VRAM (`1×64K`, MTP `dmax=2`) | ~28,380 MiB (`16K` ctx) | **27,893.1 MiB** (`64K` ctx) | **~−487 MiB at 4× ctx** |
| Host Swap Delta | 0.0 MiB | **0.0 MiB** | **Ceiling met** |

---

## 2. Full 18-Commit / Patch Series (`patches/0001..0018*.patch`)

Replays cleanly via `git am` on `a5377922fc65d365f423e58a6999dbbfddbda2bd` producing a byte-identical tree to `mistral5-nano-opt1` (`90c8609f0`).

| # | Commit | Track | Patch File | Key Result |
|---:|---|---|---|---|
| 0001 | `b52f967b5` | 2A-1 | `0001-vulkan-add-a-mul_mat-path-for-very-small-K-PR-35102-.patch` | PR `#35102`: `p512 +26.29%`, `p2048 +28.17%`, `tg128 +1.81%` |
| 0002 | `7c25efc38` | 2A-2 | `0002-model-pass-indexer_top_k-as-n_kv_max-for-NemoChonk-P.patch` | PR `#35176`: `indexer_top_k` as `n_kv_max` |
| 0003 | `c57921f39` | 2A-3 | `0003-loader-evict-Linux-page-cache-with-POSIX_FADV_DONTNE.patch` | `POSIX_FADV_DONTNEED` (`--load-mode none`): page cache `−25.5 GiB` |
| 0004 | `f90604b5a` | 2A-4 | `0004-vulkan-add-RDNA4-zero-spill-midbatch-q8_1-matvec-pat.patch` | Zero-spill midbatch `q8_1` (`d=8K p6..p12 +2.2..+4.5%`) |
| 0005 | `eda90109a` | 2A-5 | `0005-server-add-busy-aware-prefill-ITL-cap-for-concurrent.patch` | Busy-aware prefill ITL cap (`--prefill-itl-*`) |
| 0006 | `2fbfc3369` | 2A-6 | `0006-spec-mtp-add-batch-aware-auto-backoff-flags-patch-08.patch` | Batch-aware MTP auto-backoff (`--spec-draft-batch-*`) |
| 0007 | `4719bded7` | 2B-1 | `0007-nemochonk-borrow-target-token_embd-and-output-for-ex.patch` | Borrow target `Q4_K`/`Q5_K` embd/output: **−816 MiB VRAM & RAM**, `dmax=2 112.24 → 120.70 t/s` |
| 0008 | `b58d71a58` | 2B-2 | `0008-nemochonk-KV-only-MTP-catch-up-and-host-bubble-trims.patch` | KV-only MTP + host-bubble trims: `dmax=2 → 122.02 t/s` |
| 0009 | `6250159e1` | 2B-3 | `0009-mtp-port-3-tier-nested-DVM3-32K-64K-128K-draft-LM-he.patch` | Nested `DVM3` `32K/64K/128K`: `dmax=2 → 123.34 t/s` |
| 0010 | `b7dcbd7ac` | 2C-1 | `0010-vulkan-fuse-3-stream-hyper-connection-read-RMSNorm-a.patch` | Fused 3-stream HC+RMSNorm: `tg128 +5.76%` (`d0`), `+5.73%` (`d8K`) |
| 0011 | `27b8b087c` | 2C-2 | `0011-vulkan-support-rectangular-128x64-gated-delta-net-st.patch` | Rectangular `128×64` GDP: `−52.8 MiB` VRAM, `dmax=2 → 132.31 t/s` |
| 0012 | `3fc8a1390` | 2C-3 | `0012-vulkan-Wave32-IQ1_S-IQ2_-MoE-down-sum-and-fused-clam.patch` | Wave32 IQ MoE + fused `ReLU^2`: `pp3 +10.23%`, `dmax=2 → 143.21 t/s` |
| 0013 | `8622441cc` | 2C-4a | `0013-vulkan-Wave32-decode-LIGHTNING_INDEXER-for-F16-F32-k.patch` | Wave32 decode `LIGHTNING_INDEXER`: `41.48 → 21.33 us (−48.6%)` |
| 0014 | `1f651ac95` | 2C-4b | `0014-vulkan-fused-single-WG-probabilistic-sampler-0039-2C.patch` | Single-WG fused probabilistic sampler (`7.44–7.76 us`, exact parity) |
| 0015 | `e768057fc` | 2D-1 | `0015-speculative-port-strict-prompt-lookup-fast-path-and-.patch` | Prompt-lookup fast-path: `164.75 → 188.01 t/s (+14.12%)`, `631/631` exact |
| 0016 | `31728b5ce` | 2D-2 | `0016-sampling-port-GPU-assisted-lossless-grammar-sampling.patch` | GPU-assisted lossless grammar sampling: GBNF `+3.13%`, JSON schema `+3.23%` (exact greedy parity) |
| 0017 | `86eda0cdb` | 2D-3 | `0017-server-port-Hermes-4K-static-system-prefix-anchor-an.patch` | Hermes `>=4K` prefix anchor (+ Mistral `last_user_pos < 0` fallback): `turn2` `cache_n=4608` (`89.8%`), TTFT `870.2 → 426.1 ms (2.04×)` |
| 0018 | `90c8609f0` | 2C-3 fix | `0018-vulkan-guard-mmid_iq_w32-fast-path-against-active-mu.patch` | 1-line `num_additional_fused_ops == 0` guard: restores `MUL_MAT_FUSION 2089/2089` |

---

## 3. Ablation Ladder (Canonical 5-Prompt MTP Sweep, `p_min=0.0`)

| Stage | `dmax=0` | `dmax=1` | `dmax=2` | `dmax=3` | `dmax=4` | Peak VRAM (winner) | Swap Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock `a5377922fc` | 93.92 | **109.31** | 107.32 | 101.99 | — | 28,380 MiB | 0.0 |
| Post-2A | 95.69 | 112.17 | **112.24** | 103.79 | — | 28,426 MiB | 0.0 |
| Post-2B (`share + KV-only + DVM3`) | 95.46 | 119.27 | **123.34** | 117.05 | 105.30 | 27,892 MiB | 0.0 |
| Post-2C (all RDNA4 kernels) | 105.80 | 135.26 | **142.74** | 140.01 | 128.90 | 27,581 MiB | 0.0 |

---

## 4. Track 2D-4 — Uncapped Hard Quality Gate (`n=20`, `max_tokens=16384`, `temp=0`, `seed=42`)

| Arm | Total | Completed Acc | Trunc | `LCB-Med` | `LCB-Hard` (comp) | `HEFix` | Mean `tg` | Peak VRAM | Peak RSS | Swap Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MXFP4` `ROCm0` HIP** (`dmax=2`, `-c 24576`) | **17/20** | **17/17 (100.0%)** | 3 | 6/6 | 3/6 (`3/3`) | 8/8 | 68.24 t/s | 25,394.3 MiB | 52.07 GiB | +0.9 MiB |
| **`UD-IQ2_XXS` `Vulkan1` opt1** (`dmax=2`+DVM3, `-c 32768`) | **14/20** | **14/14 (100.0%)** | 6 | 5/6 | 1/6 (`1/1`) | 8/8 | **142.25 t/s (2.08×)** | 27,725.8 MiB | **4.80 GiB** | **0.0 MiB** |

- **Fallback Trigger (`Hard comp gap >= 3`)**: **`False`** (gap = `3 - 1 = 2`).
- **Interpretation**: Zero wrong answers on either arm (`100.0%` completed accuracy). All 3 extra misses on `UD-IQ2_XXS` (`lcb_medium_3720`, `lcb_hard_3687`, `lcb_hard_3692`) are pure `16,384`-token thinking-length truncations because `UD-IQ2_XXS` emits ~1.3× longer reasoning chains on hard algorithms (e.g., `lcb_hard_3697`: `12,373` vs `9,476` tokens).
- **Operator Option**: Retain Regime B (`UD-IQ2_XXS` `Vulkan1` opt1) as the fast daily driver (`2.08×` faster, `10.8×` less RAM, `0.0 MiB` swap). For tight single-shot `LCB-Hard` coding runs, either raise `max_tokens` to `24576–32768` or keep Regime A (`MXFP4` HIP Dual-Band) available as an on-demand high-fidelity route.

---

## 5. Four-Gate Certification Summary (`runs/phase2/track2e/`)

| Gate | Requirement | Result | Status |
|---|---|---|---|
| **Gate 1 — VRAM, Swap & D3cold** | `< 32,300 MiB`, `0.0 MiB` swap, clean D3cold idle/wake | `1×64K`: `27,893.1 MiB` (`4,406.9` headroom) · `2×64K`: `28,400.7 MiB` (`3,899.3` headroom) · `1×256K`: `29,729.1 MiB` (`2,570.9` headroom) · All `0.94 GiB` RSS, `0.0 MiB` swap · `active → suspended` in `6.0 s`, wake `1×64K` in `16.02 s` | **PASS** |
| **Gate 2 — Ops & Parity** | 100% pass on modified ops + greedy parity | `test-backend-ops -b Vulkan1`: **`28,238/28,239` (99.996%)** · `MUL_MAT_FUSION 2089/2089`, `MUL_MAT_ID 1780/1780`, `GATED_DELTA_NET 105/105`, `LIGHTNING_INDEXER 293/293`, `ARGSORT/SOFT_MAX/CUMSUM 363/363` · Only pre-existing upstream `MUL_MAT_ID_SHARED(q4_K,n=1,skip=0,bf16)` flake (`runs/phase2/track2a/mul_mat_id_shared_note.txt`) | **PASS** |
| **Gate 3 — Final Bench, `Qualify10` & Needles** | Beat stock, `Qualify10 >= 9/10`, exact needle recall | `llama-bench r=5`: `1,913.73 pp512 / 2,023.91 pp2048 / 108.14 tg128` (`+31.3% / +33.7% / +13.2%`) · `Qualify10`: `9/10 @ 147.49 t/s` (`+56.3%`) · Needles **`4/4` EXACT**: `29K` (`1,653.29 pp / 52.32 tg`), `58K` (`1,575.60 pp / 130.08 tg`), `108K` (`1,375.06 pp / 47.50 tg`), `200K` (`1,134.76 pp / 120.36 tg`) | **PASS** |
| **Gate 4 — 60-min Guarded Soak** | `0` errors, `< 32,300 MiB`, `0.0` swap, `|drift| < 1%` | `3,596.7 s`, **`1,048` reqs**, **`0` errors**, drift **`+0.347%`** (`134.74 → 135.21 t/s`), peak VRAM **`27,950.7 MiB`**, peak GTT `105.4 MiB`, peak RSS **`1.47 GiB`**, swap **`0.0 MiB`**, idle recovery `57.1 MiB`, max `63°C` edge / `84°C` junction / `80°C` mem / `281 W` PPT · Per-workload means: `probe_mergesort 134.96`, `code_lookup 130.45`, `json_gbnf 166.63`, `reasoning 133.61 t/s` | **PASS** |

---

## 6. Proposed Fleet Cutover Diff (UNAPPLIED — For Operator Approval)

> **NOTE**: Neither `/home/<user>/.config/llama-swap/config.yaml`, `fleet-inference.service`, LiteLLM, nor Hermes configs have been modified. Apply manually after reviewing.

### 6.1 `disiri` — `/home/<user>/.config/llama-swap/config.yaml` (under `models:`)
```yaml
+  mistral5-nano-95b-opt1:
+    ttl: 600
+    aliases:
+    - mistral5-nano-95b
+    - nemochonk-nano-95b-opt1
+    env:
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin
+    - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin/llama-server -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --alias mistral5-nano-95b-opt1 --parallel 1 --ctx-size 65536 --device Vulkan1 --split-mode none -ngl 999 --fit off --flash-attn on -ctk q8_0 -ctv q8_0 --batch-size 512 --ubatch-size 512 --no-context-shift --cache-reuse 0 --load-mode none --jinja --metrics --no-webui --host 127.0.0.1 --port ${PORT} -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 14 --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2 --spec-draft-batch-slots 1 --spec-draft-batch-n 2 --prefill-itl-target-ms 100 --prefill-itl-min-chunk 256 --backend-sampling
+  mistral5-nano-95b-opt1-256k:
+    ttl: 600
+    env:
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin
+    - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin/llama-server -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --alias mistral5-nano-95b-opt1-256k --parallel 1 --ctx-size 262144 --device Vulkan1 --split-mode none -ngl 999 --fit off --flash-attn on -ctk q8_0 -ctv q8_0 --batch-size 512 --ubatch-size 512 --no-context-shift --cache-reuse 0 --load-mode none --jinja --metrics --no-webui --host 127.0.0.1 --port ${PORT} -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 14 --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2 --prefill-itl-target-ms 100 --prefill-itl-min-chunk 256 --backend-sampling
```

*(Note: For a stable release copy independent of `build-vk/`, optionally copy `build-vk/bin/` into a versioned `builds/mistral5-nano-opt1-rc1/bin/` directory.)*

### 6.2 `hermes-control` — LiteLLM `model_list` (placeholder secret env var)
```yaml
+  - model_name: mistral5-nano-95b
+    litellm_params:
+      model: openai/mistral5-nano-95b-opt1
+      api_base: http://disiri:8080/v1
+      api_key: os.environ/DISIRI_LLAMA_SWAP_API_KEY
+      timeout: 600
+  - model_name: mistral5-nano-95b-256k
+    litellm_params:
+      model: openai/mistral5-nano-95b-opt1-256k
+      api_base: http://disiri:8080/v1
+      api_key: os.environ/DISIRI_LLAMA_SWAP_API_KEY
+      timeout: 900
```

### 6.3 Hermes Profile Snippet
```yaml
+  mistral5-nano:
+    model: mistral5-nano-95b
+    context_length: 65536
+    max_output_tokens: 24576  # headroom for High reasoning effort on hard coding tasks
+    cache_prompt: true        # leverages 0038 >=4K static system-prefix anchor
```

---

## 7. Known Caveats & Next-Phase Opportunities

1. **Extended thinking truncation**: On `LCB-Hard`, `UD-IQ2_XXS` thinks ~1.3× longer than `MXFP4`; use `max_tokens >= 24576` for hard algorithm tasks or route selectively to `MXFP4` HIP Dual-Band.
2. **Pre-existing upstream op flake**: `MUL_MAT_ID_SHARED(type=q4_K,n=1,skip=0,type_dst=bf16)` intermittently emits `NaN` on stock `a5377922fc` (unrelated to NemoChonk).
3. **Optional `2×64K` production entry**: Gate 1 certified `-c 131072 -np 2` at `28,400.7 MiB` VRAM (`3,899.3 MiB` headroom, `0.0 MiB` swap) if concurrent two-slot serving is desired.
4. **DVM3 profile binary**: `profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin` is gitignored (`*.bin`) and reproducible via `scripts/build_nemochonk_dvm3.py`.
