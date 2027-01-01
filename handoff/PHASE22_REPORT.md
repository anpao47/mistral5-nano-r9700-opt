# Phase 22 Evaluation Report — `MiaAI-Lab/NemoChonk-Engine` Adaptations (NO-RELEASE)

**Date:** 2026-12-31
**Verdict:** **NO-RELEASE** — live production remains on **`mistral5-nano-opt19-rc1`** (`1×96K`, `mod_nm12_m6`, `80` patches in [`patches/opt19/`](../patches/opt19/)). Zero regressions, zero unnecessary release churn.
**Target Hardware:** AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6, Mesa RADV `Vulkan1`)
**Source Inspected:** [`MiaAI-Lab/NemoChonk-Engine`](https://github.com/MiaAI-Lab/NemoChonk-Engine) (Apache-2.0, bare-metal CUDA 13 SM120/SM121 engine for NemoChonk-Nano-95B & Flash-422B)

---

## 1. Executive Summary

Phase 22 audited the highest-ROI transferable ideas from `NemoChonk-Engine` against our live `mistral5-nano-opt19-rc1` (`GSQ-RCO-IQ2_S-TrimR1-WabQ8`, `1×96K`, `mod_nm12_m6`) stack, implemented isolated prototypes off exact `opt19-rc1` tree SHA `e8fd911600185a839bf6c4baf51f9816b1d03760`, and measured every candidate strictly against our keep bars:

| Track | Idea Adapted from `NemoChonk-Engine` | Verdict | Result Summary |
| :--- | :--- | :---: | :--- |
| **Step 0** | `PERF_LOGGER_CONCURRENT` (`n=1`, `n=7`) + GGUF `W2` & Tekken parser audit | **DONE** | `W2` = `22.0%` (`n=1`) / `30.0%` (`n=7`, `MOE_DOWN_SUM` = `24.6%`); `response_format=json_schema` & unclosed-`[THINK]` tool recovery already work upstream |
| **22A-1** | Lane-level `clamped_relu2` zero-activation skipping in `MOE_DOWN_SUM` (`GGML_VK_DISABLE_RELU2_SPARSE_W2=1`) | **NO-KEEP (Reverted)** | TBO PASS (`3/3`), `5/5` + `3/3` SHA parity, synthetic `d0_pp7 +1.16%`, real `1×96K` `d0_tg128 +0.08%`, `code_edit_clean -0.01%`, `hermes_numbered_edit +0.20%` |
| **22B** | Adaptive `ngram-mod` draft-depth gating + cooldown backoff (`LLAMA_SERVER_DISABLE_HIER_COPY_DRAFT=1`, v1/v2/v3) | **NO-KEEP (Reverted)** | v1 `canon5 s +4.93%` but `hn_agg -19.62%`; v2 `hn_agg -2.70%`; v3 `hn_agg -2.35%`; proved Phase 21's `p1_mergesort`/`p2_ringbuf` dips were one-time Vulkan graph capture, not prose miss thrashing |
| **22C-1** | Direct-answer (`enable_thinking=False`) pre-`[THINK][/THINK]` KV checkpoint | **NO-KEEP (Reverted)** | `opt19-rc1` already retains `8,610/8,614` tokens (`150.62 ms`) on long direct-answer turns; `<256`-token short turns fall inside `LLAMA_SERVER_FAST_CKPT_TAIL_STEP=256` (runtime env tunable) |
| **22C-2** | Unclosed-`[THINK]` tool-call recovery | **ALREADY COVERED** | Confirmed `NemoChonk`'s GGUF template matches `common/parsers/ministral3.cpp` (`line 89`), which already stops reasoning at `[TOOL_CALLS]` |

All temporary build artifacts on DISIRI (`llama.cpp`, `build-vk`, `.venv-build`, `/tmp/p22_*`) were removed; live `:8000` (`fleet-inference.service`) stayed `active` on `mistral5-nano-opt19-rc1` (`--spec-ngram-mod-n-max 6`) untouched, and all 7 frozen builds (`opt15-rc1`–`opt19-rc1`) remain intact.

---

## 2. Step 0 — Kernel, GGUF Quant & Tekken v15 Parser Audit

### `opt19-rc1` `GGML_VK_PERF_LOGGER_CONCURRENT=1` Breakdown (`GSQ-RCO-IQ2_S-TrimR1-WabQ8`)

| Op Category | `n=1` (`tg16`, `9,371.4 µs/step`) | Share | `n=7` (`pp7`, `25,605.6 µs/step`) | Share |
| :--- | ---: | ---: | ---: | ---: |
| `MMID` / routed MoE UP (`W1`) | `1,290.2 µs` | `13.8%` | **`7,238.2 µs`** | **`28.3%`** |
| Other (`QKV`/`O` proj, norms, etc.) | `2,955.8 µs` | `31.5%` | `7,003.6 µs` | `27.4%` |
| **`MOE_DOWN_SUM` (routed `W2` + overlapped `shexp_up`)** | `1,199.4 µs` | `12.8%` | **`6,286.3 µs`** | **`24.6%`** |
| `GDN` / `GDP` block (`conv+wab+gdn+gate`) | `885.6 µs` | `9.5%` | `1,739.9 µs` | `6.8%` |
| Shared Expert `W2` (`ffn_down_shexp k=4096`) | `578.4 µs` | `6.2%` | `1,050.9 µs` | `4.1%` |
| Hyper-Connections (`HC_*` + router) | `983.0 µs` | `10.5%` | `1,009.0 µs` | `3.9%` |
| Shared Expert `W1` (`ffn_up_shexp`) | `653.1 µs` | `7.0%` | `365.2 µs` | `1.4%` |
| Dense FFN `W1` (`ffn_up Q8_0`) | `283.0 µs` | `3.0%` | `332.6 µs` | `1.3%` |
| Dense FFN `W2` (`ffn_down Q8_0 k=12288`) | `282.5 µs` | `3.0%` | `325.9 µs` | `1.3%` |
| Sparse MQA FA + Lightning Indexer | `260.4 µs` | `2.8%` | `254.1 µs` | `1.0%` |

### GGUF `ffn_down*` Quant Inventory

- `ffn_down_exps.weight`: `IQ2_S[4096, 768, 512]×9`, `IQ2_XS×8`, `IQ2_XXS×6`, `IQ3_XXS×5` (`28` layers total)
- `ffn_down_shexp.weight`: `IQ3_S[4096, 3072]×15`, `IQ4_XS×10`, `IQ2_XS×2`, `IQ2_XXS×1`
- `ffn_down.weight`: `Q8_0[12288, 3072]×4`

### Tekken v15 Chat Template & Structured-Output Checks

- **`tokenizer.chat_template` tokens:** `[SYSTEM_PROMPT]=True`, `[TOOL_CALLS]=True`, `[ARGS]=True`, `[THINK]=True`, `[/THINK]=True`, `[CALL_ID]=False`.
- Matches `common/parsers/ministral3.cpp`, whose PEG rule (`line 89`) already accepts unclosed `[THINK]` terminated directly by `[TOOL_CALLS]`:
  `p.optional("[THINK]" + p.reasoning(p.until_one_of({"[/THINK]", "[TOOL_CALLS]"})) + p.choice({p.literal("[/THINK]"), p.peek(p.literal("[TOOL_CALLS]"))}))`.
- **`response_format=json_schema` on `:18080`:** Passed cleanly both with `enable_thinking=True` (`reasoning_len=482`, valid JSON `{"sum": 426, ...}`) and `enable_thinking=False` (`reasoning_len=0`, valid JSON).

---

## 3. Track Measurements & Why Each Was Not Shipped

### Track 22A-1 — `MOE_DOWN_SUM` Lane-Level Zero-Activation Skipping (NO-KEEP, Reverted)

Implemented bit-exact zero-activation skipping gated on specialization constant `DOWN_SUM` and push-constant bit 30 (`p.scale_row & 0x40000000u`, kill switch `GGML_VK_DISABLE_RELU2_SPARSE_W2=1`) across `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, and `IQ3_S` in `mul_mat_vec_moe_dot.glsl`.

- `test-backend-ops -b Vulkan1 -o MUL_MAT_ID`: **PASS** ON and OFF (`3/3` backends).
- Greedy SHA-256 parity (`--spec-type none`): **`5/5` `canon5`**, **`3/3` `code_edit_clean`**.
- **Warm ABBA `llama-bench` (`runs/phase22/track22a/abba_22a1_bench.json`):**

| Benchmark | OFF Mean | ON Mean | Delta |
| :--- | :---: | :---: | :---: |
| `d0_tg128` | `134.98 t/s` | `135.09 t/s` | `+0.08%` |
| `d8192_tg128` | `127.90 t/s` | `128.05 t/s` | `+0.12%` |
| `d0_pp7` (verify batch) | `283.18 t/s` | `286.47 t/s` | **`+1.16%`** |

- **Real `1×96K` workloads (`runs/phase22/track22a/bench_22a1_{off,on}.json`):**

| Preset / Metric | OFF | ON | Delta |
| :--- | :---: | :---: | :---: |
| `none` `canon5` greedy / sampled | `143.27 / 142.65` | `143.16 / 142.41` | `-0.08% / -0.17%` |
| `none` `code_edit_clean` / `hermes_numbered` | `147.53 / 131.06` | `147.28 / 130.94` | `-0.17% / -0.09%` |
| `mod_nm12_m6` `canon5` greedy / sampled | `136.85 / 138.29` | `136.73 / 137.94` | `-0.09% / -0.25%` |
| `mod_nm12_m6` `code_edit_clean` agg | `277.62` | `277.60` | `-0.01%` |
| `mod_nm12_m6` `hermes_numbered_edit` agg | `270.10` | `270.65` | `+0.20%` |

**Why it fell short of the keep bar (`+0.5%` `n=1` or `+2.0%` `n=7`):** In row-major GGUF `IQ2`/`IQ3` 256-K super-blocks, lane-level `if (nz0 || nz1)` inside a Wave64 workgroup still pulls coalesced cachelines whenever *any* active lane in the wave is non-zero, and adds divergent branch pressure. Capturing `NemoChonk-Engine`'s real `W2StripeK32` speedup on RDNA 4 requires **load-time K-major payload repacking** (grouping identical `K` channels contiguously across rows so dead channels skip entire cachelines/waves), not lane-level branching.

### Track 22B — Adaptive `ngram-mod` Draft-Depth Gating & Cooldown (NO-KEEP, Reverted)

Inspecting `runs/phase21/gate3/spec_hermes_final.json` per-prompt timings revealed that Phase 21's apparent `p1_mergesort` sampled dip (`91.50 t/s` despite `87/88` accepted!) and `p2_ringbuf` greedy dip (`129.55 t/s` with `0` drafts!) were **one-time Vulkan graph capture stalls**, not prose miss thrashing. Steady-state `rs_replay` overhead on `mod_nm12_m6` is only `~2–3 t/s`.

Three iterations were benchmarked ON vs OFF (`runs/phase22/track22b/bench_22b*.json`, `1×96K mod_nm12_m6`):

| Variant | `canon5` greedy | `canon5` sampled | `code_edit_clean` agg | `hermes_numbered_edit` agg | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OFF (`opt19-rc1` behavior)** | `138.54 t/s` | `133.54 t/s` | **`283.01 t/s`** (`95.88%`) | **`276.71 t/s`** (`93.56%`) | Baseline |
| v1 (`!last_copy_whole → m3`, `f_acc<0.5`, cd=8 @ `n_low>=2`) | `140.02` (`+1.07%`) | **`140.12` (`+4.93%`)** | `276.32` (`-2.36%`) | `222.41` (`-19.62%`) | NO-KEEP |
| v2 (`n_low>=1 && !last_copy_whole → m3`, `f_acc<0.5`, cd=6 @ `n_low>=3`) | `138.75` (`+0.15%`) | `133.28` (`-0.19%`) | `278.34` (`-1.65%`) | `269.24` (`-2.70%`) | NO-KEEP |
| v3 (`n_low>=1 && !last_copy_whole → m3`, `f_acc<0.25`, cd=6 @ `n_low>=3`) | `138.03` (`-0.37%`) | `132.46` (`-0.81%`) | `280.45` (`-0.90%`) | `270.22` (`-2.35%`) | NO-KEEP |

### Track 22C-1 — Direct-Answer Pre-`[THINK][/THINK]` KV Checkpoint (NO-KEEP, Reverted)

ON vs OFF test (`runs/phase22/track22c/bench_22c_direct_cache.json`):

| Case | OFF (`t2_cache_n`, `prompt_n`, `prompt_ms`) | ON (`t2_cache_n`, `prompt_n`, `prompt_ms`) |
| :--- | :---: | :---: |
| Short direct (`6,299` tok, `155` past `6,144` anchor) | `6,144`, `298`, `260.12 ms` | `6,144`, `298`, `257.19 ms` |
| **Long direct (`8,614` tok)** | **`8,610`, `101`, `150.62 ms`** | **`8,610`, `101`, `147.92 ms`** |
| `enable_thinking=True` control (`6,297` tok) | `6,144`, `162`, `173.87 ms` | `6,144`, `162`, `171.41 ms` |

`opt19-rc1` already retains **`8,610/8,614` tokens** (`150.62 ms`) on long direct-answer turns. Only the `< 256`-token window immediately following the `6,144` anchor fell back to `6,144` (`~140 ms`) due to `LLAMA_SERVER_FAST_CKPT_TAIL_STEP=256` — which can be lowered at runtime without rebuilding if ever needed.

---

## 4. Future High-Ceiling Unlocks (Beyond Quick Patches)

Based on the Step 0 `PERF_LOGGER_CONCURRENT` data, the two genuine multi-day unlocks left for NemoChonk-Nano on RDNA 4 (`Vulkan1`) are:
1. **Load-time K-major `W2` payload repacking (`W2StripeK32`-style):** `MOE_DOWN_SUM` (`24.6%` of `n=7`) + shared/dense `W2` (`5.4%` of `n=7`) = **`30.0%` of verify-batch time**. Repacking `IQ2`/`IQ3` `W2` payloads K-major at load time (`0 B` extra VRAM, preserving per-256-K scales) would let dead `clamped_relu2` channels skip full cachelines and waves losslessly.
2. **True deduplicated `n=7` MoE `W1`/`W2` verify-batch kernels:** Currently `MMID UP` (`28.3%` of `n=7`) and `MOE_DOWN_SUM` (`24.6%` of `n=7`) account for **`52.9%` (`13.5 ms` / `25.6 ms`)** of every `n=7` speculative verify step. Batching tokens that route to the same expert across `n=7` would cut redundant weight/LUT dequant work during `mod_nm12_m6` drafting.
