# Phase 1 Decision Report — Regime B (`UD-IQ2_XXS` Vulkan1) vs Regime A (`MXFP4` HIP)

**Date:** 2026-12-19  
**Upstream `llama.cpp` baseline:** `a5377922fc65d365f423e58a6999dbbfddbda2bd` (stock, zero custom patches)  
**Hardware:** DISIRI — Radeon AI PRO R9700 (`32,624 MiB` GDDR6, `gfx1201`) + Ryzen 9 9950X + `64 GiB` DDR5-6000 EXPO I

---

## Executive Decision

**Primary Optimization Target: Regime B — `UD-IQ2_XXS` 100% VRAM on Mesa RADV `Vulkan1` (`qwen4-opt19` lineage).**

Even on completely unpatched stock `llama.cpp`, `UD-IQ2_XXS` + external `MXFP4` MTP on `Vulkan1`:
* Matches native `MXFP4` on completed hard coding accuracy (**`13/13 = 100%` completed**, `5/6` LCB-Med, `8/8` HumanEvalFix vs `MXFP4`'s `14/14 = 100%`, `5/6` LCB-Med, `1/6` LCB-Hard, `8/8` HumanEvalFix — zero wrong answers on either; only reasoning verbosity truncated 1 extra problem at `8,192` tokens).
* Runs **`+64.1%` faster decode** (`112.04` vs `68.27 t/s`) and **`+96–118%` faster long-context prefill** (`1,264–1,310` vs `602–643 t/s` at `29K–58K`!).
* Uses **`-46 GiB` less host RAM** (`0.95–1.14 GiB` vs `47.0–48.8 GiB`) with **`0.0 MiB` swap Δ** across every run (vs intermittent `19–2,157 MiB` swap Δ on HIP).
* Fits cleanly at **`64K+` context with MTP** inside **`~28.4–28.5 GiB` VRAM** (`~3.9 GiB` free headroom) and preserves clean **D3cold idle**.

**High-Fidelity Fallback / Reference: Regime A — Native `MXFP4` Dual-Band on ROCm 7.13 HIP (`STRATA-DISIRI` lineage)** is also fully de-risked (`#35129` absent through `58K`, `88.6–90.8%` out-of-sample routing hit rate so cold experts stay in native `MXFP4`).

---

## Step 1A — Stock `UD-IQ2_XXS` + External `MXFP4` MTP on `Vulkan1`

5-prompt suite (`temperature=0`, `seed=42`, `max_tokens=512`, `-c 16384 -ctk q8_0 -ctv q8_0 -fa on -b 512 -ub 512`), apples-to-apples vs Phase 0 Gate 3 `MXFP4` HIP.

| Config | Mean `tg` | Speedup vs `dmax=0` | `UD-IQ2_XXS` Acc | Gate 3 `MXFP4` Acc | Acc Drift | Peak VRAM | Peak RSS | Swap Δ | Restores |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vk_dmax0_base` | `93.92 t/s` | `1.00×` | — | — | — | `27,499.7 MiB` | `0.99 GiB` | `0.0 MiB` | `0` |
| **`vk_dmax1_p00`** | **`109.31 t/s`** | **`+16.4%`** | **`75.40%`** | `76.79%` | **`-1.39 pp`** | **`28,379.9 MiB`** | `1.13 GiB` | `0.0 MiB` | `0` |
| `vk_dmax2_p00` | `107.32 t/s` | `+14.3%` | `61.59%` | `68.32%` | `-6.73 pp` | `28,362.7 MiB` | `1.14 GiB` | `0.0 MiB` | `0` |
| `vk_dmax3_p00` | `101.99 t/s` | `+8.6%` | `51.89%` | `55.33%` | `-3.44 pp` | `28,402.7 MiB` | `1.23 GiB` | `0.0 MiB` | `0` |

* External `MXFP4` MTP only added **`+880 MiB` VRAM** (`27.5 → 28.4 GiB`, **`~3.9 GiB` free** before `32,300 MiB` ceiling).
* `dmax=1` beat `dmax=2` on unpatched Vulkan1 because stock Vulkan1 lacks `262K` DVM shortlist, Wave32 grouped MoE (`n=3..4`), and PR `#35102` small-`K` HC mixes — huge headroom once ported!

---

## Step 1B — Hard Quality Gate (`LCB v6` + `HumanEvalFix`, `n=20`, `max_tokens=8192`)

Deterministic `temperature=0`, `seed=42`: `6` LiveCodeBench v6 Medium + `6` LiveCodeBench v6 Hard + `8` HumanEvalFix Python bug-fix tasks.

| Arm | Total | LCB-Med | LCB-Hard | HEFix | Completed Acc | Truncated (`8192`) | Mean `tg` | Peak VRAM | Swap Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mxfp4_hip_d2` | `14 / 20` | `5 / 6` | `1 / 6` | `8 / 8` | **`14 / 14` (`100%`)** | `6` | `68.27 t/s` | `25,489.4 MiB` | `19.2 MiB` |
| **`iq2xxs_vk_mtp_d1`** | **`13 / 20`** | **`5 / 6`** | `0 / 6` | **`8 / 8`** | **`13 / 13` (`100%`)** | `7` | **`112.04 t/s`** | `28,374.1 MiB` | **`0.0 MiB`** |

* Every single failure in **both** arms was `empty_code` truncation at `max_tokens=8192` during extended thinking — **zero wrong answers on either model**.
* On LCB-Med, `mxfp4_hip_d2` passed `3677` (truncated `3720`) while `iq2xxs_vk_mtp_d1` passed `3720` (truncated `3677`).
* `UD-IQ2_XXS` is slightly more verbose in thinking tokens on some problems (e.g., `3714`: `7,493` vs `6,148`; `3737`: `6,655` vs `4,236`; `hefix_56`: `370` vs `210`), explaining the 1 extra `8192`-tok truncation on `lcb_hard_3696`.

---

## Step 2A — Out-of-Sample `MCT1` Routing Skewness (Regime A Reference)

Ranked strictly on Phase 0's 10-prompt calibration trace (`107,576` records) and evaluated on **10 completely unseen domains** (`nemochonk.cpp`, Rust Tokio, TypeScript/React, Go gRPC, agent tool transcript, K8s postmortem, Postgres migration, systemd hardening, Vulkan coopmat, SaaS accounting; `107,576` records / `1,084,720` activations).

| Hot Experts `K / 512` | % Experts | In-Sample Hit | **OOS Held-Out Hit** | Held-Out Oracle | OOS Miss |
|---:|---:|---:|---:|---:|---:|
| `128` | `25.0%` | `68.83%` | `64.04%` | `72.17%` | `35.96%` |
| `200` | `39.1%` | `82.83%` | `77.67%` | `85.06%` | `22.33%` |
| `256` | `50.0%` | `89.93%` | `85.10%` | `91.26%` | `14.90%` |
| **`288` (`Q8_0` body)** | `56.2%` | `92.88%` | **`88.63%`** | `93.81%` | **`11.37%`** |
| `300` | `58.6%` | `93.80%` | `89.85%` | `94.61%` | `10.15%` |
| **`311` (`Q4_K` body)** | `60.7%` | `94.58%` | **`90.78%`** | `95.28%` | **`9.22%`** |
| `350` | `68.4%` | `96.80%` | `93.78%` | `97.19%` | `6.22%` |
| `400` | `78.1%` | `98.61%` | `96.75%` | `98.77%` | `3.25%` |

* **OOS Dual-Band projections (no MTP):**
  * `Q8_0` body + `K=288` hot `MXFP4` + cold `MXFP4`: `CPU = 0.106 GB/tok` (`1.56 ms`), `GPU = 5.099 GB/tok` (`9.81 ms`) → **`69.6–78.1 t/s`**
  * `Q4_K` body + `K=311` hot `MXFP4` + cold `MXFP4`: `CPU = 0.086 GB/tok` (`1.27 ms`), `GPU = 3.190 GB/tok` (`6.13 ms`) → **`96.1–109.5 t/s`**
* **Host-memory observation:** HIP `--load-mode none` (`47.33 GiB` RSS) recorded **`2,156.6 MiB` swap Δ** during Step 2A, reinforcing why Regime B's `~1 GiB` RSS (or Dual-Band two-section `munmap()`) matters on 64 GiB DDR5.

---

## Step 2B — Long-Context (`29K` & `58K`) Needle & `#35129` Check

Both runs used `-c 65536 -ctk q8_0 -ctv q8_0 -fa on -b 512 -ub 512 --load-mode none --jinja`.

| Config | `29,052` tok | `58,053` tok | Needles | Peak VRAM | Peak RSS | Swap Δ |
|---|---|---|---:|---:|---:|---:|
| `mxfp4_hip_64k` | `602.07 pp / 40.06 tg` | `643.05 pp / 42.81 tg` | **`2/2 PASS`** | `27,283.8 MiB` | `46.98 GiB` | `0.0 MiB` |
| **`iq2xxs_vk_64k`** | **`1,309.72 pp / 58.21 tg`** | **`1,263.52 pp / 83.26 tg`** | **`2/2 PASS`** | **`27,563.8 MiB`** | **`0.95 GiB`** | **`0.0 MiB`** |

* **`#35129` did NOT reproduce** on `a5377922fc` + ROCm `7.13.0rc2` even at `58,053` tokens.
* `UD-IQ2_XXS` `Vulkan1` KV scaling from `16K` → `64K` cost only **`+51 MiB` peak VRAM** (`27,513 → 27,564 MiB`).

---

## Recommended Next Phase (Regime B — `UD-IQ2_XXS` Vulkan1 Optimization)

1. **Upstream PRs:** Cherry-pick `#35102` (Vulkan small-`K` 3-stream HC mix) and `#35176` (`indexer_top_k` as `n_kv_max`), measure ABBA delta.
2. **MTP + `262K` DVM Shortlist:** Ensure zero duplicate `token_embd`/`output` allocations, build a `262K -> 32K/64K` DVM shortlist, and re-sweep `dmax=1,2,3` (target: flip `dmax=2` into a clear win over `dmax=1`).
3. **RDNA 4 Vulkan1 Kernels (`qwen4-opt19` lineage):**
   * Wave32 grouped MoE for `IQ1_S` / `IQ2_XXS` / `IQ2_XS` / `IQ2_S` 2-matrix Squared-ReLU (`clamp=16`).
   * Rectangular **`128×64` GDP state kernel** (halving state VRAM & bandwidth).
   * `LIGHTNING_INDEXER` Wave32 decode shader (`8` MQA layers + MTP) and HC+RMSNorm fusions.
4. **Serving / Agentic Layer:** Hybrid N-Gram + MTP chaining, GPU-assisted lossless grammar sampling, Hermes static prefix anchor checkpointing, and `--load-mode none` incremental `posix_fadvise`.
5. **Re-check Quality at `max_tokens=16384` (Optional):** Re-run LCB-Hard (`n=20`) at `max_tokens=16384` (or `reasoning_effort=low`) to quantify any real `UD-IQ2_XXS` vs `MXFP4` gap once truncation is eliminated.
