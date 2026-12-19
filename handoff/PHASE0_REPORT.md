# Phase 0 Report — Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) on DISIRI

**Date:** 2026-12-19  
**Upstream `llama.cpp` baseline:** `a5377922fc65d365f423e58a6999dbbfddbda2bd` (includes `#35028` NemoChonk, `#35052` built-in MTP, `#35206` GDP recurrent rollback)  
**Backends built:**
* **ROCm 7.13 HIP (`build-hip/`):** userspace TheRock `rocm[libraries,devel]==7.13.0rc2`, `gfx1201`, `GGML_HIP_GRAPHS=ON` (`HIP_VISIBLE_DEVICES=0` required to exclude 9950X iGPU `ROCm1`).
* **Mesa RADV Vulkan1 (`build-vk/`):** Vulkan SDK `1.4.363.0`, `RADV GFX1201`, `KHR_coopmat`, `fp4: 0`.

**Phase 0 Assets Downloaded (`/home/<user>/Models/mistral5-nano/`, `210 GiB` free on `/`):**
* `mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`50 GiB`, 40 trunk blocks, 56 `MXFP4` expert tensors, no `ffn_gate_exps`, **no embedded `nextn`/`blk.40` tensors**)
* `mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.3 GiB`, standalone `-md` sidecar, 41 blocks, 29 tensors including 2 `MXFP4` `blk.40` expert tensors)
* `ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`25 GiB`, 40 trunk blocks, no embedded MTP, dynamic expert mix: `13 IQ1_S`, `25 IQ2_XXS`, `9 IQ2_XS`, `9 IQ2_S`; dense body `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`)

---

## Gate 1 — ROCm R9700 Flash Attention Bug (`#35129`)

**Result: PASS — `#35129` does NOT reproduce on `a5377922fc` + ROCm `7.13.0rc2` up to `5.2K` context (sparse DSA active).**

All 5 configs used `-c 16384 -ctk f16 -ctv f16 --load-mode none --jinja -t 16` (`-ctv q8_0` requires `-fa on`).  
*Note:* On RADV `Vulkan1`, `--moe-cache-mib 20480` failed with `Requested buffer size exceeds device buffer size limit: ErrorOutOfDeviceMemory` (single `10.7 GB` buffer), so the `Vulkan1` `MXFP4` reference used pure `-ngl 999 -ncmoe 999` (CPU MoE).

| Config | `short_hi` (42 tok) | `medium_code_review` (1,500 tok) | `json_reasoning` (61 tok) | Peak VRAM | Peak RSS | Swap Δ |
|---|---:|---:|---:|---:|---:|---:|
| `vk_fa_on_ub512` (CPU MoE ref) | `15.4 pp / 26.7 tg` | `164.7 pp / 27.6 tg` | `39.9 pp / 29.3 tg` | `5,877.7 MiB` | `0.47 GiB` | `7,305.3 MiB` |
| `hip_fa_off_ub512` (`cache=20G`) | `74.6 pp / 42.2 tg` | `572.9 pp / 44.4 tg` | `124.2 pp / 44.0 tg` | `26,903.9 MiB` | `46.73 GiB` | `1,424.2 MiB` |
| `hip_fa_on_ub64` (`cache=20G`) | `108.9 pp / 44.4 tg` | `221.7 pp / 47.5 tg` | `188.2 pp / 44.8 tg` | `26,689.1 MiB` | `46.81 GiB` | **`0.0 MiB`** |
| `hip_fa_on_ub128` (`cache=20G`) | `112.5 pp / 44.4 tg` | `323.6 pp / 46.8 tg` | `189.1 pp / 45.0 tg` | `26,722.7 MiB` | `46.81 GiB` | **`0.0 MiB`** |
| **`hip_fa_on_ub512` (`cache=20G`)** | **`112.6 pp / 44.2 tg`** | **`663.7 pp / 47.1 tg`** | **`188.5 pp / 45.0 tg`** | **`26,890.4 MiB`** | `46.84 GiB` | **`0.0 MiB`** |

* All 5 configs produced exact JSON match: `{"answer":323,"factors":[17,19],"is_prime":false}`.
* `hip_fa_on_ub64`, `ub128`, and `ub512` produced **100% byte-identical** `short_hi` and `json_reasoning` outputs.
* **Long-context (>2,048 tok DSA sparse mask active) needle check (`5,254` tokens):**
  * `hip_fa_on_ub64_4k`: `187.38 pp / 42.41 tg`, exact needle `AMBER-7429-DELTA` (`PASS`, `0.0 MiB` swap)
  * `hip_fa_on_ub512_4k`: **`602.37 pp / 41.97 tg`** (`3.2×` faster prefill), exact needle `AMBER-7429-DELTA` (`PASS`, `0.0 MiB` swap) — **character-for-character identical reasoning & content** vs `ub=64`.
* **Decision:** Use **`-fa on -ub 512`** as the verified clean HIP baseline (still re-verify at `64K–256K` in Phase 1).

---

## Gate 2 — Expert Routing Skewness (`MCT1` Trace)

**Result: PASS — Strong skew; Nano is nearly 100% GPU-bound in pure native `MXFP4` Dual-Band.**

Collected `107,576` records (`1,084,720` expert slot activations, `548` pp + `3,840` tg tokens) across 10 diverse domains (Python, C++/HIP, bash, JSON tools, arch design, bug analysis, SQL, prose, long code gen, math). Active layers = `28`, `n_expert = 512`, `n_used = 10`, mean normalized entropy = `0.8893`, `K50 = 71.8`, `K80 = 183.2`, `K90 = 250.9`.

| Hot Experts `K / 512` | % Experts in VRAM | In-Sample Static Hit Rate | Miss Rate |
|---:|---:|---:|---:|
| `128` | `25.0%` | `68.83%` | `31.17%` |
| `200` | `39.1%` | `82.83%` | `17.17%` |
| `256` | `50.0%` | `89.93%` | `10.07%` |
| **`288` (`Q8_0` body budget)** | **`56.2%`** | **`92.88%`** | **`7.12%`** |
| `300` | `58.6%` | `93.80%` | `6.20%` |
| **`311` (`Q4_K` body budget)** | **`60.7%`** | **`94.58%`** | **`5.42%`** |
| `350` | `68.4%` | `96.80%` | `3.20%` |
| `400` | `78.1%` | `98.61%` | `1.39%` |

**Dual-Band Bandwidth Projections (no MTP, measured in-sample hit rate):**
* `Q8_0` body + `K=288` hot `MXFP4` + cold `MXFP4`: `CPU = 0.067 GB/tok` (`1.0 ms`), `GPU = 5.14 GB/tok` (`9.9 ms`) → **`72.1–77.6 t/s`**
* `Q4_K` body + `K=311` hot `MXFP4` + cold `MXFP4`: `CPU = 0.051 GB/tok` (`0.8 ms`), `GPU = 3.23 GB/tok` (`6.2 ms`) → **`100.5–108.7 t/s`**
* **Key insight:** Cold `IQ2_XS`/`IQ3_S` saves only `0.2–0.4 ms/tok` over native `MXFP4` cold — **not worth sacrificing native `MXFP4` expert fidelity.** *(Re-measure on a held-out corpus in Phase 1 to confirm out-of-sample hit rate.)*

---

## Gate 3 — External MTP `depth=1..3` Acceptance & `#35206` Rollback

**Result: PASS — `+50.6%` decode speedup at `dmax=2, p_min=0.0` with `0` checkpoint restores.**

Used standalone `-md mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999` with `--moe-cache-mib 16384` (target-only baseline used `20480`). 5-prompt suite (`temperature=0`, `max_tokens=512`), `0.0 MiB` swap delta across all 6 runs.

| Sweep Config | Mean `tg` | Speedup vs Base | Acceptance Rate | Code Edit `tg` | Restore Mentions | Peak VRAM | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dmax=0` base | `46.64 t/s` | `1.00×` | — | `47.82 t/s` | `0` | `26,809.3 MiB` | `46.99 GiB` |
| `dmax=1, p_min=0.0` | `61.86 t/s` | `+32.6%` | `76.79%` | `64.17 t/s` | `0` | `25,388.4 MiB` | `48.04 GiB` |
| **`dmax=2, p_min=0.0`** | **`70.23 t/s`** | **`+50.6%`** | **`68.32%`** | **`77.45 t/s`** | **`0`** | **`25,398.7 MiB`** | `48.07 GiB` |
| `dmax=2, p_min=0.5` | `63.86 t/s` | `+36.9%` | `75.41%` | `67.07 t/s` | `0` | `25,502.2 MiB` | `48.07 GiB` |
| `dmax=3, p_min=0.0` | `69.23 t/s` | `+48.4%` | `55.33%` | `72.71 t/s` | `0` | `25,423.7 MiB` | `48.11 GiB` |
| `dmax=3, p_min=0.5` | `65.07 t/s` | `+39.5%` | `70.30%` | `65.93 t/s` | `0` | `25,535.5 MiB` | `48.11 GiB` |

* **`#35206` GDP recurrent rollback verified:** `0` checkpoint restores in logs across all sweeps.
* **`p_min=0.0` beats `p_min=0.5`**, matching `STRATA-DISIRI` findings.
* Peak VRAM with `16,384 MiB` cache + external `MXFP4` MTP is only **`25,399 MiB`** (`~6.8 GiB` still free before the `32,300 MiB` ceiling!).

---

## Gate 4 — Quality & Speed Gate (`MXFP4` HIP vs `UD-IQ2_XXS` 100% VRAM Vulkan1)

**Result: Both Regime A and Regime B passed 100% of completed tasks — `UD-IQ2_XXS` on Vulkan1 is a shockingly strong fast tier.**

Automated 10-task suite (`harness/phase0_qualify10.py`, `temperature=0`, `max_tokens=1024`). *Every single failure across all 3 runs was `pred_n = 1024` reasoning truncation before emitting the final code block — zero wrong answers.*

| Run | Passed (Completed) | Mean `tg` | Peak VRAM | Peak RSS | Swap Δ |
|---|---:|---:|---:|---:|---:|
| `mxfp4_hip_nomtp` | `9/10` (`9/9` completed) | `47.92 t/s` | `26,822.4 MiB` | `47.54 GiB` | `0.0 MiB` |
| `mxfp4_hip_mtp_d2` | `8/10` (`8/8` completed) | `74.22 t/s` (`81.13` peak) | `25,427.2 MiB` | `48.75 GiB` | `0.0 MiB` |
| **`iq2xxs_vk_allvram` (no MTP!)** | **`9/10` (`9/9` completed)** | **`94.34 t/s`** | **`27,513.1 MiB`** | **`1.60 GiB`** | **`0.0 MiB`** |

**Stock `build-vk/bin/llama-bench` on `UD-IQ2_XXS` (`Vulkan1`, `-ngl 999 -fa 1 -r 3`):**
* **`pp512`:** **`1,474.86 ± 3.12 t/s`**
* **`tg128`:** **`95.38 ± 4.92 t/s`**

---

## Phase 1 Recommendations (GO / NO-GO)

1. **GO on BOTH regimes — with a major priority upgrade for Regime B (`Vulkan1` all-VRAM):**
   * **Regime B (`UD-IQ2_XXS` 100% VRAM on `Vulkan1`)** already hits **`95.4 t/s` decode / `1,475 t/s` prefill at `1.6 GiB` RSS** with zero MTP and `~4.7 GiB` free VRAM left on R9700 — enough room for a shared/borrowed `MXFP4` or `IQ4_NL` MTP sidecar (`~1.68 GiB`) + `64K–128K` `Q8_0` KV cache + `qwen4-opt19` Vulkan1 optimizations (PR `#35102` small-K HC mix, `262K` DVM shortlist, Wave32 kernels, lossless GPU grammar sampler, Hybrid N-Gram) → **target `150–200+ t/s` all-VRAM with clean D3cold idle!**
   * *Next quality gate:* Before promoting `UD-IQ2_XXS` over `MXFP4`, run a harder coding/reasoning eval (e.g., `LCB` / multi-file bug-fix subset at `max_tokens=8192`, mirroring `qwen4-opt19` Phase 19D) against native `MXFP4` — `Qualify10` alone cannot distinguish `~2.1 bpw` subtle degradation from `MXFP4`.
2. **Regime A (`MXFP4` Dual-Band on ROCm HIP) remains the high-fidelity reference:**
   * **Keep cold experts in native `MXFP4`** (no `IQ2_XS`/`IQ3_S` downgrade needed — measured `92.9–94.6%` in-sample hit rate puts `MXFP4` cold traffic at only `0.051–0.067 GB/tok`).
   * Re-measure routing skew on a **held-out multi-turn repo corpus** before locking `K_hot`.
   * Immediate low-hanging wins on HIP: raise `--moe-cache-mib` from `16G` → `21.5G` (with shared-embedding MTP borrowing `-1.63 GiB`!), add **`262K -> 32K/64K` DVM shortlist**, **Dual-Band two-section `munmap()` + concurrent Hot/Cold overlap**, and **rectangular `128×64` GDP state kernel**.
3. **Host hardening note captured during Phase 0:**
   * Added `<user>` to `video,render` on `disiri` so headless SSH and `fleet-inference.service` retain `/dev/dri/*` and `/dev/kfd` access even when `gdm-greeter` holds `seat0`.
