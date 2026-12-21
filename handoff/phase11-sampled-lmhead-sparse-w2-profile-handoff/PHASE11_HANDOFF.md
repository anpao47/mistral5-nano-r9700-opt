# Phase 11 Handoff — Sampled `lm_head` Screening, Clean-Quality Single-Pass Sparse `w2`, & Post-`10A`/`10C-2` Hotspot Audit (`mistral5-nano-opt10`)

**Target host:** DISIRI (`ssh -o BatchMode=yes disiri ...`, AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `64 MiB` Infinity Cache)  
**Starting baseline:** Certified **`mistral5-nano-opt9-rc1`** (now **LIVE** in `llama-swap` on `mistral5-nano-coder` & `mistral5-nano-256k`; `llama.cpp` `mistral5-nano-opt9` @ `2bc18fcb06de6641e1da361632a065afee978fc6`, **50 patches**, exact tree SHA `ab675a239882e49303843fbe1038b0a34d78c6cb`; outer repo `main` @ `b36bfd1`, tag `mistral5-nano-opt9-rc1`)  
**Target branch / tag:** `llama.cpp` branch **`mistral5-nano-opt10`** off `2bc18fcb0` → outer repo annotated tag **`mistral5-nano-opt10-rc1`**

---

## 0. High-Level Track Order

1. **Track 11A — Sampled (`temp > 0` / `top_k` / `top_p`) Coarse-to-Fine 262K `lm_head` Screening (`GGML_VK_DISABLE_LMHEAD_SCREEN_SAMPLED=1`):**
   - Extend Track `10A`'s 1-bit shadow screen (`+111 MiB` already allocated) beyond pure greedy `ARGMAX` to feed exact logits from the top-`48..64` blocks (`6,144–8,192` exact `q5_K` rows) into the GPU probabilistic sampler when `temp > 0` (`top_k <= 64` or `top_p < 1.0`, auto-bypassing penalties, `logit_bias`, grammar/JSON, `logprobs`, and `T > 8`).
   - Also inspect the **major `post_opt9_perf_profile.json` finding** in `d2_greedy_mtp`: **`72.8%` of MTP draft calls fell back to full `262K` `q5_K` (`TOP_K K=10`, `~889 us`, `59.06%` of the `1.099 ms` draft step)** and **`27.2%` to `64K` `q5_K`**, bypassing both Track `10A` and Track `10C-2`! Fix or screen `MTP` `262K`/`64K` `TOP_K K=10` (and audit why `DVM3` `32K` fired `0` times on that prompt).
   - **Gates:** top-64 exact recall `>= 99.9%` and KL divergence `< 1e-4` vs unscreened full logits on `canon5`, TBO ON/OFF pass, `qwen4_q10` & `Step 1B 16K` non-regression, warm ABBA `>= +4–7%` on sampled `temp=0.6..0.7, top_p=0.95, top_k=40`.
2. **Track 11B — Clean-Quality Sparse `ReLU²` Column-Major `w2` (`MOE_DOWN_SUM`, `GGML_VK_DISABLE_SPARSE_W2=1`):**
   - `11B-1` (**Quant Quality Gate FIRST — before kernel work**): Phase 10 proved `86.5742%` exact `ReLU²` sparsity, fixed `IQ2_S` zero-codepoint DC bias with deterministic `±1e-7f` sign dither (`PPL 9.1903 → 5.7396`), cut `MOE_DOWN_SUM batch=3` by **`-28.2%`**, and beat `BF16NoIQ1S` prefill by **`+3.6–7.4%`**, **but** fell short of `BF16NoIQ1S` `PPL 5.6578` because it used a uniform all-ones `imatrix` on `MXFP4` double-quant. Test (a) the real **`/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/nemochonk_mxfp4_imatrix.gguf`** (already on DISIRI) + deterministic `±1e-7f` zero-sign dither, and (b) BF16-sourced HTTP `Range` `ffn_down_exps` (or dead-neuron ragged-`K` compaction reclaiming `~400–535 MiB` to fund `IQ3_XXS`/`Q3_K` on sensitive layers + test if `BF16NoIQ1S 1×256K` fits `< 32,300 MiB`).
     - **Quality gate:** held-out PPL `<= 5.67` (vs `BF16NoIQ1S 5.6578`), MTP `acc_rate >= 0.675`, `qwen4_q10 10/10`, `2×64K <= 32,300 MiB`, `0.0` swap.
   - `11B-2` (**Single-Pass Decode/Verify Sparse `MOE_DOWN_SUM`**): Replace Phase 10's 2-stage `KSPLIT=8` `s1 + sync + reduce + sync` (which added 56 extra pipeline drains/step and regressed `d0 -6.25%` / `d2 -3.41%`) with a **single-pass zero-barrier warp-ballot kernel for `n_tok <= 8`** (`M=768`, `0` scratch buffers, `0` LDS), while retaining Phase 10's `+3.6–7.4%` prefill kernel for `n_tok > 16`.
     - **Perf gate:** strictly beat `opt9-rc1` (`BF16NoIQ1S`) on `canon5 d0`, `canon5 d2`, and `pp512/1024/2048`.
3. **Track 11C — Post-`10A`/`10C-2` Top-Hotspot Kernel Audit (Data-Driven from `post_opt9_perf_profile.json`):**
   - Target the measured non-`lm_head` bottlenecks (each kept optimization requires its own `GGML_VK_DISABLE_*=1` kill switch):
     1. **`MTP` draft `DVM3` escalation (`m=262144` `59.06%`, `m=65536` `5.60%` of `1.099 ms` draft step)** — huge low-hanging win if `32K` proxy is being bypassed or `TOP_K K=10` misses `10A` screening.
     2. **`MMID_IQ_W32_RELU_SQR` (`17.39%` `d2` verify / `11.11%` `d0`)** — especially `iq2_xxs m=4096 n=10` (`2,094.76 us` / `12.49%` of `d2` verify).
     3. **`MOE_DOWN_SUM` (`16.06%` `d2` / `8.99%` `d0`)** — covered by Track `11B` or dense tuning if `11B` stops at the quality gate.
     4. **FP32 MoE router matvec (`MUL_MAT_VEC f32 m=512 k=3072`: `418.10 us` / `3.77%` `d0`, `465.62 us` / `2.78%` `d2`)** — investigate FP16/BF16 router check or multi-row/WG tuning (only if bit-exact or PPL/routing-neutral!).
     5. **Data-movement glue (`GET_ROWS` `415.78 us` + `CPY` `400.43 us` + `PAD` `370.84 us` = `1.187 ms` / `7.08%` of `d2` verify; `PAD+CPY` `559.49 us` / `5.04%` of `d0`)** — audit redundant `PAD` / `CPY` nodes.
     6. **`MUL_MAT_VEC_TRIPLE q5q4q5` (`1,958.79 us` / `11.68%` `d2`, `1,783.21 us` / `16.06%` `d0`)** and **`GATED_DELTA_NET` (`470.69 us` / `2.81%` `d2`)**.
4. **Track 11D — Read-Only Upstream `llama.cpp` Rebase Dry-Run:**
   - Fetch `origin/master` read-only and dry-run rebase all 50+ patches (report Vulkan & non-Vulkan overlaps; **zero external push, zero PRs**).
5. **Track 11E — Certification (Gates 1–4 incl. 60-min Soak & all 12+ kill switches), Patch Export + `git am --3way` Verify, Stage `builds/mistral5-nano-opt10-rc1/bin/`, Tag `mistral5-nano-opt10-rc1`, Report & Push.**

---

## 1. Starting Baseline (`mistral5-nano-opt9-rc1`, **LIVE**)

- **Host:** DISIRI (`ssh -o BatchMode=yes disiri ...`, AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `64 MiB` Infinity Cache, `59.2 GiB` usable RAM)
- **Outer repo:** `/home/<user>/Projects/mistral5-nano-r9700-opt` (`origin` `git@github.com:anpao47/mistral5-nano-r9700-opt.git`, `main` @ `b36bfd1`, annotated tag **`mistral5-nano-opt9-rc1`**)
- **`llama.cpp`:** `/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp` branch `mistral5-nano-opt9` @ **`2bc18fcb06de6641e1da361632a065afee978fc6`** (**50 patches** off `a5377922fc65d365f423e58a6999dbbfddbda2bd`, exact tree SHA **`ab675a239882e49303843fbe1038b0a34d78c6cb`**) — create local branch **`mistral5-nano-opt10`** off `2bc18fcb0`.
- **Live deployment (`fleet-inference.service` @ `http://<DISIRI_HOST>:8000`):**
  - Promoted to **`builds/mistral5-nano-opt9-rc1/bin/`** on `2026-12-21` (aliases `mistral5_nano_opt9_2x64k`, `mistral5_nano_opt9_1x256k`).
  - Verified live smoke tests: `mistral5-nano-coder` HTTP 200 (`31,265.7 MiB`, `0.0` swap), `mistral5-nano-256k` HTTP 200 (`29,339.6 MiB`, `0.0` swap), idle after restart `57.1 MiB`.
  - Backup before promotion: `/home/<user>/.config/llama-swap/config.yaml.bak-pre-opt9-rc1` (plus `bak-pre-opt{5,6,7}-rc1`).
  - Frozen rollback binaries (DO NOT MODIFY): `builds/mistral5-nano-opt{5,6,7,8,9}-rc1/bin/`.
- **Certified Phase 10 metrics (`handoff/PHASE10_REPORT.md`, `runs/phase10/MANIFEST.json`):**
  - `llama-bench d=0` (`LMHEAD_SCREEN` bypassed in bench): stock `2,443.75/3,044.69/3,067.12 pp / 121.35 tg`; `BF16NoIQ1S` `2,368.66/2,945.30/2,961.90 pp / 119.92 tg`
  - `llama-bench d=8192`: stock `2,413.10/2,811.40/2,758.54 pp / 115.81 tg`; `BF16NoIQ1S` `2,332.95/2,725.73/2,676.29 pp / 114.71 tg`
  - `canon5` greedy `d=0` ABBA (Track 10A): stock **`131.60 t/s`**, `BF16NoIQ1S` **`130.92 t/s`**
  - `canon5` warm MTP `dmax=2`: stock **`167.45 t/s` (`acc 0.6590`)**, `BF16NoIQ1S` **`172.38 t/s` (`acc 0.6782`)**
  - `code_edit_spec` (`12/12` SHA-256 bit-exact to P9): stock **`422.97 t/s`**, `BF16NoIQ1S` **`371.80 t/s`**
  - `2×64K (t=80, mc=32)` ITL p99: stock `80.8/77.5 ms` (`dual_32k 25.910 s`), `BF16NoIQ1S` `80.5/79.8 ms` (`dual_32k 26.476 s`)
  - `stock_q10` / `qwen4_q10`: **`10/10` (`167.21`)** / **`10/10` (`169.78`)**
  - `Step 1B 16K`: **`20/20` (`trunc=0`, `162.24 t/s`, `695.23 s`)**
  - `spb40`: **`40/40` (`trunc=0`, `104.20 t/s`, `200.81 s`)**
  - `Qualify10 @ 1024`: **`7/10` (`169.81 t/s`; `t07, t09 PASS @ 4096`)**
  - Gate 1 max required VRAM: **`31,259.4 MiB / 0.0 swap`** (`promoted_1x256k` info `32,616.1 MiB`)
  - Gate 2: **`28,238/28,239`** (`known_flake_only=True`: `q4_K MUL_MAT_ID_SHARED` SWIGLU NaN) + **`12/12` kill switches PASS**
  - Gate 4 60-min soak (`BF16NoIQ1S 2×64K`): **`2,521 req / 0 err / -0.262% drift / 31,285.4 MiB / 0.0 swap / 57.1 MiB idle`**

---

## 2. Fresh Post-`10A`/`10C-2` Kernel Profile (`runs/phase10/profiles/post_opt9_perf_profile.json`)

Measured with `GGML_VK_PERF_LOGGER=1` on `builds/mistral5-nano-opt9-rc1/bin/llama-server` (`BF16NoIQ1S`, `127.0.0.1:18080`, `-c 16384 -np 1 -ctk q8_0 -ctv q8_0 -fa on --backend-sampling`):

### `d0_greedy` (`63` decode blocks, mean **`11.104 ms`**, `lm_screen=64`, `full_q5k=0`)
| Op | Calls/step | us/step | % of step |
|---|---:|---:|---:|
| `MUL_MAT_VEC` | `176.0` | `2,568.79` | `23.13%` |
| `MUL_MAT_VEC_TRIPLE` (`q5q4q5`) | `32.0` | `1,783.21` | `16.06%` |
| `MMID_IQ_W32_RELU_SQR` (`iq2_xxs` `890`, `iq2_xs` `344`) | `28.0` | `1,234.00` | `11.11%` |
| `MOE_DOWN_SUM` (`iq2_s` `591`) | `28.0` | `997.89` | `8.99%` |
| `MUL_MAT+SCALE+TANH+SCALE+RELU+SQR` | `32.0` | `664.67` | `5.99%` |
| `MUL_MAT+SILU` (`q6_K m=1536`) | `32.0` | `425.06` | `3.83%` |
| `MUL_MAT_VEC f32 m=512 k=3072` (router, inside `MUL_MAT_VEC`) | `28.0` | `418.10` | `3.77%` |
| `RMS_NORM+SCALE` | `64.0` | `373.83` | `3.37%` |
| `PAD` | `64.0` | `356.09` | `3.21%` |
| `LMHEAD_SCREEN_ARGMAX` (`q5_K 262K`) | `1.0` | **`278.53`** | **`2.51%`** |

### `d0_sampled` (`temp=0.7, top_p=0.95, top_k=40`, `63` decode blocks, mean **`11.686 ms`**, `lm_screen=0`, `full_q5k=64`)
- Full `MUL_MAT_VEC q5_K m=262144 n=1 k=3072` fires **every token**: **`894.51 us` (`7.65%`)** — **`+615.98 us` slower** than `d0_greedy` (`278.53 us`), directly proving the Track `11A` opportunity (`~+5.3%` step time even before speculative verification).
- All other ops match `d0_greedy` within noise (`MUL_MAT_VEC_TRIPLE 1,779.79 us`, `MMID_IQ_W32_RELU_SQR 1,223.61 us`, `MOE_DOWN_SUM 978.19 us`).

### `d2_greedy_mtp` (`target_verify`: `41` blocks, mean **`16.769 ms`**, `lm_screen=43` incl. verify)
| Op | Calls/step | us/step | % of step |
|---|---:|---:|---:|
| `MMID_IQ_W32_RELU_SQR` (`iq2_xxs` `2,095`, `iq2_xs` `822`) | `28.0` | **`2,916.64`** | **`17.39%`** |
| `MUL_MAT_VEC` (`q5_K 3072×4096` `905`, `q6_K` `526`, `f32` router `466`) | `168.2` | `2,741.94` | `16.35%` |
| `MOE_DOWN_SUM` (`iq2_s` `1,628`, `iq2_xxs` `469`) | `28.0` | **`2,692.61`** | **`16.06%`** |
| `MUL_MAT_VEC_TRIPLE` (`q5q4q5`) | `32.0` | `1,958.79` | `11.68%` |
| `MUL_MAT+SCALE+TANH+SCALE+RELU+SQR` | `32.0` | `868.41` | `5.18%` |
| `MUL_MAT+SILU` | `32.0` | `536.43` | `3.20%` |
| `GATED_DELTA_NET` | `32.0` | `470.69` | `2.81%` |
| `MUL_MAT+ADD` (`q8_0 m=3072`) | `28.0` | `420.21` | `2.51%` |
| `GET_ROWS` | `97.0` | `415.78` | `2.48%` |
| `CPY` | `128.0` | `400.43` | `2.39%` |
| `LMHEAD_SCREEN_ARGMAX` (`n=3` verify) | `1.0` | `393.20` | `2.34%` |
| `PAD` | `64.0` | `370.84` | `2.21%` |
| `TOPK_MOE_SIGMOID_NORM_BIAS` | `28.0` | `326.92` | `1.95%` |

### `d2_greedy_mtp` (`mtp_draft`: `81` blocks, mean **`1.099 ms`** — **KEY FINDING!**)
| Signature | Calls/draft | us/draft | % of draft |
|---|---:|---:|---:|
| **`MUL_MAT_VEC q5_K m=262144 n=1 k=3072` (`TOP_K K=10`)** | **`0.73`** | **`648.76`** | **`59.06%`** |
| **`MUL_MAT_VEC q5_K m=65536 n=1 k=3072`** | **`0.27`** | **`61.56`** | **`5.60%`** |
| `MUL_MAT_ID+SCALE+TANH+SCALE+RELU+SQR` (`mxfp4`) | `1.00` | `44.52` | `4.05%` |
| `MOE_DOWN_SUM` (`mxfp4`) | `1.00` | `37.43` | `3.41%` |
| `TOP_K K=10 (262144,1,1,1)` | `0.73` | `14.07` | `1.28%` |

> **Actionable Phase 11 Insight:** In `d2_greedy_mtp`, `m=32768` fired **0 times** while `m=262144` fired **59/81 times (`72.8%`)** and `m=65536` fired **22/81 times (`27.2%`)** using `TOP_K K=10`, completely bypassing both Track `10A` (`ARGMAX`-only) and Track `10C-2` (`32K` proxy). Even recovering half of that `~710 us` draft-head cost cuts **`~0.7 ms` per verify round (`+4–5%` on `d2`)**.

---

## 3. Hard Invariants

1. **NEVER modify:** `builds/mistral5-nano-opt{5,6,7,8,9}-rc1/`, `ud-iq2-xxs/`, `mxfp4/`, `qwen4-35b-a3b/`, `BF16NoIQ1S`, `MXFP4Edge6`, `fleet-inference.service`, `/home/<user>/.config/llama-swap/config.yaml`, `config.yaml.bak-pre-opt{5,6,7,9}-rc1`, `Qwen4_35B_A3B Optimization/`, `DISIRI_MODEL_OPTIMIZATION/`, `runs/phase0..10/`, `harness/phase1_hard_quality_gate.py`, or OS drivers. Any new GGUF must be strictly additive.
2. **NEVER push** to external upstream `llama.cpp` remotes. **NEVER open** a GitHub PR or Draft PR.
3. **GPU hygiene:** Stop/unload live `llama-swap` workers cleanly before `:18080` benchmarks (restart `fleet-inference.service` if needed to free VRAM — verify `card1` VRAM `< 500 MiB`), bind test servers to `127.0.0.1:18080`, pass `--device Vulkan1`, `export PATH="$PWD/.venv/bin:$PATH"` before `cmake --build build-vk`, keep peak VRAM `< 32,300 MiB` and `0.0 MiB` swap delta, leave no bulky `.log` files in git.
4. **Acceptance bar:** Every kept optimization requires its own `GGML_VK_DISABLE_*=1` kill switch, targeted TBO ON/OFF pass, bit-exact parity (`5/5` greedy, or exact recall `>= 99.9%` / KL `< 1e-4` for sampled `11A`), and warm ABBA win.
5. **Do NOT retry** anything in `state_phase11.json`'s `do_not_retry` list.

---

## 4. Available Source Assets for Track 11B-1
- `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/nemochonk_mxfp4_imatrix.gguf` (`541.8 MiB`, already on DISIRI — NOT used in Phase 10's `10D` probe, which passed uniform all-ones!).
- `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf` (read-only baseline).
- `/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (read-only).
- Phase 10 builder reference: `scripts/phase10_10d_build_gguf.py` & `scripts/phase10_10d_build_sparse_w2.cpp` (keep the deterministic `±1e-7f` xorshift32 zero-sign dither that fixed `IQ2_S` DC bias!).
