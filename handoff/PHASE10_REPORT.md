# Phase 10 Certified Report — `mistral5-nano-opt9-rc1`

**Host:** DISIRI (AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `64 MiB` Infinity Cache)  
**Date:** 2026-12-21  
**`llama.cpp` branch:** `mistral5-nano-opt9` @ `2bc18fcb06de6641e1da361632a065afee978fc6`  
**Upstream base:** `a5377922fc65d365f423e58a6999dbbfddbda2bd` (**50 patches**, exact tree SHA `ab675a239882e49303843fbe1038b0a34d78c6cb`)  
**Outer-repo tag:** `mistral5-nano-opt9-rc1`  
**Live `llama-swap` status:** **UNCHANGED** (`builds/mistral5-nano-opt{5,6,7,8}-rc1/`, `/home/<user>/.config/llama-swap/config.yaml`, and `fleet-inference.service` untouched; `builds/mistral5-nano-opt9-rc1/bin/` staged in gitignored `builds/`).

---

## 1. Executive Summary

Phase 10 delivered **2 verified, bit-exact commits** on `llama.cpp` branch `mistral5-nano-opt9` (off `017e0de75`, **50 total commits** off `a5377922`), **50/50 clean `git am --3way` replay patches** (exact tree SHA match `ab675a239882e49303843fbe1038b0a34d78c6cb`), **12/12 active `GGML_VK_DISABLE_*` kill switches**, **12/12 bit-exact SHA-256 parity** on `code_edit_spec` vs Phase 9, **zero quality regressions**, and **all 4 certification gates PASS** (incl. `60-min` guarded soak: **`2,521` requests, `0` errors, `-0.262%` drift, flat `31,285.4 MiB` VRAM**).

Headline improvements over certified Phase 9 (`mistral5-nano-opt8-rc1`):
- **Warm MTP `canon5` (`dmax=2`, `-np 1`):** stock **`160.02 → 167.45 t/s` (`+4.64%`, `acc 0.6590`)**, `BF16NoIQ1S` **`161.50 → 172.38 t/s` (`+6.74%`, `acc 0.6782`)**.
- **Greedy non-spec decode (`llama-server d=0`, Track 10A ABBA):** stock **`121.20 → 131.60 t/s` (`+8.58%`)**, `BF16NoIQ1S` **`120.45 → 130.92 t/s` (`+8.69%`)**. *(Raw `llama-bench` bypasses greedy argmax screening as designed, staying at parity `121.35` / `119.92`.)*
- **Agentic & coding quality suites:**
  - `Step 1B 16K` (`BF16NoIQ1S`): **`20/20` (`trunc=0`)**, **`155.14 → 162.24 t/s` (`+4.58%`, `726.83 → 695.23 s`, `-31.60 s`)**.
  - `stock_q10` / `promoted_qwen4_q10`: **`10/10` / `10/10`**, **`159.75 → 167.21` (`+4.67%`)** / **`162.16 → 169.78 t/s` (`+4.70%`)**.
  - `Qualify10 @ 1024`: **`7/10`**, **`162.95 → 169.81 t/s` (`+4.21%`)** (`t07, t09 PASS @ 4096`).
  - `code_edit_spec` (5-edit mean, **`12/12` SHA-256 bit-exact vs P9**): stock **`419.88 → 422.97 t/s` (`+0.74%`)**, `BF16NoIQ1S` **`368.01 → 371.80 t/s` (`+1.03%`)**.
  - `spb40` (`BF16NoIQ1S`, 2-conc): **`40/40` (`trunc=0`)**, **`104.99 → 104.20 t/s`** (`-0.75%`, `198.29 → 200.81 s`, within run variance).
- **Peak VRAM (Gate 1 `promoted_2x64k`):** **`31,595.4 → 31,259.4 MiB` (`-336.0 MiB`)**, `1,040.6 MiB` headroom under `32,300 MiB`, `0.0 MiB` swap.
- **60-min guarded soak (`BF16NoIQ1S 2×64K`, `t=80, mc=32`):** **`2,413 → 2,521` reqs (`+108`, `+4.48%`)**, **`0` err**, **`-0.262%` drift**, flat **`31,285.4 MiB`** VRAM (`0.0` swap), **`57.1 MiB`** idle after.

---

## 2. Certified Phase 9 (`opt8-rc1`) vs Phase 10 (`opt9-rc1`) Comparison

| Metric | Phase 9 (`opt8-rc1`) | **Phase 10 (`opt9-rc1`)** | Delta |
|---|---:|---:|---:|
| `llama-bench d=0` stock `pp512 / pp1024 / pp2048 / tg128`\* | `2,444.53 / 3,055.55 / 3,070.04 / 121.44` | `2,443.75 / 3,044.69 / 3,067.12 / 121.35` | parity |
| `llama-bench d=0` `BF16NoIQ1S` `pp512 / pp1024 / pp2048 / tg128`\* | `2,367.98 / 2,953.28 / 2,966.92 / 120.15` | `2,368.66 / 2,945.30 / 2,961.90 / 119.92` | parity |
| `llama-bench d=8192` stock `pp512 / pp1024 / pp2048 / tg128`\* | `2,425.58 / 2,808.37 / 2,760.69 / 115.84` | `2,413.10 / 2,811.40 / 2,758.54 / 115.81` | parity |
| `llama-bench d=8192` `BF16NoIQ1S` `pp512 / pp1024 / pp2048 / tg128`\* | `2,335.44 / 2,731.29 / 2,678.62 / 114.72` | `2,332.95 / 2,725.73 / 2,676.29 / 114.71` | parity |
| `canon5` greedy `d=0` ABBA (Track 10A) stock / `BF16NoIQ1S` | `121.20 / 120.45` | **`131.60 / 130.92`** | **`+8.58% / +8.69%`** |
| `canon5` warm MTP `dmax=2` stock (`acc`) | `160.02` (`0.6590`) | **`167.45` (`0.6590`)** | **`+4.64%`** |
| `canon5` warm MTP `dmax=2` `BF16NoIQ1S` (`acc`) | `161.50` (`0.6782`) | **`172.38` (`0.6782`)** | **`+6.74%`** |
| `code_edit_spec` stock / `BF16NoIQ1S` (5-edit mean) | `419.88` / `368.01` | **`422.97` / `371.80`** | **`+0.74% / +1.03%`** (`12/12` SHA-256 exact) |
| `hermes_cache` stock `cold / a_warm / b_warm / sys_mut / aux` | `3183.2 / 102.5 / 95.4 / 7168 (258.0ms) / True` | `3185.7 / 104.1 / 97.9 / 7168 (266.8ms) / True` | parity |
| `hermes_cache` `BF16NoIQ1S` `cold / a_warm / b_warm / sys_mut / aux` | `3242.8 / 104.7 / 93.5 / 7168 (263.4ms) / True` | `3255.0 / 107.2 / 96.9 / 7168 (265.4ms) / True` | parity |
| `2×64K (t=80,mc=32)` ITL p99 `c16 / c32` stock (`dual_32k`) | `79.0 / 77.9 ms` (`26.005 s`) | **`80.8 / 77.5 ms` (`25.910 s`)** | `c32 -0.4 ms`, **`-0.095 s`** |
| `2×64K (t=80,mc=32)` ITL p99 `c16 / c32` `BF16NoIQ1S` (`dual_32k`) | `81.3 / 80.6 ms` (`26.476 s`) | **`80.5 / 79.8 ms` (`26.476 s`)** | **`-0.8 / -0.8 ms`**, parity |
| `2×64K` anchor `mc=64` stock / BF16 (`dual_32k`) | `100.0/100.0 (25.928)` / `104.3/103.4 (26.472)` | **`99.8/99.5 (25.891)` / `104.1/102.8 (26.424)`** | faster |
| `2×64K` anchor `mc=128` stock / BF16 (`dual_32k`) | `139.2/138.4 (26.046)` / `145.5/145.2 (26.419)` | **`137.9/138.2 (25.968)` / `144.9/145.0 (26.427)`** | faster/parity |
| `stock_q10` / `promoted_qwen4_q10` | `10/10 (159.75)` / `10/10 (162.16)` | **`10/10 (167.21)` / `10/10 (169.78)`** | **`+4.67% / +4.70%`** |
| `Step 1B 16K` (`BF16NoIQ1S`) | `20/20` (`trunc=0`, `155.14 t/s`, `726.83 s`) | **`20/20` (`trunc=0`, `162.24 t/s`, `695.23 s`)** | **`+4.58%` (`-31.60 s`)** |
| `spb40` (`BF16NoIQ1S`, 2-conc) | `40/40` (`trunc=0`, `104.99 t/s`, `198.29 s`) | **`40/40` (`trunc=0`, `104.20 t/s`, `200.81 s`)** | `-0.75%` (`+2.52 s`, parity) |
| `Qualify10 @ 1024` (`BF16NoIQ1S`) | `7/10` (`162.95 t/s`, `t07,t09 PASS @ 4096`) | **`7/10` (`169.81 t/s`, `t07,t09 PASS @ 4096`)** | **`+4.21%`** |
| Gate 1 max required VRAM / swap | `31,595.4 MiB` / `0.0 MiB` (`2×64K`) | **`31,259.4 MiB` / `0.0 MiB`** (`idle 57.1 MiB`) | **`-336.0 MiB`** |
| Gate 2 `test-backend-ops -b Vulkan1` / toggles | `28,238/28,239` (known flake†) / `10/10` | **`28,238/28,239` (known flake†) / `12/12`** | PASS |
| Gate 4 60-min soak (`BF16NoIQ1S 2×64K`) | `2,413 req / 0 err / -0.256% / 31,147.4 MiB` | **`2,521 req / 0 err / -0.262% / 31,285.4 MiB`** | **`+108 req`, PASS** |

\*`llama-bench` evaluates logits without a greedy `ARGMAX` sampler node, so Track 10A's `LMHEAD_SCREEN_ARGMAX` intentionally auto-bypasses inside `llama-bench`. Real `llama-server` greedy decode and speculative verify runs activate the screening kernel.  
†Pre-existing random upstream flake: `MUL_MAT_ID_SHARED(type=q4_K,n=1,skip=0,type_dst=bf16)` SWIGLU NaN at idx `82` (neither Phase 10 commit touches `q4_K` or `MUL_MAT_ID_SHARED`).

---

## 3. Kept Phase 10 Commits (2 Commits, 50 Total off `a5377922`)

1. **`e54701223`** (`e547012238fa7287e6bee9b6c6290cd46414ae2c`, Track `10A`) — `ggml-vulkan: add lossless 2-stage 1-bit coarse-to-fine Q5_K lm_head argmax screening (10A)`
   - Runtime kill switch: **`GGML_VK_DISABLE_LMHEAD_SCREEN=1`**.
   - Ports Aktor Lab `Wave-2` 1-bit coarse-to-fine `Q5_K` screen (`+111 MiB` 1-bit shadow, top-48 of 2,048 blocks = `6,144` exact rows/token, auto-bypass for non-greedy `temp>0`, `repeat_penalty`, `logit_bias`, grammar/JSON, `logprobs`, and `T>8`).
   - Verified (`runs/phase10/track10a/10a_verify.json`):
     - TBO ON & OFF: `MUL_MAT 3561/3561`, `ARGMAX 10/10`, `PAD 39/39`.
     - Parity: **`20/20` bit-exact** (`5/5` across `stock_d0`, `stock_d2`, `promoted_d0`, `promoted_d2`).
     - Warm ABBA: `stock_d0 121.20→131.60 (+8.58%)`, `promoted_d0 120.45→130.92 (+8.69%)`, `stock_d2 160.44→167.04 (+4.11%)`, `promoted_d2 161.54→169.37 (+4.85%)`.
     - Auto-bypass checks: **`6/6` PASS** (`temp_0.7`, `repeat_penalty`, `logit_bias`, `json_object`, `logprobs`, `reasoning_budget_16` active with `31` screened calls).
2. **`2bc18fcb0`** (`2bc18fcb06de6641e1da361632a065afee978fc6`, Track `10C-2`) — `ggml-vulkan: add Infinity-Cache-resident 2-bit proxy draft head for MTP DVM3 Q5_K (10C-2)`
   - Runtime kill switch: **`GGML_VK_DISABLE_DRAFT_PROXY_HEAD=1`**.
   - Profiling discovered `mtp.output_pruned_32k.weight` is **`Q5_K` (`~66 MiB`, `118.48–121.20 us`, min `116.76 us`)**, not `Q8_0` (`102 MiB`).
   - v1 (LDS `sh_x[3072]` + `barrier()`, `8,192` WGs) ran at `296.14 us` due to redundant `data_b` copy. v2 eliminated LDS/barriers completely (`16 rows/WG` = `4 rows/subgroup × 4 subgroups`, `vec4` L0-cached `x` reuse, `32K` rows = `24.0 MiB` quants + `3.0 MiB` scales = **`+27.0 MiB` VRAM**), fitting cleanly in the R9700 `64 MiB` Infinity Cache: **`mean 98.55 us (min 71.32 us)`** incl. 1-time pack (`16K` variant: `mean 56.29 us, min 41.32 us`, dropped `acc` by `-0.0011`, so `32K` selected for `0.0000` `acc_rate` drop).
   - Verified (`runs/phase10/track10c/10c2_verify.json`, `mtp_draft_profile.json`):
     - Parity: **`20/20` bit-exact** (`5/5` across `stock_d0`, `stock_d2`, `promoted_d0`, `promoted_d2`).
     - Warm ABBA: **`promoted_d2 168.75→172.65 t/s (+2.31%, acc=0.6782)`**, **`stock_d2 167.53→167.82 t/s (+0.17%, acc=0.6590)`** (`16K` vs `32K` sweep: `off 169.41`, `32k 172.53 acc 0.6782`, `16k 172.56 acc 0.6771`).

### Active Kill Switches (All 12/12 Verified in Gate 2)

| Phase | Kill Switch | Gate 2 Verification |
|---|---|---|
| 7 | `GGML_VK_DISABLE_QKV_CONCAT_64` | PASS (`pp64`: `qkv_concat 32→0`) |
| 7 | `GGML_VK_DISABLE_PREFILL_CONV_NOCOPY` | PASS (`pp1024`: `pconv 8.992→15.378 ms`, `3027.08→2973.44 t/s`) |
| 7 | `GGML_VK_DISABLE_MMID_ACT_FUSE` | PASS (`pp1024`: `mmid_act_tanh 32→60`, `1.483→16.279 ms`) |
| 7 | `GGML_VK_DISABLE_MMID_DOWN_SUM_PREFILL` | PASS (`pp1024`: `mmid_prefill_mul 28→0`) |
| 7 | `GGML_VK_DISABLE_FUSED_Q8_1` | PASS (retest `r=5`: `ON 73.29` vs `OFF 72.72 t/s`) |
| 7 | `GGML_VK_DISABLE_DECODE_QKV_TRIPLE` | PASS (`pp1`: `triple_qkv 32→0`, `dual_q5k 0→32`) |
| 7 | `GGML_VK_DISABLE_DECODE_MULTI_PROJ` | PASS (`pp1`: `triple_qkv 32→0`, `dual_q5k 0→0`) |
| 8 | `GGML_VK_DISABLE_FINE_SYNC` | PASS (`tg128`: `ON 120.76` vs `OFF 119.47 t/s`) |
| 9 | `GGML_VK_DISABLE_MMID_W32_OPT` | PASS (`pp3`: `mmid_iq_w32 2.824→2.905 ms`, TBO `MUL_MAT_ID 1780/1780`) |
| 9 | `GGML_VK_DISABLE_MOE_DOWN_OPT` | PASS (`pp3`: `moe_down_sum 2.441→2.627 ms`, TBO `MUL_MAT_ID 1780/1780`) |
| **10** | **`GGML_VK_DISABLE_LMHEAD_SCREEN`** | PASS (Track 10A TBO ON/OFF `MUL_MAT 3561/3561`, `ARGMAX 10/10`, `PAD 39/39`) |
| **10** | **`GGML_VK_DISABLE_DRAFT_PROXY_HEAD`** | PASS (Track 10C-2 `5/5` × 4 parity, Gate 2 full TBO) |

---

## 4. Audited & Reverted Phase 10 Experiments (Do Not Retry As-Is)

| Track | Experiment | Result & Root Cause | Artifact |
|---|---|---|---|
| `10B-1` | Standalone `cb_eval` expert-dedup profile (`BF16NoIQ1S`) | `T=1 0.00%`, `T=2 13.24%`, **`T=3 20.50%`**, **`T=4 26.86%`**, **`T=5 31.60%`** (passed `>=20%` gate for `T>=3`). | `runs/phase10/profiles/10b1_expert_dedup_profile.json` |
| `10B-2` | On-device verify-window expert deduplication (v1 2-dispatch + v2 single-dispatch zero-barrier) | **REVERTED.** Both v1 (`promoted_d2 169.66→164.80`, `-2.86%`, `stock_d2 -2.70%`) and v2 (`169.43→166.56`, `-1.69%`, `ALLOW_NE11 -1.76%`) passed TBO `MUL_MAT_ID 1780/1780` and `5/5` parity (`acc 0.6782`), **but regressed throughput**: duplicate experts already hit the `64 MiB` Infinity Cache at `T=3..5` while dedup adds scalar scan branching and CU wave imbalance. | `runs/phase10/track10b/10b2_verify.json` |
| `10C-1` | Full-accept verify rollback audit (`rs_replay=true`, `n_rs_seq=28`) | **No-op already in place.** `spec_ckpt.update_tgt/load_tgt` disabled for `n_draft <= 28`; `llama_memory_recurrent_seq_rm` is already skipped on `n_rollback==0`. | `runs/phase10/profiles/10c1_rollback_audit.json` |
| `10C-3` | Hybrid `MTP + SuffixDrafter::propose_after` & adaptive depth `d4` (`0.75/0.85..0.90/0.95`) | **REVERTED.** `d2_propose_after`: `172.93→165.18 (-4.48%, 2/5 parity)`; `d4` adaptive: `133.47–142.85 (-17.39% to -22.82%, 1–2/5 parity)`; `d4` no-`propose_after`: `145.95 (-15.60%, 2/5 parity)`. Also regressed `code_edit_spec` (`299.77→283.89 / 291.48 t/s`). | `runs/phase10/track10c/10c3_verify.json` |
| `10D` | `86.57%`-sparse `ReLU²` column-major `w2` `MOE_DOWN_SUM` + dead-neuron zeroing/permutation (`19 IQ2_S + 9 IQ2_XS`, `+216 MiB`) | **REVERTED (promising prefill/kernel proof for Phase 11).** Exact sparsity measured **`86.5742%`** (`74.17%–93.63%`, `1,272,835` exact dead cols match). Fixed **`IQ2_S` zero-codepoint DC bias** (`PPL 9.1903 → 5.7396`, `blk.3 cos 0.839→0.9768`, `blk.15 cos 0.869→0.9875`) via deterministic `±1e-7f` xorshift32 zero-sign dither on live columns. Kernel v2 (`KSPLIT=8` 1-Wave32/superblock) cut **`MOE_DOWN_SUM batch=3` `1,787.04 → 927.07 us` (`-48.1%` vs sparse_off; `-28.2%` vs BF16 `2,638 → 1,895 us`, `iq2_s 70.39 us / 2,681 GFLOPS`, `iq2_xs 61.91 us / 3,048 GFLOPS`)** and beat `BF16NoIQ1S` prefill (**`pp512 2255.37→2421.08 +7.35%`, `pp1024 3001.22→3136.37 +4.50%`, `pp2048 2972.82→3080.95 +3.64%`**), `qwen4_q10 10/10 (169.81)`, `2×64K 31,370.9 MiB`, `TBO 1780/1780`, `5/5` parity. Reverted cleanly because `MXFP4` double-quant **`PPL 5.7396` (`+0.0818` vs `BF16NoIQ1S 5.6578`, >`5.72` gate)**, lowered MTP `acc_rate` (`0.6782→0.6418`), and added 56 `s1+sync+reduce+sync` pipeline drains/step (`canon5 d0 130.97→122.79 -6.25%`, `d2 172.65→166.76 -3.41%`). Experimental GGUF deleted. | `runs/phase10/profiles/10d1_relu2_sparsity.json`, `runs/phase10/track10d/10d1_quant_probe.json`, `10d1_build.json`, `10d_verify.json` |

---

## 5. Gate 1–4 Verification Summary

- **Gate 1 — VRAM & Swap Ceiling** (`runs/phase10/gate1/gate1_vram.json`): **`all_required_passed = True`** (`t=80, mc=32`):
  - `stock_1x64k`: `28,323.8 MiB` / `0.0` swap (`PASS`)
  - `stock_2x64k`: `29,219.4 MiB` / `0.0` swap (`PASS`)
  - `stock_1x256k`: `30,732.2 MiB` / `0.0` swap (`PASS`)
  - `promoted_1x64k`: `30,699.9 MiB` / `0.0` swap (`PASS`)
  - `promoted_2x64k`: **`31,259.4 MiB`** / `0.0` swap (`PASS`, **`-336.0 MiB` vs P9**)
  - `promoted_1x256k` (informational): `32,616.1 MiB` / `0.0` swap (above `32,300 MiB` ceiling, non-required)
  - Idle VRAM after every run: `57.1 MiB`.
- **Gate 2 — Backend Ops & Kill Switches** (`runs/phase10/gate2/gate2_ops.json`): **`all_checks_passed = True`** (`known_flake_only = True`, `12/12` toggles `True`, idle `57.1 MiB`).
  - Full `test-backend-ops test -b Vulkan1`: `28,238/28,239`, failing solely on the pre-existing random upstream flake `MUL_MAT_ID_SHARED(type=q4_K,n=1,skip=0,type_dst=bf16)` SWIGLU NaN at idx `82`.
  - `fused_q8_1_toggle` showed a transient `r=1` dip (`58.9` vs `63.74`); retested at `r=5` → `ON 73.29` vs `OFF 72.72 t/s` (`PASS`).
- **Gate 3 — Certified Suite & Patch Replay** (`runs/phase10/gate3/`): All suites passed (section 2). All **`50`** exported patches in `patches/` replayed via `git am --3way` onto `a5377922fc65d365f423e58a6999dbbfddbda2bd` with **exact tree SHA match `ab675a239882e49303843fbe1038b0a34d78c6cb`** (`patch_replay_verify.json`).
  - `code_edit_spec` SHA-256 parity vs Phase 9: **`6/6` stock (`exact: true`) + `6/6` promoted (`exact: true`) = `12/12` bit-exact**.
  - `Qualify10 @ 4096` diagnostic (`gate3_promoted_qualify10_4096_diag.json`): `t07_expr_eval` `PASS` (`1,340 tok`, `166.14 t/s`), `t09_math_modexp` `PASS` (`1,366 tok`, `182.74 t/s`), `t01_merge_intervals` `FAIL` (`AssertionError`, `378 tok`).
- **Gate 4 — 60-Min Guarded Soak** (`runs/phase10/gate4/gate4_soak.json`): **`passed = True`** on `BF16NoIQ1S 2×64K (t=80, mc=32)` — `3,604.4 s`, **`2,521` requests**, `0` errors, `841` probes (`171.96 → 171.51 t/s`, **`drift_pct = -0.262%`**), flat **`31,285.4 MiB`** VRAM, `1.7 GiB` RSS, `0.0` swap, `57.1 MiB` idle after; max hwmon `edge 64.0°C`, `junction 86.0°C`, `mem 82.0°C`, `PPT 300.0 W`.

---

## 6. Proposed **UNAPPLIED** `llama-swap` `config.yaml` Diff (`opt7-rc1 → opt9-rc1`)

*(NOT applied. Live `/home/<user>/.config/llama-swap/config.yaml`, `fleet-inference.service`, and rollback directories `builds/mistral5-nano-opt{5,6,7,8}-rc1/bin/` remain untouched.)*

```diff
--- /home/<user>/.config/llama-swap/config.yaml
+++ /home/<user>/.config/llama-swap/config.yaml (proposed opt9-rc1)
@@ -41,3 +41,3 @@
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt7-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt9-rc1/bin
     - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt7-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf --alias mistral5-nano-coder ... --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt9-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf --alias mistral5-nano-coder ... --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 ...
@@ -49,3 +49,3 @@
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt7-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt9-rc1/bin
     - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt7-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --alias mistral5-nano-256k ... --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt9-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --alias mistral5-nano-256k ... --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 ...
```
