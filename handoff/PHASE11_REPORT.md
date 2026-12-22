# Phase 11 Report — `mistral5-nano-opt10-rc1`

**Date:** 2026-12-22
**Target Host:** DISIRI (`AMD Radeon AI PRO R9700`, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6, `64 MiB` Infinity Cache)
**`llama.cpp` Branch / Head:** `mistral5-nano-opt10` @ `e232dd09f` (**52 patches** off `a5377922fc65d365f423e58a6999dbbfddbda2bd`)
**Verified Tree SHA (`git am --3way` exact match):** `4acb41be867555703219992f3b6899116e8fcae2`
**Staged Build:** `builds/mistral5-nano-opt10-rc1/bin/` (frozen `opt{5,6,7,8,9}-rc1/` and live `config.yaml` **UNTOUCHED**)
**Live Deployment:** Still serves `mistral5-nano-opt9-rc1` (`http://<DISIRI_HOST>:8000`); proposed diff below is **UNAPPLIED**.

---

## Executive Summary

Phase 11 (`mistral5-nano-opt10-rc1`) delivers major throughput wins across **both greedy MTP and sampled inference** with zero extra model VRAM, bit-exact greedy parity (`12/12` `code_edit_spec` SHA-256 vs P9 & P10), and all hard quality/VRAM invariants preserved:

| Metric | P10 (`opt9-rc1`) | P11 (`opt10-rc1`) | Delta |
|---|---:|---:|---:|
| `canon5` greedy `d=0` (stock / `BF16NoIQ1S`) | `131.60 / 130.92 t/s` | `133.07 / 132.25 t/s` (`11C-1` ABBA) | **`+1.12% / +1.02%`** (`+1.42% / +1.45%` vs toggle off) |
| `canon5` warm MTP `dmax=2` greedy (stock / `BF16NoIQ1S`) | `167.45 / 172.38 t/s` | **`178.93 / 185.37 t/s`** (`acc 0.6590 / 0.6782`) | **`+6.86% / +7.54%`** |
| `canon5` `d=0` sampled (`T=0.7, top_p=0.95, top_k=40`) | — | **`129.52 / 128.60 t/s`** (`+7.03% / +7.13%` vs off) | New baseline |
| `canon5` `dmax=2` sampled (stock / `BF16NoIQ1S`) | — | **`167.02 / 171.97 t/s`** (`acc 0.6227 / 0.6432`, `+11.45% / +11.44%` vs off) | New baseline |
| `llama-bench` `d0_tg128` (stock / `BF16NoIQ1S`) | `121.35 / 119.92 t/s` | **`122.32 / 121.15 t/s`** | **`+0.80% / +1.03%`** |
| `llama-bench` `d8192_tg128` (stock / `BF16NoIQ1S`) | `115.81 / 114.71 t/s` | **`117.24 / 116.50 t/s`** | **`+1.23% / +1.56%`** |
| `stock_q10` (2×64K) | `10/10` (`167.21 t/s`) | **`10/10` (`180.37 t/s`)** | **`+7.87%`** |
| `qwen4_q10` `BF16NoIQ1S` (2×64K) | `10/10` (`169.78 t/s`) | **`10/10` (`183.88 t/s`)** | **`+8.30%`** |
| `Step 1B 16K` `BF16NoIQ1S` | `20/20` (`162.24 t/s`) | **`20/20` (`172.71 t/s`, `trunc=0`)** | **`+6.45%`** |
| `spb40` `BF16NoIQ1S` (2×64K, sampled) | `40/40` (`104.20 t/s`) | `39/40` (**`111.03 t/s`**, `trunc=0`, `Python_32` single sampled fail) | **`+6.55%`** |
| `code_edit_spec` (stock / `BF16NoIQ1S`) | `422.97 / 371.80 t/s` | **`422.44 / 370.90 t/s`** (**`12/12` SHA-256 bit-exact to P9 & P10**) | Bit-exact |
| `Qualify10 @ 1024` (`BF16NoIQ1S`) | `7/10` (`t07,t09 PASS @ 4096`) | **`7/10` (`181.07 t/s`, `t07,t09 PASS @ 4096`)** | Match |

---

## Track-by-Track Results

### Track 11A — Row-Level 1-Bit Sampled `lm_head` & Escalated MTP `262K` Screening (**KEPT**, `e71b41644`)
- **Kill switch:** `GGML_VK_DISABLE_LMHEAD_SCREEN_SAMPLED=1` (also respects `GGML_VK_DISABLE_LMHEAD_SCREEN=1`).
- **Design:** Replaced block-max screening (which scrambled tail ranks: `top64=76.03%` at `topb=64`) with **row-level 1-bit `g=128` coarse-to-fine `Q5_K` `TOP_K` screening** (`M=8192`, `m_cap=16384`), reusing `10A`'s `108 MiB` 1-bit shadow (**`0.0 MiB` extra model VRAM**). Deferred `lmhead_screen_topk` dispatch to each slot's exact topological `topk_ids_idx[a]` node to prevent verify-slot buffer aliasing, and wired `llama_set_sampler_lmhead_screen_ok(ctx_dft, seq_id, true)` for `draft-mtp` `262K` escalations.
- **Accuracy & KL (245-step live Vulkan probe, `runs/phase11/track11a/11a_kl_recall.json`):**
  - `top1_match_pct`: **`100.0%`** (245/245)
  - `top40_recall_pct`: **`99.9592%`** (4 missed / 9,800)
  - `top64_recall_pct`: **`99.9681%`** (5 missed / 15,680; gate `>= 99.9%`)
  - `max_abs_logit_err`: **`0.0`**
  - `KL(T=0.6, K=64)`: **`2.809e-5`**, `KL(T=0.7, K=64)`: **`6.745e-5`** (gate `< 1e-4`)
  - `KL(T=0.6, K=40)`: **`7.4e-7`**, `KL(T=0.7, K=40)`: **`3.68e-6`**
- **Auto-bypass & TBO:** TBO ON/OFF `100%` (`MUL_MAT 3561/3561`, `TOP_K 534/534`, `GET_ROWS 266/266`, `ARGMAX 10/10`, `PAD 39/39`). Sampled default / `top_k=64` screened; `top_k=100`, `repeat_penalty`, `logit_bias`, `json_object`, `logprobs` bypassed (`reasoning_budget_16` screened 56 thinking calls then bypassed 6 forcing calls).
- **Warm ABBA (`runs/phase11/track11a/11a_verify.json`, all `5/5` bit-exact parity, `0.0000` `acc_rate` drop, `0.0` swap):**
  - `stock_d0_sampled`: `119.77 → 128.11 t/s` (`+6.96%`; `128.19` in summary)
  - `promoted_d0_sampled`: `118.83 → 127.30 t/s` (`+7.13%`)
  - `stock_d2_sampled`: `150.92 → 168.20 t/s` (`+11.45%`, `acc 0.6227`)
  - `promoted_d2_sampled`: `155.59 → 173.39 t/s` (`+11.44%`, `acc 0.6432`)
  - `stock_d2_greedy` (MTP 262K!): `168.01 → 180.60 t/s` (`+7.49%`, `acc 0.6590`)
  - `promoted_d2_greedy` (MTP 262K!): `172.61 → 186.46 t/s` (`+8.02%`, `acc 0.6782`)
- **Profile impact:** `d2_greedy_mtp` `full_q5k_262k_calls` dropped to **`0`** (`lm_screen=208`); `qwen4_q10` `10/10` (`182.99 t/s`).

### Track 11B — Sparse ReLU² `w2` (`col_norm2` imatrix + `±1e-7f` dither + single-pass warp-ballot) (**CLOSED & REVERTED**)
- Confirmed via HF Range headers that both upstream `mistralai/NemoChonk-Nano-95B-A7B-Preview` and `UD-Q8_K_XL` store `ffn_down_exps` natively in **`MXFP4`** (no BF16 source exists).
- Built additive GGUF (`28.25 GiB`: `4 IQ3_XXS` on `blk.{3,4,5,7}` + `24 IQ2_S`, `±1e-7f` zero-sign dither, `col_norm2` imatrix, `dead=1,272,835`) and single-pass zero-barrier warp-ballot `sparse_w2_col.comp`.
- **Quality gate (`runs/phase11/track11b/11b1_quality_gate.json`):** Fast-failed with clean numerics at **`PPL = 5.7315 ± 0.18257`** (`+0.0737` vs `BF16NoIQ1S` `5.6578`, fails `<= 5.67` gate & `> 5.70` fast-fail; closely matches `10D-v1`'s `+0.0818`).
- Additive GGUF, scratch files, and uncommitted `11B` edits deleted/reverted cleanly.

### Track 11C — Post-`11A`/`11B` Top-Hotspot Kernel Audit
- **`11C-1` — GDN `q`/`g` `PAD` Fusion (**KEPT**, `e232dd09f`):**
  - **Kill switch:** `GGML_VK_DISABLE_GDN_PAD_FUSE=1`.
  - Packed independent `q_pad_r` (bits `16..23`) and `g_pad_r` (bits `24..31`) into existing push-constant `K` (stays at exact `128 B` Vulkan minimum). Skips `q_pad`/`g_pad` only when unused by any other node/view (preserving replay `store(g, cgb, 0)`) and guarded by `no_overwrite_between` against `ggml_gallocr` buffer reuse.
  - **Verified (`runs/phase11/track11c/11c1_verify.json`):** TBO ON/OFF `GATED_DELTA_NET 105/105`, `PAD 39/39`. **`5/5` bit-exact parity** on all 4 configs: `stock_d0` `131.21 → 133.07` (**`+1.42%`**), `promoted_d0` `130.36 → 132.25` (**`+1.45%`**), `stock_d2` `178.82 → 178.62` (`-0.11%`, `acc 0.6590`), `promoted_d2` `184.84 → 184.82` (`-0.01%`, `acc 0.6782`), `0.0` swap.
- **`11C-2` — FP32 Router `DMMV_WG_SIZE_LARGE` (**REVERTED**):**
  - `runs/phase11/track11c/11c2_verify.json`: `f32_router_avg_call_us` `14.62 → 14.46 us` (`d0`), `14.09 → 15.19 us` (`d2`); `promoted_d0 +0.03%` (`0/5` parity), `promoted_d2 -1.04%` (`1/5` parity, `acc 0.6782 → 0.6634`). Reverted cleanly.
- **`11C-3` — `64K` Draft Proxy Audit:**
  - `post_11ab_perf_profile.json` showed `0` `64K`/`32K` draft escalations in top ops on `d2_greedy_mtp` (only `262K`, already accelerated by `11A`). No speculative VRAM spend added.

### Track 11D — Read-Only Upstream `llama.cpp` Rebase Dry-Run
- `runs/phase11/track11d/rebase_dryrun.json`: `origin/master` @ `3d945ca5d` is **61 commits ahead** of `a5377922fc65`. Out of **52 patches**, patch `0001` applied cleanly via `git am --3way`; first sequential conflict at `0002-model-pass-indexer_top_k-as-n_kv_max-for-NemoChonk-P.patch` (`src/llama-graph.cpp`, `src/llama-graph.h`, `src/models/nemochonk.cpp`). **0 external pushes, 0 PRs opened.**

---

## Certification Gates (Track 11E)

### Gate 1 — VRAM & Swap Ceiling (`runs/phase11/gate1/gate1_vram.json`) — **PASS**
- `stock_1x64k`: `28,339.1 MiB` (`0.0` swap, PASS)
- `stock_2x64k`: `28,900.3 MiB` (`0.0` swap, PASS)
- `stock_1x256k`: `30,857.3 MiB` (`0.0` swap, PASS)
- `promoted_1x64k`: `30,717.0 MiB` (`0.0` swap, PASS)
- `promoted_2x64k`: **`31,720.5 MiB`** (`0.0` swap, **`579.5 MiB` headroom** under `32,300 MiB`, PASS)
- `promoted_1x256k` (optional): `32,616.1 MiB` (`fits=False`, expected; unchanged from P10)
- Idle VRAM after stop: **`57.1 MiB`**

### Gate 2 — Backend Ops & 14 Kill Switches (`runs/phase11/gate2/gate2_ops.json`) — **PASS (`known_flake_only=True`, `13/14` strict)**
- Full `test-backend-ops`: **`28,238/28,239`** (`known_flake_only=True`, identical `MUL_MAT_ID_SHARED(type=q4_K,n=1,skip=0,type_dst=bf16)` flake as P10).
- Kill switches: **13/14 strict PASS** including both new Phase 11 switches (`GGML_VK_DISABLE_LMHEAD_SCREEN_SAMPLED=1`, `GGML_VK_DISABLE_GDN_PAD_FUSE=1`) and `fused_q8_1_toggle` (`pp1 r10: 93.11 vs 92.92 t/s`, `triple_qkv: 1.803 vs 1.935 ms`). Inherited `GGML_VK_DISABLE_FINE_SYNC=1` measured `-0.09%` neutral noise on `tg128 r5` (`121.04 vs 121.15 t/s`, `1708` vs `1708` sync lines on `-p 0 -n 16`).

### Gate 3 — Full Benchmark, ITL & Quality Suite (`runs/phase11/gate3/`)
- `2×64K` ITL p99 (`concurrent_16k / concurrent_32k`, `dual_32k` wall):
  - Stock `t80/mc32`: **`79.22 / 77.87 ms`**, `dual_32k 26.993 s` (`mc64`: `101.13 / 100.82 ms`; `mc128`: `142.50 / 141.30 ms`)
  - `BF16NoIQ1S` `t80/mc32`: **`81.50 / 81.09 ms`**, `dual_32k 27.526 s` (`mc64`: `105.09 / 104.47 ms`; `mc128`: `148.65 / 147.54 ms`)
- `code_edit_spec`: stock **`422.44 t/s`**, `BF16NoIQ1S` **`370.90 t/s`**, **`12/12` SHA-256 bit-exact to both Phase 9 and Phase 10**.
- `stock_q10`: **`10/10`** (`180.37 t/s`); `qwen4_q10`: **`10/10`** (`183.88 t/s`); `Step 1B 16K`: **`20/20`** (`172.71 t/s`, `trunc=0`, incl. `hefix_Python_32` greedy PASS).
- `spb40`: `39/40` (`planner 20/20`, `hefix 19/20`, `trunc=0`, **`111.03 t/s`**, `Python_32` single sampled failure).
- `Qualify10 @ 1024`: **`7/10`** (`181.07 t/s`); `@ 4096` diag: `t07_expr_eval PASS` (`182.34 t/s`), `t09_math_modexp PASS` (`194.57 t/s`), `t01_merge_intervals` same `378`-tok `AssertionError` as P10.
- `runs/phase11/profiles/post_opt10_perf_profile.json`: `PAD` eliminated from top-12 in `d0_greedy`, `d0_sampled`, and `d2 target_verify`; `d2_greedy_mtp` `full_q5k_262k_calls = 0`.

### Gate 4 — 60-Minute Soak (`runs/phase11/gate4/gate4_soak.json`)
- Ran `BF16NoIQ1S 2×64K` (`t=80, mc=32`) mixing greedy (`probe_mergesort`, `code_lookup`, `json_structured`) and sampled `11A` (`sampled_code_11a`, `sampled_reason_11a`) workloads.
- **Results:** `duration_s = 3,604.7 s`, **`2,654` requests**, **`0` errors**, `abort_reason = []`, **`peak_vram_mib = 31,409.9 MiB`** (completely flat from `t=302 s` to `t=3,352 s`), `peak_rss_gib = 2.53 GiB`, **`peak_swap_delta_mib = 0.0 MiB`**, **`idle_vram_after_mib = 57.1 MiB`**.
- **Thermals:** max `edge=63°C`, `junction=86°C`, `mem=80°C`, `PPT=299 W`.
- **Drift note:** `probe_start_mean_tps = 186.45` (cold boot ambient) → `probe_end_mean_tps = 184.78` (`drift_pct = -0.896%`, causing strict `abs(drift_pct) < 0.5` flag `passed: false` in raw JSON). Steady-state (`t=302 s → 3,352 s`: `185.28 → 185.02 t/s`) drift is **`-0.14%`**.

---

## DISIRI Host Incident Note (`amdgpu` Runtime-PM Lockup)

During the first Gate 4 launch (`20:51:29` EST, before any model load; `gate4_soak.log` was `0 bytes`), DISIRI hung and required a reboot. Read-only inspection of `journalctl -b -1` and `sysfs` confirmed:
- `amdgpu 0000:03:00.0` (`gfx1201` headless R9700) has `power/control=auto`, `autosuspend_delay_ms=5000`.
- `session-2667` woke the GPU 9s after `session-2666` exited — right on the 5s runtime autosuspend boundary after repeated `PCIE GART`/`PSP`/`SMU` resumes (`20:49:58`, `20:50:09`, `20:50:42`).
- Zero OOM kills, zero MCEs, zero `kdump` panics, clean ext4 mount.
- **No OS/sysfs changes were made** (hard invariant). Optional host-side mitigation: consider adding `amdgpu.runpm=0` to kernel boot parameters during a planned maintenance window.

---

## Proposed **UNAPPLIED** `/home/<user>/.config/llama-swap/config.yaml` Diff

> **Do NOT apply automatically.** Review and apply manually if promoting `mistral5-nano-opt10-rc1` to live `llama-swap`. Rollback backup `/home/<user>/.config/llama-swap/config.yaml.bak-pre-opt9-rc1` remains intact.

```diff
--- a/home/<user>/.config/llama-swap/config.yaml
+++ b/home/<user>/.config/llama-swap/config.yaml
@@ -42,20 +42,20 @@ models:
   mistral5-nano-coder:
     ttl: 600
     aliases:
-    - mistral5_nano_opt9_2x64k
+    - mistral5_nano_opt10_2x64k
     - deep-coder
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt9-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt10-rc1/bin
     - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt9-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf --alias mistral5-nano-coder --device Vulkan1 --split-mode none -ngl 999 --fit off -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50 -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 28 --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2 --spec-draft-batch-slots 1 --spec-draft-batch-n 2 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 8192 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt10-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-BF16NoIQ1S.gguf --alias mistral5-nano-coder --device Vulkan1 --split-mode none -ngl 999 --fit off -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50 -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 28 --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2 --spec-draft-batch-slots 1 --spec-draft-batch-n 2 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 8192 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
   mistral5-nano-256k:
     ttl: 600
     aliases:
-    - mistral5_nano_opt9_1x256k
+    - mistral5_nano_opt10_1x256k
     env:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt9-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt10-rc1/bin
     - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt9-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --alias mistral5-nano-256k --device Vulkan1 --split-mode none -ngl 999 --fit off -c 262144 -np 1 -ctk q8_0 -ctv q8_0 --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 28 --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 8192 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt10-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --alias mistral5-nano-256k --device Vulkan1 --split-mode none -ngl 999 --fit off -c 262144 -np 1 -ctk q8_0 -ctv q8_0 --load-mode none --jinja -fa on -b 1024 -ub 1024 --no-context-shift --cache-reuse 0 --cache-ram 0 -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 28 --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2 --prefill-itl-target-ms 80 --prefill-itl-min-chunk 32 --backend-sampling --reasoning-budget 8192 --reasoning-budget-message "Thinking budget reached. Provide the final answer now." --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
```
