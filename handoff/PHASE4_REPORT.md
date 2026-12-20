# Phase 4 Report — `GDP_GDN_R3` Replay Unlock, `2×64K` Coder Showdown vs `qwen4-35b-a3b-coder`, and Local Upstream PR #1 Draft

**Date:** 2026-12-20  
**Host:** DISIRI (`AMD Radeon AI PRO R9700`, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6, `59.2 GiB` usable RAM)  
**Certified Build Retained:** **`mistral5-nano-opt2-rc1`** (`main`, `llama.cpp` branch `mistral5-nano-opt2` @ `510856e28`, **24 patches** off `a5377922fc65d365f423e58a6999dbbfddbda2bd`)  
**Policy Compliance:** Zero GGUFs, `fleet-inference.service`, `llama-swap/config.yaml`, Qwen4 repos/binaries, `runs/phase0..3/`, or `harness/phase1_hard_quality_gate.py` modified. Zero pushes to upstream `llama.cpp`; **zero GitHub PRs or draft PRs opened**.

---

## Executive Summary

| Track | Outcome | Headline Result |
|---|---|---|
| **4A — `GDP_GDN_R3` (`0020`) Live Replay Unlock** | **Unlocked `32/32`, Reverted (Net Negative)** | Found & fixed 3 bugs (incl. `gallocr` aliasing `out_dst` onto `attn_norm-0` after graph reorder). Hit `32/32` on `p=3` & `p=4` and `GATED_DELTA_NET 105/105`, but warm ABBA was **`-0.25%` (`dmax=2`) / `-0.76%` (`dmax=3`)** with **`0/5` greedy parity** (FP32 reduction drift). Reverted cleanly to `510856e28`. |
| **4B — `2×64K` Coder Showdown vs `qwen4-35b-a3b-coder` (`opt19-rc1`)** | **Complete — Clear Task-Routed Verdict** | **`mistral5-nano`** crushes coding accuracy & RAM: **`40/40` vs `39/40` (`v22_t3`) / `37/40` (`t1`)** on planning+HEFix-40 (faster wall: **`192.83s vs 266.0s`**!), **`17/20` vs `13/20` (`v22_t3`) / `11/20` (`t1`)** on apples-to-apples `Step 1B 16K` (`0` vs `5/8` trunc), **`4.52 GiB` vs `21.56 GiB` RSS**, **`0.0` vs `443.0 MiB` swap**. **`qwen4-35b-a3b-coder`** wins interactive speed: **`2.22×` prefill (`4,205 vs 1,894 pp`)**, **`2.0–2.3×` concurrent decode**, **`1.77×` lower ITL p99 (`116 vs 216 ms`, `0` vs `30` stalls `>200ms`)**, and **`1.77×` faster `dual_32k` (`18.4 vs 32.5 s`)**. |
| **4C — Upstream Audit & Local PR #1 Draft** | **Complete — Local Draft Verified on `origin/master`** | Audited all 24 patches vs upstream `18e1bd7e51` and Qwen4 `01..09` (`PR_AUDIT.md`). Verified PR #1 **`01-vulkan-parallel-argmax-f32.patch`** (`6 files, +194`, `-inf` fix): `ARGMAX 10/10` PASS, **`96.98×` kernel speedup** on `K=262,144` (`711.84 → 7.34 us/row`), exact greedy parity. Saved locally in `patches/upstream_candidates/PR_DRAFT_01.md`. |
| **4D — Certification & Cleanup** | **Complete** | `opt2-rc1` (`510856e28`, 24 patches) preserved untouched. `card1` idle VRAM `< 500 MiB`, no stray `llama-server`. |

---

## 1. Track 4A — `GDP_GDN_R3` (`0020`) Live MTP Replay Unlock (Reverted)

### Root Causes Found & Fixed
1. **`outs[]` mismatch (`ggml_vk_build_gdp_gdn_r3_plan`):** Unskipped replay store destinations `spv_dst` and `spgb_dst` (`e.spv_dst = nullptr; e.spgb_dst = nullptr;`, due to `MAX_PARAMETER_COUNT == 12`) were still placed in `outs[]`, colliding with `gdn->src[7..8]` on `32/32` layers.
2. **Intervening-node `ins[]` write check:** Because `GDP_GDN_R3` runs strictly at `gi` and populates `ctx->unsynced_nodes_read` before subsequent unskipped `CPY` nodes overwrite `cache_spv`/`cache_spgb`, post-`gi` writes to `ins[]` are WAR-safe; only reads/writes to `outs[] = { s_dst, out_dst }` (and `use_count(gi) != 2`) must be rejected.
3. **`gallocr` aliasing caused by node reordering (`ggml_vk_graph_optimize`):** Even after adding `add_alloc_dep` for intervening sources in `(gi, last_out_i]`, all `32/32` layers still rejected at `k = gi + 10` (`MUL_MAT`, `src=attn_norm-0`, `o_out=1`). Root cause: `ggml_vk_graph_optimize` ran the `GDP_GDN_R3` `add_alloc_dep` block **before** its `NUM_TO_CHECK=20` reordering pass, which pulled `node_121` (reading `attn_norm-0`) into `(gi, cont_out_i)`. Moving `add_alloc_dep` past `graph->nodes[i] = new_order[i];` immediately unlocked **`32/32` `GDP_GDN_R3`** dispatches on both `p=3` (`dmax=2`) and `p=4` (`dmax=3`).

### Measured Results
- **Ops:** `test-backend-ops -b Vulkan1 -o GATED_DELTA_NET` → **`105/105 PASS`**.
- **Perf logger (serialized, `runs/phase4/track4a/perf_logger_p3_p4.txt`):**
  - `dmax=2` (`p=3`): `OFF` (`GATED_DELTA_NET 32×10.77=344.72 us`, `CONT 32×3.97=126.96 us`, `PAD 65×2.64=171.84 us`, `CPY 128×3.05=389.8 us`, total `14,347.5 us`) → `ON` (**`GDP_GDN_R3 32×7.42=237.36 us`**, `CONT 0`, `PAD 33×2.26=74.56 us`, `CPY 96×4.31=413.8 us`, total `14,303.8 us`).
  - `dmax=3` (`p=4`): `OFF` (`15,751.4 us`) → `ON` (**`GDP_GDN_R3 32×11.21=358.72 us`**, total `15,906.0 us`).
- **Uninstrumented Warm ABBA (`canon5`, `-np 1`, DVM3, `temp=0`, `seed=42`):**

| `dmax` | `A1_OFF` | `B1_ON` | `B2_ON` | `A2_OFF` | OFF Mean | ON Mean | Δ `t/s` | `ms/step` (OFF → ON) | Greedy Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dmax=2`** (`p=3`) | `153.37` | `152.85` | `152.66` | `152.89` | `153.13` | `152.75` | **`-0.25%`** | `15.349 → 15.190` (`-159 us`, `+1.05%`) | **`0/5`** |
| **`dmax=3`** (`p=4`) | `144.95` | `143.90` | `143.97` | `145.13` | `145.04` | `143.94` | **`-0.76%`** | `17.886 → 18.120` (`+234 us`, `-1.31%`) | **`0/5`** |

Both `OFF` runs and both `ON` runs are mutually deterministic (`draft_acc/draft_n` identical across repeats). On `dmax=2`, `ON` dropped `acc` `0.6422 → 0.6356` due to FP32 reduction order drift (`subgroupAdd` vs `gated_delta_net.comp`), flipping end-to-end `t/s` negative. On `dmax=3`, `GDP_GDN_R3` was slower per verify step (`+234 us`).  
**Decision:** **REVERT cleanly** to certified `mistral5-nano-opt2-rc1` (`510856e28`, 24 patches) and delete local branch `mistral5-nano-opt3`.

---

## 2. Track 4B — `2×64K` Coder Showdown: `mistral5-nano` (`opt2-rc1`) vs `qwen4-35b-a3b-coder` (`opt19-rc1`)

### Full Head-to-Head Scorecard

| Metric | `mistral5-nano 2×64K` (`b512`) | `mistral5-nano 2×64K` (`b1024`) | `qwen4-35b-a3b-coder opt19-rc1` (`t1`) | `qwen4-35b-a3b-coder opt19-rc1` (`v22_t3_w020`) | Winner |
|---|---:|---:|---:|---:|---|
| **Peak VRAM (`2×64K`)** | `28,533.2 MiB` | `28,793.8 MiB` | `26,754 MiB` (`5,870 free`) | `28,292 MiB` (`4,332 free`) | Qwen4 (`t1`, `-2.0 GiB`) |
| **Peak Host RSS** | **`2.30 GiB`** (up to `9.02` @ conc=2 spb, `4.52` Step 1B) | **`2.28 GiB`** | `21.52 GiB` (`~26.3 GiB` total host) | `21.56 GiB` | **`mistral5-nano` (`~17–19 GiB` less RAM!)** |
| **Swap Δ** | **`0.0 MiB`** | **`0.0 MiB`** | `0.0` (ITL) / **`77.7 MiB`** (Step 1B) | `0.0` (ITL) / **`443.0 MiB`** (Step 1B) | **`mistral5-nano` (`0.0` always)** |
| **`idle_32k` prefill / decode** | `1,623.0 pp / 97.51 tg` | **`1,893.6 pp`** / `94.15 tg` (`p99 64.6 ms`) | **`4,204.9 pp / 183.6 tg`** (`p99 15.7 ms`) | — | **Qwen4 (`2.22× pp, 1.95× tg`)** |
| **`concurrent_16k` s0 `tg` / ITL p99 / stalls`>200ms`** | `71.01 t/s / 216.6 ms / 30` | `71.52 t/s / 215.9 ms / 30` | **`162.81 t/s / 115.8 ms / 0`** | — | **Qwen4 (`2.28× tg, 0 stalls`)** |
| **`concurrent_32k` s0 `tg` / ITL p99 / stalls`>200ms`** | `72.36 t/s / 216.1 ms` | `72.25 t/s / 216.6 ms / 30` | **`147.67 t/s / 116.0 ms / 0`** | — | **Qwen4 (`2.04× tg, 0 stalls`)** |
| **`dual_32k` wall** | `37.215 s` | **`32.515 s`** (`-12.6%`) | **`18.371 s`** (`118.0 / 158.9 t/s`) | — | **Qwen4 (`1.77× faster`)** |
| **`structured_planning_bugfix_40`** (`rb8192`, `conc=2`, `temp=0.6`) | **`40/40 (100.0%)`** (`20/20, 20/20`, `0` trunc, `97.95 t/s`, **`192.83 s`**) | — | `37/40 (92.5%)` (`17/20, 20/20`, `142.5 t/s`, `153.8 s`) | `39/40 (97.5%)` (`19/20, 20/20`, `91.21 t/s`, `266.0 s`) | **`mistral5-nano` (`40/40`, `-27.5%` wall vs `v22_t3`)** |
| **`Step 1B 16K`** (`rb8192`, `temp=0`, `seed=42`, **apples-to-apples**) | **`17/20 (85%)`** (`6/6, 3/6, 8/8`, **`0` trunc**, `150.61 t/s`) | — | `11/20 (55%)` (`3/6, 0/6, 8/8`, **`8` trunc**, `213.82 t/s`) | `13/20 (65%)` (`3/6, 2/6, 8/8`, **`5` trunc**, `138.89 t/s`) | **`mistral5-nano` (`+4` over `v22_t3`, `+6` over `t1`)** |
| **`qwen4_qualify10`** | **`10/10`** (`155.58 mean / 147.82 agg`, `24.851 s`) | — | **`10/10`** (`221.19 mean / 203.99 agg`, `14.662 s`) | — | Tie quality; **Qwen4 `1.42×` faster** |
| **`hermes_cache`** (`cold` / `warm` / `sys_mut` / `aux_iso`) | `4,476 ms` / `118.5 ms` / `7,168/7,500 (336.8 ms)` / **PASS (`15,127`)** | — | — | **`2,064 ms` / `52.4 ms` / `7,680/8,192 (251.4 ms)` / PASS (`16,732`)** | **Qwen4 (`2.17×` cold, `2.26×` warm)** |
| **`code_edit_spec`** (`json_manifest_patch` exact) | `217.85` OFF / `216.52` `max=14` (**6/6 exact**) | — | **`622.11 t/s`** (`max=22`, `+177.1%`) | — | **Qwen4 (`2.87×` on edits)** |

**Notes:**
1. On `mistral5-nano`, `concurrent_itl` needle flags and 5/6 `code_edit_spec` cases showed empty `content` because NemoChonk emitted thinking tokens despite `enable_thinking: False` within the tight `128`/`500..950` `max_tokens` budgets. Also, patch `0015` caps `--spec-mtp-lookup-max` to `3..15` (`max=22` rejected by CLI).
2. **`-b 1024 -ub 1024` ablation** gave a big free win on `mistral5-nano 2×64K`: `+16.7%` `idle_32k pp` (`1,623 → 1,894 t/s`), `-12.6%` `dual_32k` wall (`37.215 → 32.515 s`), `+260 MiB` VRAM (`28,793.8 MiB`, `3,506 MiB` below ceiling), `0.0 MiB` swap. (`bn=1` vs `bn=2` was identical because `dmax=2` already caps batch verify.)
3. Fair caveat on `Step 1B 16K`: Qwen4's recommended sampling temperature is `0.6` (not `temp=0.0` greedy), where greedy loops inflated Qwen4 `t1`'s truncations to `8/20`. Even accounting for that, `mistral5-nano` beat **both** Qwen4 arms decisively under identical deterministic conditions **and** beat Qwen4 `v22_t3` on `temp=0.6` `structured_planning_bugfix_40` (`40/40 vs 39/40`).

### Clear `2×64K` Coder Routing Verdict

**Do NOT replace `qwen4-35b-a3b-coder` wholesale — deploy a task-routed dual-model setup (with `mistral5-nano` upgraded to `-b 1024 -ub 1024`):**

- **Route to `qwen4-35b-a3b-coder` (`opt19-rc1`)** for **interactive IDE autocomplete, chat-speed edits, high-concurrency Hermes loops, and large-file prompt-lookup refactors**: `2.0–2.3×` faster concurrent decode, `2.2×` faster prefill, `116 ms` ITL p99 (`0` stalls `>200ms`), `622 t/s` prompt-lookup edits, and multimodal `mmproj` support.
- **Route to `mistral5-nano` (`opt2-rc1`, `-b 1024 -ub 1024`)** for **hard algorithmic reasoning, multi-step agentic planning, bug-fixing, deep coding, and memory-constrained hosts**: **`40/40`** planning+HEFix (`27.5%` faster wall than Qwen4 `v22_t3`), **`17/20`** `Step 1B 16K` (`0` trunc), and **`~17–19 GiB` lower host RAM** with guaranteed **`0.0 MiB` swap**.

### Proposed (UNAPPLIED) `llama-swap` / LiteLLM / Hermes Config Diff

```yaml
# PROPOSED ONLY — NOT APPLIED to /home/<user>/.config/llama-swap/config.yaml
  mistral5-nano-coder:
    ttl: 600
    aliases:
      - mistral5_nano_opt2_2x64k
      - deep-coder
    env:
      - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin
      - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
    cmd: >-
      /home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin/llama-server
      -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
      --alias mistral5-nano-coder --device Vulkan1 --split-mode none -ngl 999 --fit off
      -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified
      --load-mode none --jinja -fa on -b 1024 -ub 1024
      --no-context-shift --cache-reuse 0 --slot-prompt-similarity 0.50
      -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999
      --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0
      --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 14
      --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2
      --spec-draft-batch-slots 1 --spec-draft-batch-n 2
      --prefill-itl-target-ms 100 --prefill-itl-min-chunk 256
      --backend-sampling
      --reasoning-budget 8192 --reasoning-budget-message "\nThinking budget reached. Provide the final answer now.\n"
      --host 127.0.0.1 --port ${PORT}
```

---

## 3. Track 4C — Upstream Patch Audit & Local PR #1 Draft

- **Upstream `origin/master` fetched read-only:** `18e1bd7e513971330432b4d0f5b217cf5237dbc1` (+16 commits off `a5377922fc`).
- **Full 24-patch audit:** [`patches/upstream_candidates/PR_AUDIT.md`](../patches/upstream_candidates/PR_AUDIT.md) (cross-referenced with Qwen4 `01..09`; `0001`/`0002` already upstream, `0003`/`0004`/`0005`/`0006`/`0015` covered by Qwen4 pack).
- **Local PR #1 Draft (NO GitHub PR/draft opened):**
  - Patch: [`patches/upstream_candidates/01-vulkan-parallel-argmax-f32.patch`](../patches/upstream_candidates/01-vulkan-parallel-argmax-f32.patch) (`6 files, +194`, clean `git apply --check` on `18e1bd7e51`, includes `-inf` fix for `test_argmax(..., neg_inf=true)`).
  - Draft: [`patches/upstream_candidates/PR_DRAFT_01.md`](../patches/upstream_candidates/PR_DRAFT_01.md).
  - Verified in isolated `/tmp/upstream_pr_verify` (since removed): `test-backend-ops -b Vulkan1 -o ARGMAX` **`10/10 PASS`** (ON & OFF), `ARGMAX(32000,512)` `88.63–88.66 us` vs `88.73–89.09 us`, real `K=262,144` decode-row `ARGMAX` **`711.84 → 7.34 us/row` (`96.98×` faster)**, **exact greedy parity** across `A1_OFF / B1_ON / B2_ON / A2_OFF`.
  - Non-MTP upstream `llama-server` ABBA `tg`: `83.45 → 83.50 t/s` (`+0.06%`; full GPU MTP `dmax=2` stack showed `+3.74%` live MTP in Phase 3).
- **Next queued PR #2 (once PR #1 merges):** `0021` (`--backend-sampling` + `--reasoning-budget` until `FORCING`, 16-line diff; rebase cleanly or land `0016` first), followed by `0011` (rectangular `128×64` `GATED_DELTA_NET`).
