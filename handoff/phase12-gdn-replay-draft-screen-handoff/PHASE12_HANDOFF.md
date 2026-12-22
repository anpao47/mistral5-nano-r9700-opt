# Phase 12 Handoff — `GDN` Replay Fusion, Draft `LMHEAD_SCREEN_TOPK` Row-Cap/Escalation Audit, & `target_verify(n=3)` Hotspots (`mistral5-nano-opt11`)

**Target host:** DISIRI (`ssh -o BatchMode=yes disiri ...`, AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `64 MiB` Infinity Cache; headless `amdgpu` runtime-PM fixed via `/etc/udev/rules.d/91-disiri-r9700-no-runpm.rules`, `power/control=on`)  
**Live deployment (`llama-swap`):** **`mistral5-nano-opt10-rc1` LIVE** (`fleet-inference.service` @ `http://<DISIRI_HOST>:8000` serving `mistral5-nano-coder` & `mistral5-nano-256k`; backup `config.yaml.bak-pre-opt10-rc1` + all prior `bak-pre-opt{5,6,7,9}-rc1` intact)  
**Rebased `llama.cpp` starting base:** local branch **`mistral5-nano-opt10-rebased`** @ `61723bbcbcca2a4ee156f2232f8c326e1d4542ea` (**52 patches** off upstream `origin/master @ 3d945ca5dfb54a7ba332aece425646ee7706e50d`, exact tree SHA **`496de55c2abec55fb89d1f6db5ca7bb5be3871d1`**, exported to `patches/mistral5-nano-opt10-rebased/` and verified **52/52 clean `git am --3way` tree-SHA match**)  
**Fallback `llama.cpp` branch (untouched):** `mistral5-nano-opt10` @ `e232dd09f97c1db8b724d3656a131e4c865cbeb0` (off `a5377922fc65d365f423e58a6999dbbfddbda2bd`, tree SHA `4acb41be867555703219992f3b6899116e8fcae2`)  
**Target branch / tag:** `llama.cpp` branch **`mistral5-nano-opt11`** off `61723bbcb` → outer repo annotated tag **`mistral5-nano-opt11-rc1`**

---

## 0. High-Level Track Order

1. **Track 12A — `GDN` Replay `GET_ROWS` + `CPY` Fusion (`GGML_VK_DISABLE_GDN_REPLAY_FUSE=1`):**
   - Clean steady-state `target_verify(n=3)` profiling (`33` blocks, `16,713.3 us` mean) proved that **`CPY` (`128×`, `3.2–3.3 us/call` = `415.5 us`, `2.49%`) + `GET_ROWS` (`97×`, `4.0–4.2 us/call` = `394.7 us`, `2.36%`) = `810.2 us/step` (`4.85%`)** is rock-steady across every verify block and the cleanest remaining non-matmul fusion target.
   - Audit `build_recurrent_attn_replay` (`src/llama-graph.cpp`, `src/models/nemochonk.cpp`) and Vulkan `GET_ROWS`/`CPY` dispatch around the 32 GDN layers (`4 × 32 = 128` `CPY` + `3 × 32 + 1 = 97` `GET_ROWS` per verify step!). Eliminate intermediate copies/gathers via fused replay gather/store or direct strided/indexed access in `gated_delta_net.comp` / `gdp_qkv_conv_silu.comp`, respecting the `gallocr` buffer-reuse invariant learned in `11C-1` (`no_overwrite_between` guard!).
   - **Gates:** TBO ON/OFF pass, `5/5` greedy SHA-256 parity (`d0` & `d2`), warm ABBA win on `d2` (both stock & `BF16NoIQ1S`), zero `d0` regression, `0.0` swap.
2. **Track 12B — Draft `LMHEAD_SCREEN_TOPK` Row-Cap Split & `DVM3` Escalation Audit (`GGML_VK_LMHEAD_SCREEN_DRAFT_ROWS`):**
   - Zero-code sweep on `opt10-rc1` (`canon5`, `dmax=2`, `256 tok`, `seed=42`) proved lowering `GGML_VK_LMHEAD_SCREEN_SAMPLED_ROWS` from `8192` → `1024` gained **`+1.25%` on `d2_sampled`** (`170.06 → 172.18 t/s`, `2048 → 171.81 +1.03%`) with **`0.0000` `acc` loss** and **`5/5` exact output** on both greedy and sampled!
   - `12B-1`: Run the 245-step live Vulkan KL/top-64 recall probe (`scripts/phase11_11a_kl_eval.py` / `phase11_11a_kl_probe.cpp`) at `M ∈ {1024, 2048, 4096}` vs `8192`. Split the knob so **draft `TOP_K K=10`** (`GGML_VK_LMHEAD_SCREEN_DRAFT_ROWS`, e.g. `1024` or `2048`) can be tuned independently of target sampled `M_sampled` (keeping target KL `< 1e-4` & top-64 recall `>= 99.9%` strictly enforced!).
   - `12B-2`: Audit why steady-state `draft_step` (`n=103` blocks, mean `547.8 us`) escalates to `262K` `LMHEAD_SCREEN_TOPK` on `0.51×/block` (`347.8 us` + `77.3 us` `SEL` = **`425.1 us`**) vs `32K` tier (`0.14×/block`, **`75.3 us`**). Check `DVM3` tier escalation policy & whether reducing `SEL` (`TOP_K K=10` over `262,144` → `77.3 us`!) or tightening `M_draft` shrinks `draft_step` below `350 us` without dropping acceptance.
   - **Gates:** target KL `< 1e-4` / top-64 recall `>= 99.9%`, TBO ON/OFF, `0.0000` greedy parity regression, warm ABBA win on `d2_greedy` / `d2_sampled`.
3. **Track 12C — Data-Driven `target_verify(n=3)` Compute Hotspots:**
   - Profile post-`12A`/`12B` steady state (always excluding warmup/prefill blocks to avoid cold-start timestamp spikes — see Section 2 note on `q4_K m=12288 n=3`!).
   - Audit top remaining `n=3` ops in order of realistic headroom:
     1. **`MMID_IQ_W32_RELU_SQR`** (`2,950.1 us`, `17.65%`, `28×`: `20× iq2_xxs @ 105.1 us`, `8× iq2_xs @ 105.8 us`)
     2. **`MOE_DOWN_SUM`** (`2,719.0 us`, `16.27%`, `28×`: `17× iq2_s @ 96.0 us`, `5× iq2_xxs @ 95.7 us`)
     3. **`MUL_MAT_VEC`** (`2,750.7 us`, `16.46%`, `168×`: `q5_K m=3072 k=4096` `935.3 us`, `q6_K m=3072 k=1536` `541.1 us`, `f32 m=512 k=3072` `479.9 us`)
     4. **`MUL_MAT_VEC_TRIPLE`** (`1,960.6 us`, `11.73%`, `32× @ 61.3 us`)
     5. **`GDN_PAD_FUSED`** (`612.0 us`, `3.66%`, `32× @ 19.5 us`) & **`MUL_MAT+SILU`** (`530.1 us`, `3.17%`, `32× @ 16.6 us`)
   - Keep **only** proven warm ABBA winners with dedicated `GGML_VK_DISABLE_*=1` kill switches, TBO ON/OFF pass, and `5/5` greedy parity.
4. **Track 12D — Upstream `llama.cpp` Check (Read-Only):**
   - Check `git fetch` delta beyond `3d945ca5d` (read-only: **0 external pushes, 0 PRs**). Optionally verify upstream `--kv-offload-dir` (`20dfac565`) does not affect default VRAM-resident paths.
5. **Track 12E — Certification Gates 1–4 & Release (`mistral5-nano-opt11-rc1`):**
   - Full Gates 1–4 (incl. detached `nohup` 60-min soak, full `test-backend-ops -b Vulkan1`, and all kill-switch toggles incl. new Phase 12 switches).
   - Export patches to `patches/mistral5-nano-opt11/` + `git am --3way` tree-SHA verify off `3d945ca5d` (or new upstream base if adopted).
   - Stage `builds/mistral5-nano-opt11-rc1/bin/`, write `handoff/PHASE12_REPORT.md` (with proposed UNAPPLIED `config.yaml` diff) + `runs/phase12/MANIFEST.json`, clean temp/logs, commit & push `origin/main` + tag `mistral5-nano-opt11-rc1`, verify R9700 idle (`< 500 MiB`).

---

## 1. Rebase Verification Summary (`runs/rebase_3d945ca5d/`)

Our 52 patches (`patches/mistral5-nano-opt10/`) were cleanly rebased onto upstream `origin/master @ 3d945ca5dfb54a7ba332aece425646ee7706e50d` (**61 upstream commits** ahead of `a5377922fc65`). Only **2 patches** had textual conflicts (5 hunks total):
- **Patch `0002` (PR #35176 `n_kv_max`):** Kept both upstream `top_k` / `--kv-offload-dir` (`gather_host_kv`, `20dfac565`) and `n_kv_max` in `src/llama-graph.{h,cpp}` + `src/models/nemochonk.cpp`.
- **Patch `0032` (`6B-1` `mmid_sel_n`):** Kept both upstream `d6b5810cc` `stride_batch_x/y` + `batch_aligned` and our `mmid_sel_n` selector in `ggml/src/ggml-vulkan/ggml-vulkan.cpp`.

Verified results (`runs/rebase_3d945ca5d/rebase_verify.json`, `runs/rebase_3d945ca5d/tbo_summary.txt`):
- **Build:** `cmake --build build-vk` passed (`376` targets, **`0` warnings in all overlapping files**, `1` warning total).
- **Patch round-trip:** `52/52` exported to `patches/mistral5-nano-opt10-rebased/` and reproduced identically (`tree SHA 496de55c2abec55fb89d1f6db5ca7bb5be3871d1`).
- **`test-backend-ops -b Vulkan1`:** **`28,382/28,382` passed** (`3/3` backends, **`0` failures**, incl. `d6b5810cc`'s new misaligned batch-stride GEMM tests!).
- **`canon5` warm ABBA (`BF16NoIQ1S`, 256 tok, `opt10-rc1` vs `opt10-rebased`):**
  - `d0_greedy`: `131.96 → 131.90 t/s` (`-0.05%`), **`5/5` bit-exact**
  - `d2_greedy`: `172.39 → 172.89 t/s` (`+0.29%`), **`5/5` bit-exact**, `acc 0.6791 → 0.6791`
  - `d2_sampled`: `162.27 → 161.86 t/s` (`-0.25%`), **`5/5` bit-exact**, `acc 0.6025 → 0.6025`
- **`12e4ac331` (`common_chat_dialect`) semantic check:** `enable_thinking=false` → `has_reasoning=False, content="4", finish="stop"`; `reasoning_effort="none"` → `has_reasoning=False, content="4", finish="stop"`; default → `has_reasoning=True` (`212` chars).
- **`code_edit_spec` parity vs Phase 11 (`opt10-rc1`):** **`12/12` SHA-256 bit-exact** (`stock 6/6`, `398.89 vs 422.44` single-shot variance on `log_quote_report`; `promoted 6/6`, `369.55 vs 370.90`).
- **Gate 1 VRAM check:** `stock_2x64k 29,009.0 MiB`, `promoted_2x64k 31,385.0 MiB`, `stock_1x256k 30,857.3 MiB` (all `0.0 MiB` swap, `< 32,300 MiB`).
- **Kill-switch spot checks:** `GGML_VK_DISABLE_LMHEAD_SCREEN_SAMPLED=1` (`158.65 t/s`, `1/1` parity) and `GGML_VK_DISABLE_GDN_PAD_FUSE=1` (`167.68 t/s`, `1/1` parity).

---

## 2. Certified Baselines & Diagnostic Notes

### Phase 11 (`mistral5-nano-opt10-rc1`, LIVE in `llama-swap`)
| Benchmark | Value |
| :--- | :--- |
| `canon5` greedy `d2` (stock / `BF16NoIQ1S`) | `178.93 / 185.37 t/s` (`acc 0.6590 / 0.6782`) |
| `canon5` sampled `d0` / `d2` (stock) | `129.52 / 167.02 t/s` (`acc 0.6227`) |
| `canon5` sampled `d0` / `d2` (`BF16NoIQ1S`) | `128.60 / 171.97 t/s` (`acc 0.6432`) |
| `code_edit_spec` (stock / `BF16NoIQ1S`) | `422.44 / 370.90 t/s` (`12/12` SHA-256 bit-exact) |
| `stock_q10` / `qwen4_q10` | `10/10 (180.37)` / `10/10 (183.88)` |
| `Step 1B 16K` / `spb40` / `Qualify10 @ 1024` | `20/20 (172.71)` / `39/40 (111.03, trunc=0)` / `7/10 (t07,t09 PASS @ 4096)` |
| Gate 1 max required / Gate 4 60-min soak | `31,720.5 MiB / 0.0 swap` / `2,654 req, 0 err, 31,409.9 MiB` |
| Live promotion smoke test (`mistral5-nano-coder`) | `185.39 t/s` sampled (`draft_acc 117/151`), `31,318.7 MiB`, `0.0` swap |

### Post-Promotion Diagnostic Findings (2026-12-22)
- **`q4_K m=12288 n=3 k=3072` is healthy:** In clean steady state (`33` `target_verify(n=3)` blocks, warmup excluded), median = **`50.51 us/call`** (`min 50.08`, `p95 50.95`, `max 52.65`, `0.91%` of step). The `2,573 us` entry in `post_opt10_perf_profile.json` was a one-off cold-start timestamp spike (always exclude warmup/prefill blocks when profiling!).
- **`GGML_VK_LMHEAD_SCREEN_SAMPLED_ROWS` sweep (`canon5`, `dmax=2`, `256 tok`, `seed=42`):**
  - `8192`: greedy `173.08`, sampled `170.06` (`acc 0.6791 / 0.6025`, `5/5`)
  - `4096`: greedy `173.51 (+0.25%)`, sampled `171.25 (+0.70%)` (`acc 0.6791 / 0.6025`, `5/5`)
  - `2048`: greedy `173.71 (+0.36%)`, sampled `171.81 (+1.03%)` (`acc 0.6791 / 0.6025`, `5/5`)
  - `1024`: greedy `173.49 (+0.24%)`, sampled **`172.18 (+1.25%)`** (`acc 0.6791 / 0.6025`, `5/5`)

---

## 3. Hard Invariants
1. **Never modify** `builds/mistral5-nano-opt{5,6,7,8,9,10}-rc1/`, `llama.cpp` branch `mistral5-nano-opt10`, baseline GGUFs (`ud-iq2-xxs/`, `mxfp4/`, `qwen4-35b-a3b/`, `BF16NoIQ1S`, `MXFP4Edge6`), `fleet-inference.service`, `/home/<user>/.config/llama-swap/config.yaml`, `config.yaml.bak-pre-opt{5,6,7,9,10}-rc1`, `runs/phase0..11/`, `runs/rebase_3d945ca5d/`, `harness/phase1_hard_quality_gate.py`, or OS drivers.
2. **Never push** to external upstream `llama.cpp` remotes. **NEVER open a GitHub PR or Draft PR.**
3. **Live worker hygiene:** Unload/stop live GPU workers (`systemctl --user restart fleet-inference.service` if `/unload` returns 405) before `:18080` / TBO runs (`card1` VRAM `< 500 MiB`). Pass `--device Vulkan1`. Always run `export PATH="$PWD/.venv/bin:$PATH"` before `cmake --build build-vk`.
4. **Budgets & hygiene:** Keep peak VRAM `< 32,300 MiB`, swap delta `0.0 MiB`, no bulky `.log` files in git. Every kept optimization requires its own `GGML_VK_DISABLE_*=1` kill switch, TBO ON/OFF pass, bit-exact greedy parity (`5/5`, or KL `< 1e-4` & top-64 recall `>= 99.9%` for sampled screening), and warm ABBA win.
5. **Do NOT retry** anything listed in `state_phase12.json`'s `do_not_retry` list (now includes closed Phase 11 items: `11B` SparseW2 on `IQ2_S` and `11C-2` `DMMV_WG_SIZE_LARGE` FP32 router).
