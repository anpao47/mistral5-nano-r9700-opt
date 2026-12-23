# Phase 14 Handoff — `GDN_WAB` `Q8_1` Cache Reuse, Dual Q+K `RMS_NORM`, Scratch `TOPK_SEL`, `F16` Router, Selective Re-Quantization (`BF16NoIQ1S 256K`), & Confidence-Gated `d=2/3` (`mistral5-nano-opt13`)

**Target host:** DISIRI (`ssh -o BatchMode=yes disiri ...`, AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `64 MiB` Infinity Cache; headless `amdgpu` runtime-PM fixed via `/etc/udev/rules.d/91-disiri-r9700-no-runpm.rules`, `power/control=on`)
**Live deployment (`llama-swap`):** **`mistral5-nano-opt12-rc1` LIVE** (`fleet-inference.service` @ `http://<DISIRI_HOST>:8000` serving `mistral5-nano-coder` [`mistral5_nano_opt12_2x64k`] & `mistral5-nano-256k` [`mistral5_nano_opt12_1x256k`]; backup `config.yaml.bak-pre-opt12-rc1` + all prior `bak-pre-opt{5..11}-rc1` intact)
**`llama.cpp` starting base:** local branch **`mistral5-nano-opt12`** @ `0da4e9859a81e3f7ab3b4744c372a66013028ea5` (**57 patches** off upstream `origin/master @ cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`, exact tree SHA **`89ac47d5c9e6ade87e897aa65137a845f3cdd3c5`**, exported to `patches/mistral5-nano-opt12/` and verified **57/57 clean `git am --3way` tree-SHA match**)
**Fallback `llama.cpp` branch (untouched):** `mistral5-nano-opt11` @ `52722ff1239938b370da335c42046778b3de1d3c` (off `3d945ca5dfb54a7ba332aece425646ee7706e50d`)
**Pre-rebase backup branch (untouched):** `mistral5-nano-opt12-pre-rebase` @ `65cbabcd6f2e9ea45b22c67ae9dcc5ab03269a99`
**Target branch / tag:** `llama.cpp` branch **`mistral5-nano-opt13`** off `0da4e9859` → outer repo annotated tag **`mistral5-nano-opt13-rc1`**

> **Roofline context:** In steady-state `d2_greedy` `target_verify(n=3)` (`14,600.55 us`), **~86% (`~12.56 ms`)** is pure GDDR6 weight-bandwidth matmuls (`5.51 ms` MoE experts + `7.05 ms` dense projections). Everything else combined is down to **`~2.04 ms` (`14.0%`)**. Phase 14 splits cleanly into **(A)** low-risk bit-exact kernel wins (`~300–450 us/step`), **(B)** quality-gated byte-reduction re-quantization (`+5%–8%` AND unlocking `BF16NoIQ1S 1x256K < 32,300 MiB`), and **(C)** speculative efficiency (`proxy → 262K_screen` + confidence-gated adaptive `d=2/3`).

---

## 0. High-Level Track Order (Exact Priority Order)

1. **Track 14A — Bit-Exact / Lossless Kernel Wins (`~300–450 us/step`, zero weight changes):**
   - **14A-1 — Fix `GDN_WAB_FUSED` `Q8_1` cache reuse & WG occupancy on `d2` (`GGML_VK_DISABLE_GDN_WAB_FUSE=1`):**
     - **Budget:** `GDN_WAB_FUSED` jumped from **`131.8 us`** (13C-1 FP32) to **`292.21 us`** (13C-3 `Q8_1`, `2.00%` of `d2_greedy`) — and `216.54 us` on `d0_greedy`.
     - **Estimated gain:** **`~140–170 us/step` (`+1.0%`)**, 100% bit-exact.
     - **What to do:** Inspect whether `ggml_vk_gdn_wab_fused` is missing `ctx->prealloc_y` cache hits (causing redundant `quantize_q8_1` + `ggml_vk_sync_buffers` 32×/step) and check Wave64 occupancy (`96` WGs on `64` CUs with `NUM_COLS=3`). Schedule `GDN_WAB_FUSED` immediately alongside `MUL_MAT_VEC_TRIPLE` sharing the exact same `x` in `prealloc_y`, and benchmark preserving `5/5` bit-exact parity.
   - **14A-2 — Dual Q+K `RMS_NORM+SCALE` fusion (`GGML_VK_DISABLE_QK_RMS_DUAL=1`):**
     - **Budget:** **`278.40 us/step` (`1.90%`)** on `d2_greedy` (`RMS_NORM(128,24,1,3)`: `171.54 us` + `RMS_NORM(128,24,3,3)`: `106.86 us`, `62.74×` total).
     - **Estimated gain:** **`~60–100 us/step` (`+0.4%–0.7%`)**, 100% bit-exact.
     - **What to do:** Batch the paired Q and K `RMS_NORM+SCALE` ops into one Wave64 dispatch without touching `gdp_qkv_conv_silu` (`9A-3a` is in `do_not_retry`), preserving exact `subgroupAdd` reduction order.
   - **14A-3 — Non-in-place scratch-buffered `LMHEAD_SCREEN_TOPK_SEL` batching (`GGML_VK_DISABLE_TOPK_SEL_BATCH=1`):**
     - **Budget:** **`148.32 us/step` (`0.98%`)** on `d2_sampled` (`2.71×` serial dispatches).
     - **Estimated gain:** **`~80–100 us/step` (`+0.5%–0.7%`)** on sampled decode.
     - **What to do:** Track `13D-2A` only failed because `gallocr` aliased `topk_vals_out[1]` and `[2]` at offset `38144`. Route batched `n=3` `TOPK_SEL` through a tiny dedicated scratch buffer (`< 4 KB`) outside `gallocr` alias slots.
   - **Gates:** TBO ON/OFF, **`5/5` bit-exact greedy parity** (`d0` & `d2`, or KL `< 1e-4` & top-64 recall `>= 99.9%` for `14A-3`), warm ABBA win on `stock` & `BF16NoIQ1S`, `0.0` swap.

2. **Track 14B — Quality-Gated Byte Reduction (Breaking the `640 GB/s` Wall + Unlocking `BF16NoIQ1S 1x256K`):**
   - **14B-1 — `F16` MoE Router Storage (`ffn_gate_inp.weight`):**
     - **Budget:** **`364.37 us/step` (`2.50%`)** on `d2_greedy` (`410.81 us` on `d0_greedy`), `~176 MB/step` of FP32 weight reads.
     - **Estimated gain:** **`~170–190 us/step` (`+1.2%–1.4%`)** and **`-88 MiB` VRAM** (zero `atomicAdd`/barrier penalty, unlike reverted `13B`).
     - **What to do:** Produce a **separate new GGUF variant** (NEVER overwrite baseline GGUFs!) converting only `ffn_gate_inp.weight` tensors from `F32 → F16`.
   - **14B-2 — Selective Dense Projection (`q6_K/q5_K → q4_K/iq4_xs`) & Middle-Layer `IQ2_S` Audit:**
     - **Budget:** Dense `q5_K` (`~3.6 ms`) + `q6_K` (`1.05 ms`) + `q8_0` (`0.70 ms`) + `MOE_DOWN_SUM` `iq2_s` (`~1.58 ms` on `BF16NoIQ1S`).
     - **Estimated gain:** **`~500–900 us/step` (`+4%–7%`)** AND **`~1–2 GiB` VRAM savings** — note `promoted_1x256k` currently peaks at **`32,616.1 MiB`** (only `316 MiB` over `32,300 MiB`!), so even a modest dense trim unlocks **`BF16NoIQ1S` at full `256K` context**!
     - **What to do:** Audit layer-by-layer sensitivity (keep GDN edge layers, `lm_head`, embeddings, and sensitive `wo`/`wg` intact). Test middle-layer `q6_K/q5_K → q4_K` and `ffn_down_exps` `iq2_s → iq2_xs/iq2_xxs` strictly on a new custom GGUF file.
   - **Strict Quality Gates (ALL required to promote a new GGUF):** PPL delta vs `BF16NoIQ1S` (`<= +0.02` target), `Step 1B 16K 20/20`, `spb40 >= 39/40` (`40/40` target), `Qualify10 @ 1024 >= 8/10`, `stock_q10 10/10`, `qwen4_q10 10/10`, `canon5` `acc` non-regressing (`>= 0.67`).

3. **Track 14C — Speculative Efficiency (`acc` & Adaptive Depth):**
   - **14C-1 — DVM3 `proxy → 262K_screen` Policy Audit (`GGML_VK_DISABLE_DVM3_SKIP_MID=1`):**
     - **Motivation:** Track `13D-1` (`runs/phase13/track13d/13d1_dvm3_audit.json`) discovered `262K_screen` achieves **dramatically higher `acc`** than pruned `32K`/`64K` tiers across coding AND multilingual prompts (`py_quicksort` dropped `-0.105` when cooled to `32K`).
     - **What to do:** Benchmark skipping `32K`/`64K` (going straight `proxy → 262K_screen`, plus tuning the proxy escalation threshold) measuring net `t/s` vs `acc` across `canon5`, coding, and CJK prompts.
   - **14C-2 — Confidence-Gated Speculative Depth `d=2 → d=3` (`GGML_VK_DISABLE_ADAPTIVE_D3=1`):**
     - **Motivation:** Unconditional `d=4` regressed in `10C-3` (`-15.6% to -22.8%`) because hard reasoning steps paid the extra verify cost.
     - **What to do:** Extend `n=3 → n=4` verify dynamically **only when** draft tokens 1 and 2 are high confidence (e.g. sweep `p1 >= {0.80, 0.85, 0.90} && p2 >= {0.75, 0.80, 0.85}`). Keep only if net `canon5`, `CES`, `Step 1B 16K`, and `spb40` all gain cleanly with `5/5` greedy parity (`temperature=0.0`).
   - *(Longer-term research outside Phase 14 kernel scope: distilled/multi-step MTP draft head targeting `acc > 0.75`.)*

4. **Track 14D — Upstream `llama.cpp` Delta Check / Rebase (`cbe12fcef+`, Read-Only Fetch):**
   - Fetch `origin/master` (read-only; **0 external pushes, 0 PRs**), check for Vulkan/GDN/MoE/FA wins since `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`, rebase if worthwhile, and re-verify `git am --3way` tree-SHA round-trip.

5. **Track 14E — Certification Gates 1–4 & Release (`mistral5-nano-opt13-rc1`):**
   - Steady-state profile → `runs/phase14/profiles/post_opt13_steady_profile.json`.
   - Full Gates 1–4 (`VRAM < 32,300 MiB`, `0.0` swap, full `test-backend-ops -b Vulkan1 >= 28,574`, **ALL 19 pre-existing + new Phase 14 kill switches**, warm ABBA vs frozen `builds/mistral5-nano-opt12-rc1/bin/`, `llama-bench`, `canon5`, `CES 12/12`, `stock_q10 10/10`, `qwen4_q10 10/10`, `Step 1B 16K 20/20`, `spb40 >= 39/40`, `Qualify10 @ 1024 >= 7/10`, `12e4ac331` check, detached `nohup` 60-min soak).
   - Export patches to `patches/mistral5-nano-opt13/` + `git am --3way` tree-SHA verify, stage `builds/mistral5-nano-opt13-rc1/bin/`, write `handoff/PHASE14_REPORT.md` (with proposed UNAPPLIED `config.yaml` diff) + `runs/phase14/MANIFEST.json`, clean `/tmp/*` and `.log`s, commit & push `origin/main` + tag `mistral5-nano-opt13-rc1`, verify R9700 idle (`< 500 MiB`).

---

## 1. Certified Phase 13 Baseline & Live Promotion (`mistral5-nano-opt12-rc1` LIVE)

### Certified Phase 13 Results (`runs/phase13/MANIFEST.json`, `handoff/PHASE13_REPORT.md`)
| Benchmark | `opt11-rc1` (Phase 12) | `opt12-rc1` (Phase 13, LIVE) | Delta |
| :--- | :---: | :---: | :---: |
| `d0_greedy` steady-state | `10,506.99 us` | **`10,018.02 us`** | **`-4.65%`** |
| `d2_greedy` `target_verify(n=3)` | `15,319.10 us` | **`14,600.55 us`** | **`-4.69%`** |
| `d2_sampled` `target_verify(n=3)` | `15,799.59 us` | **`15,138.62 us`** | **`-4.18%`** |
| `canon5 d2` greedy (stock / `BF16NoIQ1S`) | `183.07 / 190.90 t/s` | **`186.85 / 193.75 t/s`** (`acc 0.6590 / 0.6782`) | **+2.06% / +1.49%** |
| `canon5` sampled `d0 / d2` (stock) | `131.17 / 172.01 t/s` | **`133.43 / 174.52 t/s`** (`acc 0.6217`) | **+1.72% / +1.46%** |
| `canon5` sampled `d0 / d2` (`BF16NoIQ1S`) | `130.29 / 177.45 t/s` | **`132.70 / 179.86 t/s`** (`acc 0.6432`) | **+1.85% / +1.36%** |
| Gate 2b warm ABBA vs `opt11-rc1` (8 cells) | — | **`+0.83%` to `+2.03%`** | **`8/8` (`5/5` bit-exact, `0.0` swap)** |
| `code_edit_spec` (stock / `BF16NoIQ1S`) | `422.24 / 369.93 t/s` | **`422.44 / 370.48 t/s`** | **`12/12` SHA-256 bit-exact** |
| `stock_q10` / `qwen4_q10` | `10/10 (187.28)` / `10/10 (190.22)` | **`10/10 (190.66)` / `10/10 (192.72)`** | PASS (`+1.80% / +1.31%`) |
| `Step 1B 16K` | `20/20 (178.75, trunc=0)` | **`20/20 (181.56, trunc=0)`** | **+1.57%** |
| `spb40` (`rb8192, c=2`) | `39/40 (113.21, trunc=0)` | **`40/40 (113.25, trunc=0)`** | **first ever `40/40`!** |
| `Qualify10 @ 1024` | `8/10 (187.52)` | **`8/10 (191.58)`** (`t09 PASS @ 4096`) | **+2.17%** |
| `test-backend-ops -b Vulkan1` | `28,382/28,382` | **`28,574/28,574` (`3/3`, `0` fail)** | PASS (`+192` upstream tests) |
| Gate 1 max required VRAM | `31,720.5 MiB / 0.0 swap` | **`31,720.2 MiB / 0.0 swap`** | PASS |
| Gate 4 60-min soak | `2,711 req, 0 err, -0.224%` | **`2,749 req, 0 err, -0.216%, 31,488.3 MiB, 0.0 swap`** | PASS |

### Live Promotion Smoke Tests (`http://<DISIRI_HOST>:8000`, 2026-12-22)
- `config.yaml` backed up to `/home/<user>/.config/llama-swap/config.yaml.bak-pre-opt12-rc1` (exact 6-line alias/binary diff; `qwen4-*` untouched; permissions `0600`).
- **`mistral5-nano-coder` (`BF16NoIQ1S 2x64K`):** binary verified (`opt12-rc1/bin/llama-server`), first post-warmup greedy **`138.20 t/s`** (`draft_acc 146/220`), sampled (`t=0.6`) **`171.75 t/s`** (`draft_acc 139/235`), `enable_thinking=false` → `has_reasoning=False, content="4", finish="stop"`, live VRAM **`31,375.3 MiB`**, `swap_delta = 0.0 MiB`.
- **`mistral5-nano-256k` (`stock 1x256K`):** binary verified (`opt12-rc1/bin/llama-server`), first/warm greedy **`106.81 / 180.37 t/s`** (`draft_acc 138/236`), live VRAM **`29,854.3 MiB`**, `swap_delta = 0.0 MiB`.
- Post-smoke restart: `fleet-inference.service` `active`, `card1` idle VRAM **`57.1 MiB`**, `0 MiB` swap used.

### Steady-State `d2_greedy` Top Ops (`post_opt12_steady_profile.json`, `n=51`, `14,600.55 us`)
- `MMID_IQ_W32_RELU_SQR`: `2,862.85 us` (`19.61%`, `28×`)
- `MOE_DOWN_SUM`: `2,646.83 us` (`18.13%`, `28×`)
- `MUL_MAT_VEC`: `2,584.61 us` (`17.70%`, `168.16×` — incl. `q6_K m=3072 k=1536` `519.15`, `f32 m=512 k=3072` `364.37`)
- `MUL_MAT_VEC_TRIPLE`: `2,019.67 us` (`13.83%`, `32.0×`)
- `MUL_MAT+SCALE+TANH+SCALE+RELU+SQR`: `845.27 us` (`5.79%`, `32.0×`)
- `MUL_MAT+SILU` (`q6_K m=1536 k=3072`): `527.86 us` (`3.62%`, `31.37×`)
- `GDN_PAD_FUSED`: `472.16 us` (`3.23%`, `32.0×`)
- `MUL_MAT+ADD`: `395.30 us` (`2.71%`, `28.0×`)
- `LMHEAD_SCREEN_ARGMAX`: `384.68 us` (`2.63%`, `1.0×`)
- `TOPK_MOE_SIGMOID_NORM_BIAS`: `308.05 us` (`2.11%`, `28.0×`)
- `GDN_WAB_FUSED`: **`292.21 us`** (`2.00%`, `32.0×` — **Track 14A-1 target!**)
- `RMS_NORM+SCALE`: **`283.32 us`** (`1.94%`, `64.0×` — **Track 14A-2 target!**)
- `HC_WRITE_MIX_READ2_RMS_NORM`: `140.38 us` (`0.96%`, `27.02×`)
- `SET_ROWS`: `115.16 us` (`0.79%`, `25.0×`)
- `HC_WRITE_MIX_READ_RMS_NORM`: `108.39 us` (`0.74%`, `40.67×`)
- `draft_step` (`n=156`, `424.81 us`): `LMHEAD_SCREEN_TOPK 148.67 us (35.0%, 0.50×)`, `MUL_MAT_VEC 103.91 us (24.46%)`, `RMS_NORM+MUL 28.32 us (6.67%)`.
- `d2_sampled` `LMHEAD_SCREEN_TOPK_SEL`: `148.32 us` (`0.98%`, `2.71×` — **Track 14A-3 target!**)

---

## 2. Hard Invariants
1. **Never modify** `builds/mistral5-nano-opt{5,6,7,8,9,10,11,12}-rc1/`, `llama.cpp` branches `mistral5-nano-opt10`, `mistral5-nano-opt11`, or `mistral5-nano-opt12`, baseline GGUFs (`ud-iq2-xxs/`, `mxfp4/`, `qwen4-35b-a3b/`, `BF16NoIQ1S`, `MXFP4Edge6`), `fleet-inference.service`, `/home/<user>/.config/llama-swap/config.yaml`, `config.yaml.bak-pre-opt{5,6,7,9,10,11,12}-rc1`, `runs/phase0..13/`, `runs/rebase_3d945ca5d/`, `harness/phase1_hard_quality_gate.py`, or OS drivers.
2. **Never push** to external upstream `llama.cpp` remotes. **NEVER open a GitHub PR or Draft PR.**
3. **Live worker hygiene:** Unload/stop live GPU workers (`systemctl --user restart fleet-inference.service` if `/unload` returns 405) before `:18080` / TBO runs (`card1` VRAM `< 500 MiB`). Pass `--device Vulkan1`. Always run `export PATH="$PWD/.venv/bin:$PATH"` before `cmake --build build-vk`.
4. **Budgets & hygiene:** Peak VRAM `< 32,300 MiB`, swap delta `0.0 MiB`, zero bulky `.log` files in git, never print or commit `llama-swap` API keys. Every kept kernel optimization requires its own `GGML_VK_DISABLE_*=1` kill switch, TBO ON/OFF pass, **`5/5` bit-exact greedy parity** (remember Phase 13's Wave64 `Q8_1`/`subgroupAdd` lesson — `13C-3`!), and warm ABBA win.
5. **Do NOT retry** anything in `state_phase14.json`'s `do_not_retry` list (now includes Phase 13's 5 closed tracks: `13A`, `13B`, `13D-1`, `13D-2A` in-place, and `13D-2B`).
