# Phase 13 Handoff — `q6_K` `mmvq`, Router+`TOPK_MOE` Fusion, GDN Small-Proj & Post-Recurrence Epilogue, Draft Cooldown, & Upstream Rebase (`mistral5-nano-opt12`)

**Target host:** DISIRI (`ssh -o BatchMode=yes disiri ...`, AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `64 MiB` Infinity Cache; headless `amdgpu` runtime-PM fixed via `/etc/udev/rules.d/91-disiri-r9700-no-runpm.rules`, `power/control=on`)
**Live deployment (`llama-swap`):** **`mistral5-nano-opt11-rc1` LIVE** (`fleet-inference.service` @ `http://<DISIRI_HOST>:8000` serving `mistral5-nano-coder` [`mistral5_nano_opt11_2x64k`] & `mistral5-nano-256k` [`mistral5_nano_opt11_1x256k`]; backup `config.yaml.bak-pre-opt11-rc1` + all prior `bak-pre-opt{5,6,7,9,10}-rc1` intact)
**`llama.cpp` starting base:** local branch **`mistral5-nano-opt11`** @ `52722ff1239938b370da335c42046778b3de1d3c` (**55 patches** off upstream `origin/master @ 3d945ca5dfb54a7ba332aece425646ee7706e50d`, exact tree SHA **`8ea580e7b34b573d890dfdf4cdbadb5d4ff78301`**, exported to `patches/mistral5-nano-opt11/` and verified **55/55 clean `git am --3way` tree-SHA match**)
**Fallback `llama.cpp` branch (untouched):** `mistral5-nano-opt10` @ `e232dd09f97c1db8b724d3656a131e4c865cbeb0` (off `a5377922fc65d365f423e58a6999dbbfddbda2bd`)
**Target branch / tag:** `llama.cpp` branch **`mistral5-nano-opt12`** off `52722ff12` → outer repo annotated tag **`mistral5-nano-opt12-rc1`**

> **Roofline context:** In steady-state `d2_greedy` `target_verify(n=3)` (`15,319.1 us`), **81.4% (`12,469 us`)** is pure weight-bandwidth matmuls (MoE experts `36.3%` + dense projections `45.1%`). The tracks below target **`~1.2–1.8 ms/step` (`~8–12%`, toward `~205–215 t/s` on `canon5 d2`)** in clean, untried optimizations that do not overlap `do_not_retry`.

---

## 0. High-Level Track Order (Exact Priority Order)

1. **Track 13A — RDNA4 `q6_K` `mmvq` (`dp4a`) (`GGML_VK_DISABLE_Q6K_MMVQ=1`):**
   - **Budget:** **`1,032.0 us/step` (`6.74%`)** on `d2_greedy` (`q6_K m=3072 n=3 k=1536`: `30.39×`, `523.15 us`; `q6_K m=1536 n=3 k=3072` `MUL_MAT+SILU`: `31.37×`, `508.80 us`); also **`906.9 us/step` (`8.63%`)** on `d0_greedy`.
   - **Estimated gain:** **`~200–350 us/step` (`+1.3% to +2.3%`)**, benefiting both `d0` and `d2`.
   - **What to do:** `ggml_vk_should_use_mmvq` (`ggml-vulkan.cpp:8950`) hard-disables `mmvq` for `GGML_TYPE_Q6_K` on non-Intel GPUs due to 2-byte alignment, forcing all `62–63×/step` `q6_K` matvecs onto the slower FP32 dequant shader. First benchmark enabling `mmvq_q6` on RDNA4; if alignment causes issues or suboptimal speed, add an aligned `u16/u8`-load `q6_K` `mmvq` shader (preserving `MUL_MAT+SILU` fusion on `m=1536 k=3072`).
   - **Gates:** `test-backend-ops -b Vulkan1 -o MUL_MAT` ON/OFF (`3695/3695+`), `5/5` bit-exact greedy parity (`d0` & `d2`), warm ABBA win on `stock` & `BF16NoIQ1S`, `0.0` swap.

2. **Track 13B — Fuse FP32 MoE Router + `TOPK_MOE_SIGMOID_NORM_BIAS` (`GGML_VK_DISABLE_ROUTER_TOPK_FUSE=1`):**
   - **Budget:** **`784.6 us/step` (`5.12%`)** on `d2_greedy` (`f32 m=512 n=3 k=3072`: `27.45×`, `467.88 us` + `TOPK_MOE_SIGMOID_NORM_BIAS`: `28.0×`, `316.68 us`).
   - **Estimated gain:** **`~180–260 us/step` (`+1.2% to +1.7%`)**.
   - **What to do:** Currently the FP32 router writes `[512, 3]` logits to VRAM only for `TOPK_MOE` to immediately reload them across `28` barriers. Fuse router matvec + sigmoid/norm/bias/top-10 selection into a single workgroup-per-token (or split-K + fused reduce) dispatch, eliminating `28` dispatches + `28` barriers. (Note: `11C-2` `DMMV_WG_SIZE_LARGE` is in `do_not_retry` — do NOT retry changing `dmmv` WG size alone.)
   - **Optional sub-probe:** Check whether `f16` storage for the tiny router tensor is quality-neutral (PPL, `Qualify10`, `Step 1B 16K`, `canon5 acc`) — cuts `168 MB/step` of router weight reads in half. Keep separate from kernel fusion behind its own flag/re-quant validation.
   - **Gates:** `test-backend-ops -b Vulkan1 -o MUL_MAT,SIGMOID,ARGSORT,TOP_K` ON/OFF, `5/5` greedy parity (or strict PPL/quality gate for `f16`), warm ABBA win on `d0` & `d2`, `0.0` swap.

3. **Track 13C — GDN Small Projections (`w_a + w_b`) & Post-Recurrence Epilogue Fusion:**
   - **13C-1 — Fuse `w_a` (`m=24`) + `w_b` (`m=72`) (`GGML_VK_DISABLE_GDN_WAB_FUSE=1`):**
     - **Budget:** **`321.2 us/step` (`2.10%`)** on `d2_greedy` (`w_a` `q8_0 m=24 n=3 k=3072` `MUL_MAT+ADD+SOFTPLUS+MUL`: `32.0×`, `189.81 us`; `w_b` `q8_0 m=72 n=3 k=3072` `MUL_MAT+SIGMOID`: `31.37×`, `131.37 us`).
     - **Estimated gain:** **`~120–200 us/step` (`+0.8% to +1.3%`)**.
     - **What to do:** Both share the exact same `x` (`k=3072`), type (`q8_0`), and severely under-fill a 64-CU R9700 (`m=24`, `m=72`). Fuse into one `m=96` `q8_0` dispatch with split epilogues (`ADD+SOFTPLUS+MUL` vs `SIGMOID`), eliminating `32` dispatches + `32` redundant Q8_1 quantizations/re-reads. (Check `w_z` `m=1536` `q6_K` separately in 13A — total `w_a+w_b+w_z = 830 us`.)
   - **13C-2 — Fuse GDN Post-Recurrence Epilogue (`CONT` + `RMS_NORM+RESHAPE+MUL` + `MUL`) (`GGML_VK_DISABLE_GDN_EPILOGUE_FUSE=1`):**
     - **Budget:** **`357.6 us/step` (`2.33%`)** on `d2_greedy` (`MUL`: `31.37×`, `177.70 us` + `RMS_NORM+RESHAPE+MUL`: `31.37×`, `111.45 us` + `CONT`: `31.37×`, `68.46 us`).
     - **Estimated gain:** **`~150–230 us/step` (`+1.0% to +1.5%`)**.
     - **What to do:** In Track 12A, `compact_out` only failed due to the `CONT` reorder pull — not compaction itself. Fuse `CONT` + gated `RMS_NORM(64,24,3,1)` + `MUL(silu(z))` into a single post-GDN shader, eliminating `64–96` tiny dispatches/step without touching `gdp_qkv_conv_silu` (`9A-3a` is in `do_not_retry`).
   - **Gates:** TBO ON/OFF (`GATED_DELTA_NET`, `RMS_NORM`, `MUL`, `CONT`, `MUL_MAT`), `5/5` bit-exact greedy parity (`d0` & `d2`), `-np 2` parity, warm ABBA win on `stock` & `BF16NoIQ1S`, `0.0` swap.

4. **Track 13D — Draft `262K` Escalation Cooldown, Batched `TOPK_SEL`, & `GDN_REPLAY_STORE` Tail Fusion:**
   - **13D-1 — Drop Unscreened `128K` Tier + Cooldown (`GGML_VK_DISABLE_DVM3_COOLDOWN=1`, `GGML_VK_LMHEAD_SCREEN_DRAFT_ROWS`):**
     - **Budget:** **`~300 us/verify`** (`LMHEAD_SCREEN_TOPK 148.99 us × 2` draft steps = `35.07%` of `draft_step`).
     - **Estimated gain:** **`~120–220 us/verify` (`+0.8% to +1.4%`)**.
     - **What to do:** Track 12B showed single-token OOV latches `~55–63%` of coding prompts into `262K` (`295.4 us/call`) instead of `32K` (`73.7 us/call`). Track 12B's `oov128 >= 2` hysteresis regressed only because the intermediate unscreened `128K` tier is slower than screened `262K`. Test dropping `128K` → `32K → 64K → 262K_screened` with consecutive-in-vocab cooldown, plus a 1-env-var `M_draft=512` check (already supported by `m_cap`).
   - **13D-2 — Batch `n=3` `LMHEAD_SCREEN_TOPK_SEL` + Fuse `GDN_REPLAY_STORE` into GDN Tail (`GGML_VK_DISABLE_TOPK_SEL_BATCH=1`, `GGML_VK_DISABLE_GDN_REPLAY_TAIL_FUSE=1`):**
     - **Budget:** **`149.58 us`** (`d2_sampled` `TOPK_SEL` running `2.73×` serially @ `~55 us`) + **`76.42 us`** (`GDN_REPLAY_STORE`, `31.37× @ 2.44 us`).
     - **Estimated gain:** **`~100–150 us/step` (`+0.6% to +1.0%`)**.
     - **What to do:** Batch all 3 tokens of `LMHEAD_SCREEN_TOPK_SEL` in one dispatch on `d2_sampled` (`n=3`). Fuse `GDN_REPLAY_STORE` into the tail of `gated_delta_net.comp` (and test `lanes_per_column=32` **only** for `rep=1`, avoiding Track 12C-2's `d0` >2× regression!).
   - **Gates:** target KL `< 1e-4` & top-64 recall `>= 99.9%`, TBO ON/OFF (`TOP_K`, `GATED_DELTA_NET`, `CPY`), `5/5` parity, warm ABBA win on `d2_greedy` / `d2_sampled`, zero `d0` regression.

5. **Track 13E — Upstream `llama.cpp` Rebase (`3d945ca5d → c755a7284+`, Read-Only Fetch):**
   - Pull the 31+ upstream commits flagged in Track 12D (`runs/phase12/track12d/upstream_check.json`):
     - `869eb9625` (PR #34419): `vulkan: faster get_rows for short rows`
     - `477ff0439` (PR #35044): `vulkan: fix partial KV tiles in the coopmat1 flip flash attention`
     - `7ce5c6d4c` (PR #35448): `vulkan: keep views before their readers when placing an epilogue`
     - `a2f6dc2ca` (PR #35202): `vulkan: add missing copy sync`
     - `eab7ba7ff` (PR #34494): `vulkan: enable multi_add fusion without RTE fp16 support` (low priority on R9700)
   - Re-apply all Phase 13 patches cleanly, verify `git am --3way` tree-SHA round-trip, `test-backend-ops -b Vulkan1`, and `12e4ac331` thinking check. (**0 external pushes, 0 PRs.**)

6. **Track 13F — Certification Gates 1–4 & Release (`mistral5-nano-opt12-rc1`):**
   - Warmup-excluded steady-state profile → `runs/phase13/profiles/post_opt12_steady_profile.json`.
   - Full Gates 1–4 (VRAM `< 32,300 MiB`, `0.0` swap, full `test-backend-ops -b Vulkan1 >= 28,382`, ALL 17+ kill switches, warm ABBA vs `builds/mistral5-nano-opt11-rc1/bin/`, `llama-bench`, `canon5`, `CES 12/12`, `stock_q10 10/10`, `qwen4_q10 10/10`, `Step 1B 16K 20/20`, `spb40 >= 39/40`, `Qualify10 @ 1024 >= 7/10`, `12e4ac331` check, detached `nohup` 60-min soak).
   - Export patches to `patches/mistral5-nano-opt12/` + `git am --3way` tree-SHA verify, stage `builds/mistral5-nano-opt12-rc1/bin/`, write `handoff/PHASE13_REPORT.md` (with proposed UNAPPLIED `config.yaml` diff) + `runs/phase13/MANIFEST.json`, clean `/tmp/*` and `.log`s, commit & push `origin/main` + tag `mistral5-nano-opt12-rc1`, verify R9700 idle (`< 500 MiB`).

### Beyond `~215 t/s` — Breaking the Weight-Bandwidth Wall (Longer-Term Exploration)
Because MoE (`5.56 ms`) + dense matmuls (`6.91 ms`) dominate, breaking far past `~215 t/s` requires **fewer bytes per accepted token**:
- **Higher MTP acceptance (`acc > 0.68`):** Better-aligned/distilled MTP draft head, or **confidence-gated** speculative depth-3 verification (only expanding past `d2` when draft confidence is high — do NOT retry unconditional `d4` from `10C-3`).
- **Selective non-MoE re-quantization:** e.g. `f32` router → `f16`, or selective `q5_K → q4_K` on insensitive dense projections — strictly gated by PPL, `Qualify10`, `Step 1B 16K`, and `spb40`.

---

## 1. Certified Phase 12 Baseline & Live Promotion (`mistral5-nano-opt11-rc1` LIVE)

### Certified Phase 12 Results (`runs/phase12/MANIFEST.json`, `handoff/PHASE12_REPORT.md`)
| Benchmark | `opt10-rc1` (Phase 11) | `opt11-rc1` (Phase 12, LIVE) | Delta |
| :--- | :---: | :---: | :---: |
| `d2_greedy` `target_verify(n=3)` | `16,713.3 us` | **`15,319.1 us`** | **`-8.34%`** |
| `d2_greedy` `draft_step` | `547.8 us` | **`424.79 us`** | **`-22.46%`** |
| `canon5 d2` greedy (stock / `BF16NoIQ1S`) | `178.93 / 185.37 t/s` | **`183.07 / 190.90 t/s`** (`acc 0.6590 / 0.6782`) | **+2.31% / +2.98%** |
| `canon5` sampled `d0 / d2` (stock) | `129.52 / 167.02 t/s` | **`131.17 / 172.01 t/s`** (`acc 0.6217`) | **+1.27% / +2.99%** |
| `canon5` sampled `d0 / d2` (`BF16NoIQ1S`) | `128.60 / 171.97 t/s` | **`130.29 / 177.45 t/s`** (`acc 0.6432`) | **+1.31% / +3.19%** |
| Gate 2b warm ABBA vs `opt10-rc1` (8 cells) | — | **`+1.19%` to `+3.80%`** | **`8/8` (`5/5` exact, `0.0` swap)** |
| `code_edit_spec` (stock / `BF16NoIQ1S`) | `422.44 / 370.90 t/s` | **`422.24 / 369.93 t/s`** | **`12/12` SHA-256 bit-exact** |
| `stock_q10` / `qwen4_q10` | `10/10 (180.37)` / `10/10 (183.88)` | **`10/10 (187.28)` / `10/10 (190.22)`** | PASS |
| `Step 1B 16K` | `20/20 (172.71)` | **`20/20 (178.75, trunc=0)`** | **+3.50%** |
| `spb40` (`rb8192, c=2`) | `39/40 (111.03, trunc=0)` | **`39/40 (113.21, trunc=0)`** | **+1.96%** |
| `Qualify10 @ 1024` | `7/10` | **`8/10 (187.52)`** (`t09 PASS @ 4096`) | PASS (`+1`) |
| `test-backend-ops -b Vulkan1` | `28,382/28,382` | **`28,382/28,382` (`3/3`, `0` fail)** | PASS |
| Gate 1 max required VRAM | `31,720.5 MiB / 0.0 swap` | **`31,720.5 MiB / 0.0 swap`** | PASS |
| Gate 4 60-min soak | `2,654 req, 0 err, -0.14%` | **`2,711 req, 0 err, -0.224%, 31,458.3 MiB, 0.0 swap`** | PASS |

### Live Promotion Smoke Tests (`http://<DISIRI_HOST>:8000`, 2026-12-22)
- `config.yaml` backed up to `/home/<user>/.config/llama-swap/config.yaml.bak-pre-opt11-rc1` (exact 6-line alias/binary diff; `qwen4-*` untouched).
- **`mistral5-nano-coder` (`BF16NoIQ1S 2x64K`):** binary verified (`opt11-rc1/bin/llama-server`), warm greedy **`197.07 t/s`** (`draft_acc 151/208`), first sampled `133.50–133.75 t/s` (`draft_acc 150/212`), `enable_thinking=false` → `has_reasoning=False, content="4", finish="stop"`, live VRAM **`31,315.6 MiB`**, `swap_delta = 0.0 MiB`.
- **`mistral5-nano-256k` (`stock 1x256K`):** binary verified (`opt11-rc1/bin/llama-server`), first/warm greedy **`136.66 / 161.81 t/s`** (`draft_acc 68/118`), live VRAM **`29,922.0 MiB`**, `swap_delta = 0.0 MiB`.
- Post-smoke restart: `fleet-inference.service` `active (running)`, `card1` idle VRAM **`57.1 MiB`**, `0 MiB` swap used.

### Steady-State `d2_greedy` Top Ops (`post_opt11_steady_profile.json`, `n=51`, `15,319.1 us`)
- `MMID_IQ_W32_RELU_SQR`: `2,894.86 us` (`18.90%`, `28×`)
- `MUL_MAT_VEC`: `2,718.45 us` (`17.75%`, `168.16×` — incl. `q5_K m=3072 k=4096` `897.82`, `q6_K m=3072 k=1536` `523.15`, `f32 m=512 k=3072` `467.88`)
- `MOE_DOWN_SUM`: `2,669.28 us` (`17.42%`, `28×`)
- `MUL_MAT_VEC_TRIPLE`: `2,038.66 us` (`13.31%`, `32.0×`)
- `MUL_MAT+SCALE+TANH+SCALE+RELU+SQR`: `851.59 us` (`5.56%`, `32.0×`)
- `GDN_PAD_FUSED`: `595.37 us` (`3.89%`, `32.0×`)
- `MUL_MAT+SILU` (`q6_K m=1536 k=3072`): `508.80 us` (`3.32%`, `31.37×`)
- `MUL_MAT+ADD`: `406.02 us` (`2.65%`, `28.0×`)
- `LMHEAD_SCREEN_ARGMAX`: `386.06 us` (`2.52%`, `1.0×`)
- `TOPK_MOE_SIGMOID_NORM_BIAS`: `316.68 us` (`2.07%`, `28.0×`)
- `MUL_MAT+ADD+SOFTPLUS+MUL` (`w_a`): `189.81 us` (`1.24%`, `32.0×`)
- `MUL` (GDN out): `177.70 us` (`1.16%`, `31.37×`)
- `MUL_MAT+SIGMOID` (`w_b`): `131.37 us` (`0.86%`, `31.37×`)
- `RMS_NORM+RESHAPE+MUL`: `111.45 us` (`0.73%`, `31.37×`)
- `GDN_REPLAY_STORE`: `76.42 us` (`0.50%`, `31.37×`)
- `CONT`: `68.46 us` (`0.45%`, `31.37×`)
- `draft_step` (`n=156`, `424.79 us`): `LMHEAD_SCREEN_TOPK 148.99 us (35.07%, 0.50×, med 295.4 us)`, `MUL_MAT_VEC 102.78 us (24.19%)`, `TOPK_SEL 7.28 us (med 14.52 us)`.

---

## 2. Hard Invariants
1. **Never modify** `builds/mistral5-nano-opt{5,6,7,8,9,10,11}-rc1/`, `llama.cpp` branches `mistral5-nano-opt10` or `mistral5-nano-opt11`, baseline GGUFs (`ud-iq2-xxs/`, `mxfp4/`, `qwen4-35b-a3b/`, `BF16NoIQ1S`, `MXFP4Edge6`), `fleet-inference.service`, `/home/<user>/.config/llama-swap/config.yaml`, `config.yaml.bak-pre-opt{5,6,7,9,10,11}-rc1`, `runs/phase0..12/`, `runs/rebase_3d945ca5d/`, `harness/phase1_hard_quality_gate.py`, or OS drivers.
2. **Never push** to external upstream `llama.cpp` remotes. **NEVER open a GitHub PR or Draft PR.**
3. **Live worker hygiene:** Unload/stop live GPU workers (`systemctl --user restart fleet-inference.service` if `/unload` returns 405) before `:18080` / TBO runs (`card1` VRAM `< 500 MiB`). Pass `--device Vulkan1`. Always run `export PATH="$PWD/.venv/bin:$PATH"` before `cmake --build build-vk`.
4. **Budgets & hygiene:** Peak VRAM `< 32,300 MiB`, swap delta `0.0 MiB`, zero bulky `.log` files in git, never print or commit `llama-swap` API keys. Every kept optimization requires its own `GGML_VK_DISABLE_*=1` kill switch, TBO ON/OFF pass, bit-exact greedy parity (`5/5`, or KL `< 1e-4` & top-64 recall `>= 99.9%` for sampled screening), and warm ABBA win.
5. **Do NOT retry** anything in `state_phase13.json`'s `do_not_retry` list (now includes Phase 12's 3 closed items: `12A` `compact_out` + `CONT` reorder pull, `12B` `DVM3 oov128 >= 2` hysteresis keeping unscreened `128K`, and `12C-2` `GDN_PAD_FUSED` global `lanes_per_column=16/32`).
