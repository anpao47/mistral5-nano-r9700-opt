# Phase 15 Handoff — Unsloth `mtp-Q8_0` & `UD-IQ3_XXS` MoE Grafts, Vision `mmproj`, `d0` GDN Anomaly, `q8_0` Latent/Draft Matvecs, & `n=3` MoE Scheduling (`mistral5-nano-opt14`)

**Target host:** DISIRI (`ssh -o BatchMode=yes disiri ...`, AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `64 MiB` Infinity Cache; headless `amdgpu` runtime-PM fixed via `/etc/udev/rules.d/91-disiri-r9700-no-runpm.rules`, `power/control=on`)
**Live deployment (`llama-swap`):** **`mistral5-nano-opt13-rc1` LIVE** (`fleet-inference.service` @ `http://<DISIRI_HOST>:8000` serving `mistral5-nano-coder` [`mistral5_nano_opt13_2x64k`] & `mistral5-nano-256k` [`mistral5_nano_opt13_1x256k`]; backup `config.yaml.bak-pre-opt13-rc1` + all prior `bak-pre-opt{5..12}-rc1` intact)
**`llama.cpp` starting base:** local branch **`mistral5-nano-opt13`** @ `3c756a2a371937cdab99b15857c99bd8959da57f` (**60 patches** off upstream `origin/master @ cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`, exact tree SHA **`0d8b91b8a7e7073d722adae360b04c1db9eb6d46`**, exported to `patches/mistral5-nano-opt13/` and verified **60/60 clean `git am --3way` tree-SHA match**)
**Fallback `llama.cpp` branch (untouched):** `mistral5-nano-opt12` @ `0da4e9859a81e3f7ab3b4744c372a66013028ea5` (off `cbe12fcef`)
**Target branch / tag:** `llama.cpp` branch **`mistral5-nano-opt14`** off `3c756a2a3` → outer repo annotated tag **`mistral5-nano-opt14-rc1`**

> **Roofline & headroom context:** In `opt13-rc1` steady-state `d2_greedy` `target_verify(n=3)` (`14,696.04 us`), **~88% (`~12.9 ms`)** is matmul weight bandwidth (`5.57 ms` MoE routed experts + `~7.3 ms` dense projections & LM head). Phase 14 showed that **down-quantizing dense trunk or router weights (`14B-1`, `14B-2`) breaks MTP draft calibration**, whereas Gate 1 max required VRAM dropped `-444.5 MiB` (`31,720.2 → 31,275.7 MiB`), leaving **`~1.0 GiB` of unused VRAM headroom** below the `32,300 MiB` ceiling. Meanwhile, `post_opt13_steady_profile.json` revealed three concrete bit-exact Vulkan hotspots (`d0` `GDN_POST_EPILOGUE` + `GDP_QKV_CONV_SILU` running `2.4–3.0×` slower at `n=1` than `n=3`, low-bandwidth `q8_0` latent/draft matvecs at `~173–290 GB/s`, and `n=3` `MOE_DOWN_SUM`/`MMID_IQ_W32` scaling). Phase 15 targets **quality + MTP acceptance gains via Unsloth assets (15A)**, **bit-exact Vulkan decode/verify wins (15B)**, and **conditional speculative/upstream work (15C)** before **Gates 1–4 certification (15D)**.

---

## 0. High-Level Track Order (Exact Priority Order)

1. **Track 15A — Unsloth Quant, MTP Draft Head, & Multimodal Audit (`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`):**
   - **15A-1 — Unsloth `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (`3.29 GiB`) vs `mtp-MXFP4.gguf` (`3.29 GiB`) [+ `mtp-BF16.gguf` ceiling check]:**
     - **Motivation:** Unsloth's `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (`3,530,492,736` B, SHA prefix `634a6f417421`) has the **exact same `3.29 GiB` VRAM footprint** (`+30 KB`) as our current `mtp-MXFP4.gguf` (`3,530,462,432` B). Any free `acc` gain (`+0.01` to `+0.02`) directly boosts decode `t/s` (`+1.5%–3.0%`) with zero kernel risk.
     - **What to do:**
       1. Inspect GGUF tensor types of `mtp-Q8_0.gguf` vs our local `mtp-MXFP4.gguf` (save strictly as an additive file under `/home/<user>/Models/mistral5-nano/unsloth-mtp/`, NEVER touch `mxfp4/`).
       2. Run warm ABBA (`canon5` greedy & sampled, `stock` & `BF16NoIQ1S`) comparing `mtp-MXFP4.gguf` vs `mtp-Q8_0.gguf` on `opt13-rc1` binaries, recording `acc`, `t/s`, `draft_step_us`, VRAM, and `0.0` swap.
       3. Also check `mtp/mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (`4.76 GiB`) on `stock UD-IQ2_XXS` (`1×64K`/`2×64K` has `~2.5 GiB` VRAM headroom) to measure the upper bound of MTP draft precision.
       4. Keep/promote `mtp-Q8_0.gguf` ONLY if it wins warm ABBA `t/s` and `acc` without regressing `Step 1B 16K 20/20`, `spb40 >= 39/40`, `Qualify10 >= 8/10`, `CES`, or `VRAM < 32,300 MiB`.
   - **15A-2 — Selective `UD-IQ3_XXS` (`38.56 GiB`) / `UD-Q2_K_XL` (`35.69 GiB`) HTTP `Range` MoE Grafts on `BF16NoIQ1S` (`~1.0 GiB` VRAM headroom):**
     - **Motivation:** `BF16NoIQ1S` (`27.243 GiB`) currently peaks at `31,275.7 MiB` in `2×64K` (`-1,024 MiB` below the `32,300 MiB` ceiling), and still has `20` `ffn_up_exps` at `IQ2_XXS`, `5` `ffn_down_exps` at `IQ2_XXS`, and `8` `ffn_up_exps` at `IQ2_XS`. Unlike Phase 14B (which down-quantized dense layers and hurt MTP `acc`), **upgrading** remaining `IQ2_XXS` MoE expert tensors from Unsloth's BF16-sourced `UD-IQ3_XXS` (`38.56 GiB`, LFS `188ff74867fc`) or `UD-Q2_K_XL` (`35.69 GiB`, LFS `fd09188dc98e`) moves target hidden states *closer* to native `MXFP4` — potentially improving **both** quality (PPL, `Qualify10`, `spb40`) and MTP draft acceptance (`acc`).
     - **What to do:**
       1. Reuse `scripts/phase6_hf_range_graft.py` (HTTP `Range` header inspection + selective slice download — do NOT download full `38.56 GiB` files unless needed) to inspect the tensor-type table of `UD-IQ3_XXS.gguf` vs `BF16NoIQ1S.gguf` (note: skip `7A-2`'s already-tested `candI/J/K` recipes in `do_not_retry`; focus on `UD-IQ3_XXS` upgrades of the lowest-precision/most-sensitive MoE layers within `+700–900 MiB` VRAM so `2×64K` stays `<= 32,200 MiB`).
       2. Check `imatrix_unsloth.gguf_file` (`0.26 GiB`, LFS `65ddce80173f`) vs our `nemochonk_mxfp4_imatrix.gguf` if layer sensitivity ranking is needed.
       3. Write candidate GGUFs strictly as additive temporary files (NEVER modify `BF16NoIQ1S`, `MXFP4Edge6`, `ud-iq2-xxs/`, or `mxfp4/`), and delete rejected candidates after logging evidence JSONs.
       4. **Strict Promotion Gate for any new GGUF:** Held-out PPL strictly better than `BF16NoIQ1S`, `canon5` greedy `acc >= 0.6782` (non-regressing), net `canon5 d2` `t/s` non-regressing (`>= -0.5%` if major quality win, ideally positive via higher `acc`), `Step 1B 16K 20/20`, `spb40 >= 39/40` (`40/40` target), `Qualify10 @ 1024 >= 8/10`, `stock_q10 10/10`, `qwen4_q10 10/10`, Gate 1 `2×64K` VRAM `< 32,300 MiB` with `0.0` swap.
   - **15A-3 — Optional Multimodal Vision Profile (`mmproj-F16.gguf`, `3.11 GiB`):**
     - **What to do:** Download `mmproj-F16.gguf` (`3.11 GiB`, LFS `35d858593cc3`) into `/home/<user>/Models/mistral5-nano/mmproj/`, verify VRAM & basic multimodal image-understanding smoke test pairing `stock UD-IQ2_XXS` (`24.92 GiB`) + `mmproj-F16.gguf` (`3.11 GiB`) at `1×64K` (without MTP, and check whether MTP fits `< 32,300 MiB`), and propose an optional UNAPPLIED `mistral5-nano-vision` block in `PHASE15_REPORT.md` if clean.

2. **Track 15B — Bit-Exact Vulkan Decode & Verify Kernels (From `post_opt13_steady_profile.json`):**
   - **15B-1 — Diagnose & Fix `d0` `n=1` `GDN_POST_EPILOGUE` + `GDP_QKV_CONV_SILU` Stall Anomaly (`GGML_VK_DISABLE_GDN_N1_OPT=1` or existing kill switches):**
     - **Budget & Anomaly:** In `post_opt13_steady_profile.json`, BOTH kernels run **`2.4–3.0×` slower at `n=1` (`d0`) than at `n=3` (`d2`)**:
       - `GDN_POST_EPILOGUE`: **`182.52 us`** (`med 5.72 us × 32`) on `d0_greedy` vs **`60.46 us`** (`med 1.89 us × 32`) on `d2_greedy`!
       - `GDP_QKV_CONV_SILU`: **`190.81 us`** (`med 6.01 us × 32`) on `d0_greedy` vs **`78.68 us`** (`med 2.46 us × 32`) on `d2_greedy`!
     - **Estimated gain:** **`~150–220 us/step` (`+1.5%–2.2%`) on `d0`**, 100% bit-exact.
     - **What to do:** Inspect `ggml_vk_gdn_post_epilogue` and `ggml_vk_gdp_qkv_conv_silu` dispatch/sync/barrier/grid/pipeline paths for `n=1` vs `n=3` (e.g., whether `n=1` triggers an extra pipeline barrier, host/graph sync, sub-optimal workgroup geometry, or `PERF_LOGGER` / hazard-tracking false dependency). Fix cleanly preserving **`5/5` bit-exact parity** and TBO ON/OFF pass.
   - **15B-2 — Latent Shortcut & Draft `q8_0` Small-`m`/`k` Decode Matvecs (`GGML_VK_DISABLE_Q8_0_LATENT_OPT=1`):**
     - **Budget:** On `d2_greedy`, the 28 MoE latent projections read only `2.51 MB` per layer (`3.92 us` roofline at `640 GB/s`) yet take **`634.5 us/step` (`4.3%` of step)**:
       - `MUL_MAT+ADD q8_0 m=3072 n=3 k=768`: **`395.89 us`** (`med 14.51 us`, `~173 GB/s` — `27%` of peak!)
       - `MUL_MAT_VEC q8_0 m=768 n=3 k=3072`: **`238.60 us`** (`med 8.67 us`, `~290 GB/s` — `45%` of peak!)
       - Plus **`103.23 us`** (`24.1%`) of `q8_0` matvecs in `draft_step` (`3072×6144`, `3072×4096`, `4096×3072`, `768×3072`)!
     - **Estimated gain:** **`~150–280 us/step` (`+1.0%–1.9%`)** across `d0`, `d2`, and MTP draft steps, 100% bit-exact (keep Wave64/exact `dp4a` `Q8_1_x4` accumulation order!).
     - **What to do:** Profile occupancy / `NUM_ROWS` / `K`-unroll / `ADD` epilogue path in `mul_mat_vec_q8_0` (`n=1..3`, especially `k=768` where `K/32 = 24` blocks leaves most lanes under-utilized if `DMMV_WG_SIZE` or `N_ROWS` isn't tuned for short `K=768`!). Note `6C-1a` (`rows=2/4` on stock `mul_mat_vec_q*_q8_1`) and `6C-1b` (`matvec_midbatch_q8_1`) are in `do_not_retry`, so specifically check `k=768` lane utilization, `Q8_1` quantize/cache reuse, and `MUL_MAT+ADD` fusion overhead for `q8_0`.
   - **15B-3 — `MOE_DOWN_SUM` (`2,676 us`) & `MMID_IQ_W32_RELU_SQR` (`2,892 us`) `n=3` Verify Audit (`37.9%` of `d2`):**
     - **Budget:** **`5,567 us/step`** on `d2_greedy` (`2,891.67 us` up + `2,675.63 us` down).
     - **Observation:** `MOE_DOWN_SUM iq2_s` scales **`2.63×`** from `n=1` (`35.99 us`) to `n=3` (`94.50 us`) even though `20–30%` of active experts repeat across the 3 verify tokens in the `64 MiB` Infinity Cache.
     - **What to do:** Audit workgroup dispatch order (`(row, expert, batch)` vs `(expert, batch, row)` to maximize L2/Infinity-Cache locality for shared experts across the 3 verify tokens!), `iq2_s`/`iq2_xxs` LUT/unpack instruction mix, and `MOE_DOWN_SUM` accumulation/writeout overhead — strictly avoiding `8A-2a` (`acc_b[4]` VGPR bloat), `5B-3b` (branchless packed16), and `10B-2` (on-device expert dedup). Even a `5–8%` win here is **`280–445 us/step` (`+1.9%–3.0%` on `d2`)**.
   - **Gates for all 15B kernels:** Own `GGML_VK_DISABLE_*=1` kill switch, TBO ON/OFF pass, **`5/5` bit-exact greedy parity** (`d0` & `d2`, preserving Wave64 exactness per `13C-3`), warm ABBA win on both `stock` & `BF16NoIQ1S`, `0.0` swap.

3. **Track 15C — Conditional Speculative Infrastructure & Upstream Check:**
   - **15C-1 (Conditional — ONLY if `15A` pushes `canon5` `acc >= 0.70–0.72`):** Multi-shape Vulkan decode graph / command-buffer cache so `ggml_backend_sched` / `ggml_vk` can cache `n=3` and `n=4` verify graphs without the `-20%` to `-34%` reallocation thrash observed in `14C-2`. Skip if `acc < 0.70`.
   - **15C-2 — Upstream `llama.cpp` Delta Check / Rebase (`cbe12fcef+`, Read-Only Fetch):**
     - Fetch `origin/master` (read-only; **0 external pushes, 0 PRs**), check for Vulkan/GDN/MoE/FA PRs or `#35176` (`indexer_top_k`) landing since `b580dc116`, rebase only if worthwhile, and re-verify `git am --3way` tree-SHA round-trip.

4. **Track 15D — Certification Gates 1–4 & Release (`mistral5-nano-opt14-rc1`):**
   - Steady-state profile → `runs/phase15/profiles/post_opt14_steady_profile.json`.
   - Full Gates 1–4 (`VRAM < 32,300 MiB`, `0.0` swap, full `test-backend-ops -b Vulkan1 >= 28,574`, **ALL 21 pre-existing + new Phase 15 kill switches**, 8-cell warm ABBA vs frozen `builds/mistral5-nano-opt13-rc1/bin/`, `llama-bench`, `canon5`, `CES 12/12`, `stock_q10 10/10`, `qwen4_q10 10/10`, `Step 1B 16K 20/20`, `spb40 >= 39/40`, `Qualify10 @ 1024 >= 8/10`, `12e4ac331` thinking check, ITL + Hermes runs, detached `nohup` 60-min soak).
   - Export patches to `patches/mistral5-nano-opt14/` + `git am --3way` exact tree-SHA verify, stage `builds/mistral5-nano-opt14-rc1/bin/`, write `handoff/PHASE15_REPORT.md` (with proposed UNAPPLIED `config.yaml` diff) + `runs/phase15/MANIFEST.json`, clean `/tmp/*` and `.log`s, commit & push `origin/main` + annotated tag `mistral5-nano-opt14-rc1`, verify R9700 idle (`< 500 MiB` VRAM, `0.0 MiB` swap).

---

## 1. Certified Phase 14 Baseline & Live Promotion (`mistral5-nano-opt13-rc1` LIVE)

### Certified Phase 14 Results (`runs/phase14/MANIFEST.json`, `handoff/PHASE14_REPORT.md`)
| Benchmark | `opt12-rc1` (Phase 13) | `opt13-rc1` (Phase 14, LIVE) | Delta |
| :--- | :---: | :---: | :---: |
| `GDN_WAB_FUSED` (`d0` / `d2_greedy` / `d2_sampled`) | `216.54 / 292.21 / 319.88 us` | **`122.77 / 179.61 / 177.90 us`** | **`-43.3% / -38.5% / -44.4%`** |
| `TOPK_MOE_SIGMOID_NORM_BIAS` (`d0` / `d2_greedy` / `d2_sampled`) | `225.80 / 308.05 / 314.93 us` | **`183.58 / 268.72 / 272.25 us`** | **`-18.7% / -12.8% / -13.6%`** |
| `LMHEAD_SCREEN_TOPK` + `TOPK_SEL` (`d2_sampled` A/B) | `649.36 us` | **`546.44 us`** | **`-102.92 us (-15.8%)`** |
| `llama-bench` `d0` `pp1124 / tg128` (stock) | `3,052.16 / 125.60` | **`3,049.35 / 125.49`** | Neutral (`-0.09%`) |
| `llama-bench` `d0` `pp1124 / tg128` (`BF16NoIQ1S`) | `2,991.11 / 124.46` | **`2,985.64 / 124.71`** | **`+0.20%` `tg128`** |
| `canon5 d2` greedy (stock / `BF16NoIQ1S`) | `186.85 / 193.75 t/s` | **`187.83 / 193.75 t/s`** (`acc 0.6590 / 0.6782`) | **`+0.52%` stock / parity** |
| `canon5` sampled `d0 / d2` (stock) | `133.43 / 174.52 t/s` | **`133.58 / 175.75 t/s`** (`acc 0.6217`) | **`+0.11% / +0.70%`** |
| `canon5` sampled `d0 / d2` (`BF16NoIQ1S`) | `132.70 / 179.86 t/s` | **`132.66 / 180.76 t/s`** (`acc 0.6432`) | **`-0.03% / +0.50%`** |
| Gate 2b warm ABBA vs `opt12-rc1` (8 cells) | — | **`+0.10%` to `+0.53%` on `4/4` `d2`** | **`8/8` (`5/5` bit-exact, `0.0` swap)** |
| `code_edit_spec` (stock / `BF16NoIQ1S`) | `422.44 / 370.48 t/s` | **`422.76 / 371.16 t/s`** | **`12/12` SHA-256 bit-exact** |
| `stock_q10` / `qwen4_q10` | `10/10 (190.66)` / `10/10 (192.72)` | **`10/10 (191.30)` / `10/10 (193.67)`** | PASS (`+0.34% / +0.49%`) |
| `Step 1B 16K` | `20/20 (181.56, trunc=0)` | **`20/20 (181.92, trunc=0)`** | PASS (`+0.20%`) |
| `spb40` (`rb8192, c=2`) | `40/40 (113.25, trunc=0)` | **`39/40 (113.70, trunc=0)`** | PASS (`+0.40%`) |
| `Qualify10 @ 1024` | `8/10 (191.58)` | **`8/10 (191.86)`** (`t09 PASS @ 4096`) | PASS (`+0.15%`) |
| `test-backend-ops -b Vulkan1` | `28,574/28,574` | **`28,574/28,574` (`3/3`, `0` fail)** | PASS (`21/21` kill switches) |
| Gate 1 max required VRAM | `31,720.2 MiB / 0.0 swap` | **`31,275.7 MiB / 0.0 swap`** | PASS (`-444.5 MiB`, `< 32,300`) |
| Gate 4 60-min soak | `2,749 req, 0 err, -0.216%` | **`2,760 req, 0 err, -0.092%, 31,645.3 MiB, 0.0 swap`** | PASS |

### Live Promotion Smoke Tests (`http://<DISIRI_HOST>:8000`, 2026-12-23)
- `config.yaml` backed up to `/home/<user>/.config/llama-swap/config.yaml.bak-pre-opt13-rc1` (exact 6-line alias/binary diff; `qwen4-*` untouched; permissions `0600`).
- **`mistral5-nano-coder` (`BF16NoIQ1S 2x64K`):** binary verified (`opt13-rc1/bin/llama-server`, `3c756a2a3`), first post-warmup greedy `127.48 t/s` (`draft_acc 152/207`), warm sampled (`t=0.6`) **`184.78 t/s`** (`draft_acc 148/215`), `enable_thinking=false` → `has_reasoning=False, content="4", finish_reason="stop"`, live VRAM **`31,371.0 MiB`**, `swap_delta = 0.0 MiB`.
- **`mistral5-nano-256k` (`stock 1x256K`):** binary verified (`opt13-rc1/bin/llama-server`), first/warm greedy `104.29` / **`204.83 t/s`** (`draft_acc 152/208`), live VRAM **`29,881.0 MiB`**, `swap_delta = 0.0 MiB`.
- Post-smoke restart: `fleet-inference.service` `active`, `card1` idle VRAM **`57.1 MiB`**, `0 MiB` swap used.

### Steady-State Top Ops (`runs/phase14/profiles/post_opt13_steady_profile.json`)
- **`d2_greedy` `target_verify(n=3)` (`n=51`, `14,696.04 us`):**
  - `MMID_IQ_W32_RELU_SQR`: **`2,891.67 us`** (`19.68%`, `28×` — **Track 15B-3**)
  - `MOE_DOWN_SUM`: **`2,675.63 us`** (`18.21%`, `28×` — **Track 15B-3**, `iq2_s` `94.50 us` med vs `35.99 us` on `d0`)
  - `MUL_MAT_VEC`: `2,640.19 us` (`17.97%` — incl. `q5_K 3072×4096` `897.5`, `q6_K 3072×1536` `522.1`, `f32 512×3072` `379.6`, **`q8_0 768×3072` `238.6`** — **Track 15B-2**)
  - `MUL_MAT_VEC_TRIPLE`: `2,039.75 us` (`13.88%`, `32×`)
  - `MUL_MAT+SCALE+TANH+SCALE+RELU+SQR`: `857.66 us` (`5.84%`, `32×`)
  - `GDN_PAD_FUSED`: `536.72 us` (`3.65%`, `32×`)
  - `MUL_MAT+SILU` (`q6_K 1536×3072`): `513.16 us` (`3.49%`, `31.4×`)
  - `MUL_MAT+ADD` (`q8_0 3072×768`): **`406.26 us`** (`2.76%`, `28×`, `med 14.51 us` = `173 GB/s` — **Track 15B-2**)
  - `LMHEAD_SCREEN_ARGMAX`: `387.72 us` (`2.64%`, `1×`)
  - `RMS_NORM+SCALE`: `310.23 us` (`2.11%`, `64×`)
  - `TOPK_MOE_SIGMOID_NORM_BIAS`: `268.72 us` (`1.83%`, `28×`)
  - `GDN_WAB_FUSED`: `179.61 us` (`1.22%`, `32×`)
- **`d0_greedy` (`n=140`, `10,158.00 us`) — `n=1` anomaly targets (Track 15B-1):**
  - `GDP_QKV_CONV_SILU`: **`190.81 us`** (`med 6.01 us × 32`) vs `78.68 us` on `d2_greedy`!
  - `GDN_POST_EPILOGUE`: **`182.52 us`** (`med 5.72 us × 32`) vs `60.46 us` on `d2_greedy`!
- **`draft_step` (`n=159`, `428.16 us`):**
  - `LMHEAD_SCREEN_TOPK`: `151.40 us` (`35.36%`, `0.50×`)
  - `MUL_MAT_VEC` (`q8_0` dense): **`103.23 us`** (`24.11%` — benefits from **Track 15B-2**)
  - `MUL_MAT_ID` (`mxfp4` up+down): `50.28 us` (`11.74%`)
  - `RMS_NORM+MUL`: `28.39 us` (`6.63%`)

---

## 2. Hard Invariants
1. **Never modify** `builds/mistral5-nano-opt{5..13}-rc1/`, `llama.cpp` branches `mistral5-nano-opt{10,11,12,13}`, baseline GGUFs (`ud-iq2-xxs/`, `mxfp4/`, `qwen4-35b-a3b/`, `BF16NoIQ1S`, `MXFP4Edge6`), `fleet-inference.service`, `/home/<user>/.config/llama-swap/config.yaml`, `config.yaml.bak-pre-opt{5,6,7,9,10,11,12,13}-rc1`, `runs/phase0..14/`, `runs/rebase_3d945ca5d/`, `harness/phase1_hard_quality_gate.py`, or OS drivers. Any new GGUF or MTP draft file must be strictly additive.
2. **Never push** to external upstream `llama.cpp` remotes. **NEVER open a GitHub PR or Draft PR.**
3. **Live worker hygiene:** Unload/stop live GPU workers (`systemctl --user restart fleet-inference.service` if `/unload` returns 405) before `:18080` / TBO runs (`card1` VRAM `< 500 MiB`). Pass `--device Vulkan1`. Always run `export PATH="$PWD/.venv/bin:$PATH"` before `cmake --build build-vk`.
4. **Budgets & hygiene:** Peak VRAM `< 32,300 MiB`, swap delta `0.0 MiB`, zero bulky `.log` files in git, never print or commit `llama-swap` API keys. Every kept kernel optimization requires its own `GGML_VK_DISABLE_*=1` kill switch, TBO ON/OFF pass, **`5/5` bit-exact greedy parity** (preserving Wave64 exactness per `13C-3`), and warm ABBA win on both `stock` & `BF16NoIQ1S`.
5. **Do NOT retry** anything in `state_phase15.json`'s `do_not_retry` list (now includes Phase 14's 5 closed tracks: `14A-2`, `14B-1`, `14B-2`, `14C-1`, and `14C-2` without multi-shape graph caching).
