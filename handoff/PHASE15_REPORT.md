# Phase 15 Certification Report — `mistral5-nano-opt14-rc1`

**Date:** 2026-12-23  
**Target host:** DISIRI (`AMD Radeon AI PRO R9700`, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6)  
**`llama.cpp` branch / commit:** `mistral5-nano-opt14` @ `3ef90f100438eb9efdcc739539445a50cf5f6b24` (61 patches off `cbe12fcef`, exact tree SHA `799fc9c1a70ed6bc967689e49bf069d13ed705ab`)  
**Previous release (live, untouched):** `mistral5-nano-opt13-rc1` (`3c756a2a3`, 60 patches)  
**Frozen staged binaries:** `builds/mistral5-nano-opt14-rc1/bin/` (`135` files, `version: 1.2.0-dev (build 168, commit 3ef90f100)`)  
**Live config modified:** `false` (**PROPOSED, UNAPPLIED** `config.yaml` diff below)  
**External `llama.cpp` pushes / PRs:** `0 / 0`

---

## 1. Track 15A — Unsloth Quant, MTP Draft Head, & Vision `mmproj` Audit

### 15A-1 — `mtp-Q8_0.gguf` vs `mtp-MXFP4.gguf` & `mtp-BF16.gguf` Ceiling
- **`mtp-Q8_0.gguf`** (`3,530,492,736` B, SHA prefix `634a6f417421`): header + raw SHA-256 diff (`runs/phase15/track15a/15a1_mtp_header_diff.json`) proved **28/29 tensors are byte-for-byte SHA-256 identical** to our local `mtp-MXFP4.gguf`. Only `blk.40.indexer.proj.weight` (`[3072, 4, 1, 1]`) differs (`BF16` 24 KB vs `F32` 49 KB).
- **Warm ABBA (`15a1_mtp_q8_abba.json`):** exact identical `acc_n/draft_n` on all 4 cells (`stock_d2_greedy` `733/1138`, `stock_d2_sampled` `702/1187`, `bf16_d2_greedy` `739/1117`, `bf16_d2_sampled` `742/1175`), `±0.1%` noise-floor `t/s`, `0.0` swap. **Rejected & deleted; keep `mtp-MXFP4.gguf`.**
- **`mtp-BF16.gguf` ceiling (`15a1_mtp_bf16_ceiling.json`, `stock UD-IQ2_XXS`, `1×16K`):** greedy `acc` flat `0.6441` (`733/1138`, `175.88 → 172.49 t/s`, `-1.9%`), sampled `acc` `0.5914 → 0.6020` (`+0.0106`, `702/1187 → 708/1176`, `168.49 → 167.91 t/s`, `-0.3%`), `4/5` greedy parity, `0.0` swap. **Deleted after logging.**

### 15A-2 — Selective `UD-IQ3_XXS` HTTP `Range` MoE Grafts on `BF16NoIQ1S`
Remote HTTP `Range` header inspection (`15a2_remote_tensor_audit.json`) found `54` MoE diffs and `307` non-MoE diffs vs `BF16NoIQ1S`. Three additive candidates avoiding `7A-2` (`blk.{8,9}`) were built from fetched slices and screened (`15a2_graft_eval.json`; anchor `BF16NoIQ1S`: PPL `7.3552 ± 0.2383`, `g_acc 0.6637`, `s_acc 0.6315`, `g_tps 170.23`, `s_tps 164.08`, `vram 31,250.4 MiB`):

| Candidate | Delta MiB | PPL (`Δ`) | Greedy `acc` (`Δ`) | Greedy `t/s` (`Δ%`) | Sampled `acc` (`Δ`) | Sampled `t/s` (`Δ%`) | Peak VRAM | Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cand_d1_down101213_iq3s` | `+792` | `7.2249 (-0.1303)` | `0.6299 (-0.0338)` | `172.17 (+1.14%)` | `0.6106 (-0.0209)` | `161.07 (-1.83%)` | `32,056.3` | **FAIL** |
| `cand_d2_down_mid_iq3xxs` | `+744` | `7.2823 (-0.0729)` | `0.6423 (-0.0214)` | `171.60 (+0.80%)` | `0.5784 (-0.0531)` | `154.02 (-6.13%)` | `31,999.7` | **FAIL** |
| `cand_u1_up_early_iq3xxs` | `+720` | `7.2178 (-0.1374)` | `0.6221 (-0.0416)` | `170.29 (+0.04%)` | `0.6071 (-0.0244)` | `161.69 (-1.46%)` | `31,977.9` | **FAIL** |

All 3 improved WikiText PPL materially (`-0.0729` to `-0.1374`) yet dropped MTP draft acceptance against the fixed `mtp-MXFP4.gguf` head (confirming Phase 14B's finding that modifying `BF16NoIQ1S` breaks MTP calibration unless the draft head is re-matched). All 3 temp GGUFs and `phase15_slices/` were deleted; **keep `BF16NoIQ1S`.**

### 15A-3 — Multimodal Vision `mmproj-F16.gguf` (`3,339,516,384` B, SHA prefix `35d858593cc3`)
Tested pairing `stock UD-IQ2_XXS` + `mmproj-F16.gguf` at `1×64K` (`15a3_vision_mmproj_audit.json`):
- **Without MTP (`1×64K`):** PASS — `"The left half is red, and the right half is blue."`, `peak_vram_mib = 30,144.0`, `swap_delta = 0.0`, `prompt_ms = 801.7`, `30.85 t/s` (**~2.16 GiB headroom**). Recommended for optional vision alias.
- **With MTP (`1×64K`):** PASS — same correct answer, `peak_vram_mib = 32,274.5`, `swap_delta = 0.0` (only `25.5 MiB` headroom — too tight for production).

---

## 2. Track 15B — Bit-Exact Vulkan Decode & Verify Kernels

### 15B-1 — `d0` `n=1` `GDN_POST_EPILOGUE` + `GDP_QKV_CONV_SILU` Anomaly (CLOSED — Diagnosed)
`runs/phase15/track15b/15b1_diag.json` proved the `5.61 / 5.93 us` `d0_serial` timings were a `GGML_VK_PERF_LOGGER=1` serial barrier/power-state floor artifact: every tiny op on `d0_serial` clustered at `~5.6–5.9 us` (`RMS_NORM+SCALE` `5.74`, `MUL+ADD` `5.77`), unaffected by `GGML_VK_DISABLE_FINE_SYNC=1`. Meanwhile `d0_nolog` ran at `122.48 t/s` (`8.16 ms/tok` vs `10.17 ms` logged), and `d0_conc` collapsed the full 16-op GDN block to `29.60 us` (vs `42.41 us` on `d2_conc`). Zero dead code added.

### 15B-2 — `q8_0` Small-`m`/`k` Decode & Verify Matvecs (CLOSED — Documented)
Four targeted variants were tested (`runs/phase15/track15b/15b2_summary.json`; baseline `opt13`: `3072×768` `409.64 us`, `768×3072` `236.01 us`, `tv_tot` `14,826.8 us`):
- `15B-2A` (`MMVQ_USE_HOIST=1` in `mul_mat_vecq.comp`): slightly regressed `768×3072` (`8.43 → 8.77 us/c`). Reverted.
- `15B-2B` (`Q8_0` F32 `mul_mat_vec.comp` for `n <= 4` on AMD): dropped `3072×768` `409.64 → 352.80 us` (`-56.84 us`, `-13.9%`) and `tv_tot` `14,826.8 → 14,654.4 us` (`-172.4 us` incl. skipped `quantize_q8_1`), **but failed greedy parity (`0/5`, `acc 0.6616 → 0.6370`)**. Reverted.
- `15B-2C` (Wave64 4 rows/WG `mul_mat_vec_q8_0_latent_q8_1.comp`): `407.79 us` ON vs `401.33 us` OFF (`+6.5 us`). Reverted.
- `15B-2D` (Wave32 32-lane `K=768` 0%-idle shader): `404.84 us` ON vs `411.87 us` OFF (`-7.0 us`, below `>= 30 us` keep threshold). Reverted.

### 15B-3 — `MOE_DOWN_SUM` `tok`-First Dispatch Reordering (**COMMITTED `3ef90f100`**)
- **Change:** In `ggml_vk_moe_down_sum` (`ggml-vulkan.cpp`) and `mul_mat_vec_moe.comp`, for `n_tok > 1` remap workgroup dispatch from `{ M/ROWS, n_tok, 1 }` to `{ n_tok, M/ROWS, 1 }` (signaled cleanly via high bit of `p.scale_row`) so verify tokens `0..n_tok-1` execute the same row-block concurrently for L2/Infinity-Cache reuse across repeated experts. **100% identical arithmetic.**
- **Kill switch (22nd):** `GGML_VK_DISABLE_MOE_N3_SCHED_OPT=1`.
- **Repeatable quickprof wins:** `MOE_DOWN_SUM` improved in 4/4 independent runs (`-26.8`, `-53.1`, `-26.1`, and `-15.7 us/step`; `iq2_s` `95.12 → 94.03 / 93.57 us/c`).
- **Rejected sub-experiments (reverted):** `15B-3B` (direct `iq_grid` without LDS shmem: `+210 us` `iq2_xxs`, `+110 us` `iq2_xs`), `15B-3C` (`iq2_xxs` `opt_nsg=2`: `104.5 → 105.6 us/c`), `15B-3D` (row-tiled `tile=8` `MMID_IQ_W32`: net `+9.1 us`).
- **Verification (`15b3_verify.json`):** `TBO MUL_MAT_ID` `1780/1780` PASS ON and OFF; `5/5` parity on all 4 cells (`stock_d2_greedy` `-0.19%`, `stock_d2_sampled` `+0.24%`, `bf16_d2_greedy` `+0.02%`, `bf16_d2_sampled` `+0.40%`).

---

## 3. Track 15C — Conditional & Upstream Audit
- **15C-1:** Skipped cleanly (`15c1_status.json`: Track 15A did not push `canon5` greedy `acc >= 0.70`).
- **15C-2:** Read-only `git fetch origin` (`15c2_upstream_delta.json`): `origin/master` @ `868803eb5` (27 commits ahead of `cbe12fcef`, 23 ahead of `b580dc116`). `#35176` has not landed; `50f577f42` is RDNA3-only (`num_cols==1 && m>=4096 && k>=8192`). Kept `cbe12fcef`.

---

## 4. Track 15D — Certification Gates 1–4 (`opt13-rc1` → `opt14-rc1`)

| Benchmark | `opt13-rc1` (Phase 14) | `opt14-rc1` (Phase 15) | Delta / Status |
| :--- | :---: | :---: | :---: |
| `d0_greedy` steady step | `10,158.0 us` | **`10,111.9 us`** | `-0.45%` |
| `d2_greedy` `target_verify(n=3)` | `14,696.04 us` | **`14,677.83 us`** | `-18.21 us` (`MOE_DOWN_SUM` `2,675.6 → 2,667.0 us`) |
| `d2_sampled` `target_verify(n=3)` | `15,104.39 us` | **`15,126.09 us`** | Neutral (`MOE_DOWN_SUM` `2,670.2 → 2,659.3 us`) |
| `llama-bench` `d0` `pp1124 / tg128` (stock) | `3,049.35 / 125.49` | **`3,062.77 / 125.76`** | **`+0.44% / +0.22%`** |
| `llama-bench` `d0` `pp1124 / tg128` (`BF16NoIQ1S`) | `2,985.64 / 124.71` | **`2,987.94 / 124.70`** | `+0.08% / -0.01%` |
| `llama-bench` `d8192` `pp1124 / tg128` (stock) | `2,776.10 / 120.34` | **`2,781.19 / 120.02`** | `+0.18% / -0.27%` |
| `llama-bench` `d8192` `pp1124 / tg128` (`BF16NoIQ1S`) | `2,728.44 / 117.93` | **`2,730.96 / 119.23`** | **`+0.09% / +1.10%`** |
| `canon5 d2` greedy (stock / `BF16NoIQ1S`) | `187.83 / 193.75 t/s` | **`188.15 / 194.32 t/s`** (`acc 0.6590 / 0.6782`) | **`+0.17% / +0.29%`** |
| `canon5` sampled `d2` (stock / `BF16NoIQ1S`) | `175.75 / 180.76 t/s` | **`175.38 / 181.20 t/s`** (`acc 0.6217 / 0.6432`) | `-0.21% / +0.24%` |
| Gate 2b warm ABBA vs `opt13-rc1` (8 cells) | — | **`stock_d2_g +0.40%`, `bf16_d2_g +0.14%`** (`-0.40%..+0.40%`) | **`8/8` (`5/5` bit-exact, `0.0` swap)** |
| `code_edit_spec` (stock / `BF16NoIQ1S`) | `422.76 / 371.16 t/s` | **`421.06 / 370.72 t/s`** | **`12/12` SHA-256 bit-exact vs P14** |
| `stock_q10` / `qwen4_q10` | `10/10 (191.30)` / `10/10 (193.67)` | **`10/10 (191.02)` / `10/10 (193.96)`** | PASS (`186.60 / 188.50` agg) |
| `Step 1B 16K` | `20/20 (181.92, trunc=0)` | **`20/20 (182.22, trunc=0)`** | PASS (`+0.16%`) |
| `spb40` (`rb8192, c=2`) | `39/40 (113.70, trunc=0)` | **`40/40 (113.38, trunc=0)`** | **PASS (`planner 20/20, hefix 20/20`)** |
| `Qualify10 @ 1024` | `8/10 (191.86)` | **`8/10 (192.17)`** (`t09 PASS @ 4096`) | PASS (`+0.16%`) |
| `12e4ac331` thinking check | PASS | **PASS (`3/3`)** | PASS |
| `test-backend-ops -b Vulkan1` | `28,574/28,574` | **`28,574/28,574` (`3/3`, `0` fail)** | PASS (`22/22` TBO kill switches) |
| Gate 1 max required VRAM | `31,275.7 MiB` | **`31,720.2 MiB / 0.0 swap`** | PASS (`< 32,300`, idle `57.1 MiB`) |
| Gate 4 60-min soak | `2,760 req, 0 err, -0.092%` | **`2,761 req, 0 err, -0.475%, 31,671.9 MiB, 0.0 swap`** | PASS (`edge 63 / junc 86 / mem 80 / 293W`) |

*Note on Gate 2a single-shot toggles:* All 22 kill switches passed TBO (`0` failures). Two untouched single-shot `llama-bench` toggles (`fused_q8_1_toggle` on `pp1`, `mmid_w32_opt_toggle` on `pp3`) flagged False on single-shot `tps` noise despite the target op improving; re-checked with `r=5/15` (`triple_qkv` `1.954 → 1.786 ms`, `mmid_iq_w32` `2.410 → 2.363 ms`), confirming both active and working cleanly.

---

## 5. Proposed `llama-swap` `config.yaml` Diff (**UNAPPLIED**)

```diff
   mistral5-nano-coder:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt13-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt13-rc1/bin/llama-server ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin/llama-server ...
   mistral5-nano-256k:
-    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt13-rc1/bin
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin
-    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt13-rc1/bin/llama-server ...
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin/llama-server ...
+
+  # Optional multimodal vision profile (verified 15A-3: 30,144.0 MiB VRAM, 0.0 swap, ~2.16 GiB headroom):
+  mistral5-nano-vision:
+    env:
+    - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin
+    cmd: /home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt14-rc1/bin/llama-server -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --mmproj /home/<user>/Models/mistral5-nano/mmproj/mmproj-F16.gguf --alias mistral5-nano-vision --device Vulkan1 --split-mode none -ngl 999 --fit off -c 65536 -np 1 -ctk q8_0 -ctv q8_0 --load-mode none --jinja -fa on -b 1024 -ub 1024 --backend-sampling --metrics --no-webui --no-webui-mcp-proxy --host 127.0.0.1 --port ${PORT}
```

---

## 6. Next-Phase Note
Single-kernel bit-exact Vulkan optimizations on fixed `BF16NoIQ1S` + `mtp-MXFP4.gguf` are approaching diminishing returns on R9700 (`MOE_DOWN_SUM` `tok`-first gave `-15..53 us/step` and `+0.17%..+0.29%` greedy `canon5`). The largest remaining quality & speed unlock is **re-matching / training an MTP draft head against higher-precision weights (`UD-IQ3_XXS` / `MXFP4`)**, since `15A-2` proved upgrading MoE layers lowers WikiText PPL by `-0.13` to `-0.14` immediately when decoupled from fixed `mtp-MXFP4` calibration.
