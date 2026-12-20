# Phase 5 Report — `mistral5-nano-opt4-rc1`

**Target Host:** `DISIRI` (`AMD Radeon AI PRO R9700`, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6)  
**Outer Repo:** `/home/<user>/Projects/mistral5-nano-r9700-opt` (tag `mistral5-nano-opt4-rc1`)  
**`llama.cpp` Branch:** `mistral5-nano-opt4` @ `88eab3060` (**30 patches** off `a5377922fc65d365f423e58a6999dbbfddbda2bd`)  
**Patch Replay Verification:** `30/30` patches replay cleanly via `git am` with exact tree SHA `c6b1deced73f91aec87151ec78b2759709ade629` (`runs/phase5/track5e/patch_replay_verify.json`)  
**Promoted `2×64K` Model:** `/home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4Edge6.gguf` (`27.946 GiB`)  
**Long-Context (`1×256K`) Model:** `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`24.922 GiB`, untouched)  
**External MTP (Read-Only):** `/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.3 GiB`)  
**Draft Vocab Map:** `profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin`

---

## 1. Headline Comparison: Phase 4 (`opt2-rc1`) vs Phase 5 (`opt4-rc1`)

| Metric | Phase 4 `opt2-rc1` (stock) | Phase 5 `opt4-rc1` (stock) | Phase 5 `opt4-rc1` (**`MXFP4Edge6`**) | Key Delta |
|---|---:|---:|---:|---|
| **`llama-bench` `pp1024` / `pp2048`** (`d=0`, `-b 1024`) | `~2,290 pp` | **`2,482.29 / 2,487.83 pp`** | **`2,478.73 / 2,491.38 pp`** | **`+8.6%` pp** (smashes `>=2,400`) |
| **`llama-bench` `tg128`** (`d=0`) | `~113.5 t/s` | **`117.04 t/s`** | **`116.02 t/s`** | **`+3.1%` / `+2.2%`** |
| **`llama-bench` `d=8192` `pp1024` / `pp2048` / `tg128`** | — | `2,321.33 / 2,285.28 / 112.00` | **`2,332.63 / 2,297.65`** `/ 111.39` | Edge6 faster at 8K pp |
| **`canon5` warm MTP** (`dmax=2`, `-np 1`) | `150.51 t/s` | **`155.56–156.08 t/s`** | `150.81 t/s` | **`+3.7%` stock** / `+0.2%` Edge6 |
| **`Qualify10`** (`rb8192`, `temp=0`) | `9/10 @ 164.11` | — | **`9/10 @ 159.22 t/s`** | Holds `9/10` |
| **`qwen4_qualify10`** | `10/10 @ 155.58` (`24.85 s`) | **`10/10 @ 156.85` (`23.37 s`)** | **`10/10 @ 156.32` (`23.66 s`)** | **`-1.2 to -1.5 s` wall** |
| **`Step 1B 16K`** (`rb8192`, `temp=0`, `seed=42`) | `17/20 @ 150.61` (`0` trunc) | — | **`18/20 @ 151.09` (`0` trunc)** | **`+1` pass (`90%`)**, `+0.48 t/s` |
| **`spb40`** (`rb8192`, `conc=2`, `temp=0.6`) | `40/40` (`192.83 s`, `0` trunc) | — | **`40/40`** (`200.85 s`, `0` trunc) | Holds **`40/40`** |
| **Held-out PPL** (`25×512` coding+doc) | `3.0497 +/- 0.0825` | `3.0497 +/- 0.0825` | **`3.0158 +/- 0.0815`** | **`-0.0339` (`-1.11%`)** |
| **`2×64K` `idle_32k` `pp` / `tg` / `p99`** | `1,893.6 / 94.15 / 64.6 ms` | **`1,999.7 / 129.62 / 17.95 ms`** | **`2,021.1 / 135.81 / 16.80 ms`** | **`+6.7% pp, +44% tg, -74% p99`** |
| **`2×64K` `conc_16k` / `conc_32k` ITL p99** | `215.9 / 216.6 ms` (`30` stalls) | **`175.2 / 175.3 ms`** | **`173.0 / 172.0 ms`** | **`-43 ms` p99** (`0` stalls `>200ms` at 32k) |
| **`2×64K` `dual_32k` wall** | `32.515 s` | **`28.722 s`** | **`28.884 s`** | **`-11.2%` to `-11.7%`** |
| **`code_edit_spec`** (`lookup_max=22`, `nothink`) | `216.5 t/s` (`5/6` empty) | **`319.16 t/s`** (`6/6` non-empty) | **`297.62 t/s`** (`6/6` non-empty) | **`+37%` to `+47%`**, `6/6` valid |
| **`hermes_cache` `cold_5.6k` / `warm` / `sys_mut`** | `4,476 / 118.5 / 336.8 ms` | **`3,576.2 / 105.2 / 296.1 ms`** | **`3,526.5 / 102.6 / 293.5 ms`** | **`-21.2%` cold** (`aux` PASS `15,127`) |
| **Peak VRAM (`2×64K -b 1024`) / Swap Δ** | `28,793.8 MiB` / `0.0 MiB` | **`28,701.2–28,899.8 MiB`** / `0.0` | **`31,798.1–31,983.6 MiB`** / `0.0` | Under `32,300 MiB`, **`0.0` swap** |
| **Gate 4 60-min Soak** | — | — | **`2,440` req, `0` err, `+0.143%` drift** | **`31,827.5 MiB` flat, `0.0` swap** |

---

## 2. Track-by-Track Summary

### Track 5A — Quick Serving Wins (3 commits kept)
- **`0025` (`b0ac7bedb`, `5A-1`):** Busy-aware prefill ITL cap rounding changed `256 → 128` tokens (`--prefill-itl-min-chunk 128`) and EWMA update floors lowered (`64`/`128`). Concurrent 32K ITL p99 dropped `216.6 → 175.3–177.1 ms` (`0` stalls `> 200ms`); `dual_32k 32.515 → 30.470 s`.
- **`0026` (`7fff4726b`, `5A-2`):** Widened `--spec-mtp-lookup-max` from `3..15 → 3..24`. `code_edit_spec` `edit_mean` jumped `268.46 → 301.12–311.25 t/s` (`+12–16%`, `5/6` SHA-256 bit-exact; all 5 edit cases exact).
- **`0027` (`8de416dee`, `5A-3`):** When `enable_thinking: false`, server falls back `reasoning_effort` to lowest supported level (`"low"` on NemoChonk) and defaults `reasoning_budget = 0` without modifying the GGUF. All `6/6` `code_edit_spec` cases non-empty, `4/4` `concurrent_itl` needles PASS, `hermes` Scenario B thinking still works (`has_reasoning: true` on all 3 turns).

### Track 5B — Prefill Kernels (1 commit kept, 3 reverted)
- **`0028` (`7c612d62e`, `5B-2`, KEPT):** Enabled `GGML_OP_SCALE` as a Vulkan codegen epilogue anchor (`GGML_VK_DISABLE_SCALE_EPILOGUE=1`), fusing NemoChonk's `60×` `SCALE(1/limit)+TANH+SCALE(limit)+RELU+SQR` (`35.64 → 16.73 ms`, **`-18.91 ms`/1024-tok ubatch**). `SCALE 15/15 PASS`, `5/5` bit-exact greedy parity, warm ABBA `pp1024 +4.1%`, `pp2048 +4.0%`, `0` decode regression.
- **Reverted (Do NOT retry):**
  - `5B-1` (`mul_mmq_cm1` INT8 WMMA for `IQ2_*`/`IQ1_S`): only `+0.43%/+0.50%` net pp with `0/5` parity drift (FP16 → INT8 `Q8_1`).
  - `5B-3a` (`concat_i128` `uvec4`): neutral (`CONCAT` is pure HBM bandwidth bound at ~640 GB/s).
  - `5B-3b` (branchless `packed16` `IQ2_*` in `mul_mm_funcs.glsl`): regressed `-1.5%` from VGPR pressure in `mul_mm.comp`.

### Track 5C — Decode Glue & Prefill QKV Fusion (2 commits kept, `5C-2` audit-only, `5C-4` evaluated)
- **`0029` (`8e3fa5737`, `5C-1`, KEPT):** Fused `HC_WRITE_MIX` → 1 or 2 `HC_READ_RMS_NORM` ops using 36 KiB LDS staging (`sh_ns[3072*3]`) + `memoryBarrierBuffer(); barrier();` + overlap checks (`GGML_VK_DISABLE_HC_CHAIN=1`). **`72/72`** decode chains fused (`28× READ2` + `44× READ1`, `~201 us/tok` vs `612 us/tok` = **3× faster**), `53/72` prefill chains fused. Warm ABBA: **`tg128 +2.08%`**, **`canon5 +1.84%`**, `pp1024 +0.45%`, `pp2048 +0.25%`. PPL check: `UNFUSED 2.6079`, `OFF 2.6032`, `ON 2.6080` (`Δ=+0.0001`). `qwen4_qualify10`: `10/10 @ 156.63 t/s`.
- **`5C-2` (`5c2_audit.json`, audit-only):** Steady-state `p=2` MTP verify runs `CPY 128× = 419.24 us` and `GET_ROWS 97× = 428.96 us` — all non-empty copies owned by `build_rs`/`build_conv_state_store` (`cache_s_l*` 768 KiB, `cache_r_l*` 200 KiB) for MTP rollback and multi-slot isolation; unsafe to skip/alias.
- **`0030` (`88eab3060`, `5C-3`, KEPT):** Prefill-only `FUSED_QKV_CONCAT` (`x->ne[1] >= 128`, `VK_MUL_MAT_MAT`, `GGML_VK_DISABLE_FUSED_QKV=1`) writes `wq`/`wk`/`wv` directly into strided slices of the final concat buffer, eliminating `64` of `96` `CONCAT` dispatches (`96 → 32`) without colliding with decode `GDP_QKV_CONV_SILU`. Op tests: `CONCAT 269/269`, `MUL_MAT 3561/3561`. Warm ABBA: **`pp1024 +3.05%`**, **`pp2048 +3.02%`**, **`pp128 +1.56%`**, `tg128 -0.10%`, `canon5 -0.08%`, **`5/5` bit-exact parity**, `PPL 2.6080 vs 2.6080`.
- **`5C-4a` (`5c4_dvm3_abba.json`):** Coding-calibrated `profiles/draft_vocab_nemochonk_dvm3_coding.bin` scored `canon5 156.21 (+0.08%)` / `q10 10/10 @ 157.26 (+0.12%)` vs default `156.08` / `157.07`. Below `+0.3%` threshold; kept `draft_vocab_nemochonk_dvm3_32k_64k_128k.bin` as default.
- **`5C-4b` (`5c4_mtp_quant.json`):** `Q4_K_M` requant of MTP copy saved only `111.67 MiB` (`3,348.62 → 3,236.95 MiB`) because it expanded `mxfp4` experts (`816 → 1260/864 MiB`), offsetting `-570 MiB` on `q8_0` `output`/`token_embd`. Deleted test file; noted future option to keep `ffn_*_exps=mxfp4` while quantizing `output`/`token_embd` to `q5_K`/`q4_K` for `~600–750 MiB` extra VRAM headroom.

### Track 5D — Selective Higher-Bit Quant (`MXFP4Edge6` Promoted!)
- Computed 64-chunk `MXFP4` `imatrix` (`nemochonk_mxfp4_imatrix.gguf`, `542 MiB`, `4m31s`, `31,149 MiB` VRAM, `0 MiB` swap delta, `85–96%` expert coverage).
- **Double-quant lesson (rejected):** `BF16 → MXFP4 → IQ2_S/IQ2_XS` (`candA NoIQ1S` `27.36 GiB`, `candB DownPlus` `27.59 GiB`) regressed held-out PPL (`3.0497 → 3.2788 / 3.3033`) despite lifting `canon5` (`157.62 / 160.00 t/s`). Both deleted.
- **Direct raw `MXFP4` edge grafting (PROMOTED):** Zero double-quantization, zero imatrix noise — replaced edge `IQ1_S` `ffn_down_exps` directly with raw `MXFP4` (`816 MiB` each):
  - `MXFP4Edge5` (`3, 4, 7, 36, 37`, `27.442 GiB`): PPL **`3.0301` (`-0.64%`)**, `canon5 151.24 t/s`. Removed after `MXFP4Edge6` won.
  - **`MXFP4Edge6` (`3, 4, 7, 34, 36, 37`, `27.946 GiB`):** PPL **`3.0158` (`-1.11%`)**, `canon5 150.81 t/s`, **`Step 1B 16K 18/20` (`6/6` med, `4/6` hard, `8/8` hefix, `0` trunc, `151.09 t/s`)**, **`spb40 40/40`**, **`qwen4_qualify10 10/10 @ 156.32`**, **`Qualify10 9/10 @ 159.22`**, **`2×64K -b 1024` `31,798.1–31,983.6 MiB` peak VRAM / `0.0 MiB` swap**.

### Track 5E — Certification Gates (`opt4-rc1`)
- **Gate 1 (`runs/phase5/track5e/gate1_vram.json`):**
  - Stock `UD-IQ2_XXS`: `1×64K 27,918.3 MiB`, `2×64K -b 1024 28,701.2 MiB`, `1×256K 29,754.3 MiB` (all `0.0` swap, PASS).
  - `MXFP4Edge6`: `1×64K 31,014.8 MiB`, `2×64K -b 1024 31,798.1 MiB` (`502 MiB` free, `0.0` swap, PASS); `1×256K` peaked `32,406.2 MiB` (use stock `UD-IQ2_XXS` for `1×256K`).
- **Gate 2 (`runs/phase5/track5e/gate2_ops_parity.json`):** Full `test-backend-ops -b Vulkan1`: **`28,238/28,239 PASS`** (only the known upstream `MUL_MAT_ID_SHARED(q4_K,n=1,skip=0,bf16)` flake).
- **Gate 3 (`runs/phase5/track5e/gate3_*.json`):** Full `llama-bench -r 5` (`d=0` & `d=8192`), `concurrent_itl`, `code_edit_spec`, `hermes_cache`, `qwen4_qualify10`, `Qualify10` — all PASS (table above).
- **Gate 4 (`runs/phase5/track5e/gate4_soak_60m.json`):** 60-min (`3,605.3 s`) guarded soak on `MXFP4Edge6` `2×64K -b 1024`: **`2,440` requests**, **`0` errors**, **`31,827.5 MiB` flat peak VRAM**, **`1.79 GiB` RSS**, **`0.0 MiB` swap delta**, **`57.1 MiB` idle after**, **`+0.143%` throughput drift** (`probe_mergesort` `167.32 → 167.56 t/s`; `code_lookup` `152.47 t/s`; `json_structured` `185.06 t/s`), `max_hwmon`: `edge 64°C / junction 87°C / mem 84°C / PPT 301 W`.

---

## 3. Proposed (UNAPPLIED) `llama-swap` Config Diff

```yaml
# PROPOSED ONLY — NOT APPLIED to /home/<user>/.config/llama-swap/config.yaml
  mistral5-nano-coder:
    ttl: 600
    aliases:
      - mistral5_nano_opt4_2x64k
      - deep-coder
    env:
      - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin
      - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
    cmd: >-
      /home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin/llama-server
      -m /home/<user>/Models/mistral5-nano/custom-ud-iq2-plus/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS-MXFP4Edge6.gguf
      --alias mistral5-nano-coder --device Vulkan1 --split-mode none -ngl 999 --fit off
      -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified
      --load-mode none --jinja -fa on -b 1024 -ub 1024
      --no-context-shift --cache-reuse 0 --slot-prompt-similarity 0.50
      -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999
      --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0
      --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 22
      --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2
      --spec-draft-batch-slots 1 --spec-draft-batch-n 2
      --prefill-itl-target-ms 100 --prefill-itl-min-chunk 128
      --backend-sampling
      --reasoning-budget 8192 --reasoning-budget-message "\nThinking budget reached. Provide the final answer now.\n"
      --host 127.0.0.1 --port ${PORT}

  # Optional 1x256K ultra-long context profile (uses stock UD-IQ2_XXS: 29,754 MiB peak, 0.0 MiB swap)
  mistral5-nano-256k:
    ttl: 600
    env:
      - LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin
      - LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin
    cmd: >-
      /home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin/llama-server
      -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
      --alias mistral5-nano-256k --device Vulkan1 --split-mode none -ngl 999 --fit off
      -c 262144 -np 1 -ctk q8_0 -ctv q8_0
      --load-mode none --jinja -fa on -b 1024 -ub 1024
      --no-context-shift --cache-reuse 0
      -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999
      --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0
      --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 22
      --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2
      --prefill-itl-target-ms 100 --prefill-itl-min-chunk 128
      --backend-sampling
      --reasoning-budget 8192 --reasoning-budget-message "\nThinking budget reached. Provide the final answer now.\n"
      --host 127.0.0.1 --port ${PORT}
```

## 4. Invariants & Hard Constraints Verified
- Zero modifications to existing GGUFs (`ud-iq2-xxs/`, `mxfp4/`, `qwen4-35b-a3b/`), `fleet-inference.service`, `~/.config/llama-swap/config.yaml`, `runs/phase0..4/`, `harness/phase1_hard_quality_gate.py`, or OS drivers.
- Zero pushes to upstream `llama.cpp` remotes; zero GitHub PRs or Draft PRs opened.
- No `bin_base/`, GGUFs, or bulky `.log` files committed.
