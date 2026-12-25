# Phase 16 Handoff — ISTA-DASLab GSQ-RCO GGUFs & Max-Accuracy `2×64K` on DISIRI

**Target host:** DISIRI (`ssh -o BatchMode=yes disiri ...`, `<DISIRI_HOST>`, AMD Radeon AI PRO R9700, `Vulkan1`, `gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, `64 MiB` Infinity Cache; Gate 1 hard ceiling **`< 32,300 MiB`**, swap delta **`0.0 MiB`**, `card1` idle **`< 500 MiB`**; headless `amdgpu` runpm disabled via `/etc/udev/rules.d/91-disiri-r9700-no-runpm.rules`).
**Local checkout (GYLF):** `/home/<user>/workspace/mistral5-nano-opt` (remote: `anpao47/mistral5-nano-r9700-opt`, private; on DISIRI: `/home/<user>/Projects/mistral5-nano-r9700-opt`).
**Live production baseline (`llama-swap`):** **`mistral5-nano-opt14-rc1`** (`fleet-inference.service` @ `http://<DISIRI_HOST>:8000`)
- `llama.cpp` branch: `mistral5-nano-opt14` @ `3ef90f100438eb9efdcc739539445a50cf5f6b24` (**61 patches** off upstream `origin/master @ cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`, exact tree SHA `799fc9c1a70ed6bc967689e49bf069d13ed705ab`, 22 kill switches, `28,574/28,574` `test-backend-ops -b Vulkan1` PASS).
- Live endpoints:
  - `mistral5-nano-coder` (`BF16NoIQ1S`, `2×64K`, `d=2` MTP + DVM3, `176.70 / 178.54 t/s` live smoke, `194.32 / 181.20 t/s` `canon5`, `31,317.9 MiB` live / `31,720.2 MiB` Gate 1 max, `0.0 MiB` swap).
  - `mistral5-nano-256k` (`stock UD-IQ2_XXS`, `1×256K`, `d=2` MTP + DVM3, `183.98 t/s` warm greedy smoke, `29,849.4 MiB` live / `30,856.0 MiB` Gate 1 max, `0.0 MiB` swap).
  - `mistral5-nano-vision` (`stock UD-IQ2_XXS` + `mmproj-F16.gguf`, `1×64K`, no MTP, `30,144.0 MiB` VRAM, `0.0 MiB` swap).

### User Priority & Prepared Scripts
- **Primary goal:** **Maximum accuracy possible while keeping at least `2×64K`** (`-c 131072 -np 2`, `< 32,300 MiB`, `0.0 MiB` swap).
- **Deprioritized:** **Vision (`mmproj`) is very low priority** — do not spend time on `mmproj-Q8_0.gguf` (`1,742.5 MiB`) unless spare VRAM remains after everything else is optimized.
- **Pre-built scripts ready on GYLF** (sync to `disiri:/home/<user>/Projects/mistral5-nano-r9700-opt/scripts/`):
  - `scripts/phase16_gsq_rco_graft.py` — Zero-GPU HTTP-`Range` inspector, slice downloader, streaming GGUF v3 grafter, and verifier (`inspect`, `mtp-diff`, `fetch`, `graft`, `verify`; built-in recipes `iq2s_trim_r1`, `iq2s_trim_r2`, `iq2s_trim_r3`, `iq2xs_plus`, `custom`; optional `--quantize-wab-q8_0` and `--graft-q5k-lmhead`; auto-merges `llama.cpp/gguf-py` when present and falls back to an embedded `GGML_TYPE_INFO` table).
  - `scripts/phase16_d0_vram_probe.py` — Gate-1-compatible `--fit off` `d=0` (no MTP) `1×64K` / `2×64K` VRAM overhead probe at `-b/-ub 1024,512`, plus optional `--with-mtp` for exact `d2_minus_d0_delta_mib`.
  - *(Note: Neither script has been executed yet because the previous chat was pinned to the deleted `/home/<user>/Projects/mistral5-nano-opt` cwd on GYLF. DISIRI's R9700 is reported idle and ready to go.)*

---

## 1. ISTA-DASLab GSQ-RCO Release Inventory & Benchmarks

Source: `https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` (base: `mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95.2B total / 6.7B active, 40 blocks: 32 GDN + 8 sparse MQA-1, 28 MoE + 4 dense FFN + 8 no-FFN, 1,048 tensors, GGUF v3, 63 metadata entries; RCO optimizes per-tensor quant allocation directly against the native FP8+MXFP4 teacher checkpoint).

All variants keep `token_embd.weight` in **`BF16` (`1,610,612,736` B = `1,536.0 MiB`) on CPU / `0 VRAM`**.

| Variant / File | bpw | File Size (bytes) | LFS SHA-256 OID Prefix | GPU Weights (MiB) | AIME25↑ | GPQA-D↑ | LCB v6↑ | TB 2.1↑ | DeepSWE 1.1↑ | Task Avg↑ (Recovery) | Role on DISIRI |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| Base (FP8 + MXFP4) | `4.79` | — | — | `53,844` | `93.96` | `89.56` | `88.57` | `86.52` | `70.80` | `85.88` (`100.0%`) | Teacher reference |
| `GSQ-RCO-IQ3_S` | `3.25` | `~39.97 GB` | — | `36,564` | `92.71` | `89.39` | `89.14` | `87.64` | `69.91` | `85.76` (`99.9%`) | Exceeds VRAM; donor only |
| `GSQ-RCO-IQ3_XXS` | `3.00` | `~37.01 GB` | — | `33,741` | `92.08` | `90.91` | `89.90` | `86.52` | `69.03` | `85.69` (`99.8%`) | HTTP `Range` donor only |
| **`GSQ-RCO-IQ2_S`** | **`2.75`** | **`34,051,706,464`** | **`b069ce9b...`** | **`30,918`** | **`90.21`** | **`90.07`** | **`87.81`** | **`87.64`** | **`68.14`** | **`84.77` (`98.7%`)** | **QUALITY KNEE — primary `2×64K d=0` target** |
| `GSQ-RCO-IQ2_XS` | `2.50` | `31,086,095,968` | `4ad38de3...` | `28,095` | `91.67` | `90.74` | `88.00` | `77.53` | `60.18` | `81.62` (`95.0%`) | `2×64K d=2` base (`iq2xs_plus`) |
| `GSQ-RCO-IQ2_XXS` | `2.25` | `28,141,301,344` | `b989bc6f...` | `25,282` | `93.33` | `88.89` | `89.71` | `82.02` | `57.52` | `82.29` (`95.8%`) | Optional hybrid MoE donor |
| `mtp-MXFP4.gguf` | — | `3,530,486,464` | `4942af97...` | `3,367` (file) | — | — | — | — | — | — | Compare header vs local `3,530,462,432` B via `mtp-diff` |

### Exact `IQ2_XS` vs `IQ2_S` Tensor Breakdown (Verified Against `.rco-allocation.txt` & LFS Sizes)
- **Fixed in `IQ2_XS`, `IQ2_S`, and `IQ3_XXS` (`BF16=97`, `Q8_0=80`, `F32=598`):**
  - `BF16`: `32` `ssm_alpha` + `32` `ssm_beta` (`64`), `token_embd.weight` (`1`), 8 sparse-attn `attn_k`, `attn_v`, `indexer.attn_k`, `indexer.attn_q_b` (`32`).
  - `Q8_0`: `28` `ffn_latent_down` + `28` `ffn_latent_up` (`56`), `4` dense FFNs `blk.{0,1,38,39}.ffn_{up,down}` (`8`), 8 sparse-attn `attn_q` + `attn_output` (`16`).
  - `F32`: `28` `ffn_gate_inp` + `28` `exp_probs_b.bias` (`168.05 MiB`) + norms/scales.
- **Routed MoE (`56` tensors) & Dense (`excl. token_embd`, incl. `output.weight` + routers):**
  - **`IQ2_XS`**: `56` routed MoE = **`25,860.00 MiB`** (`14,088.0` up + `11,772.0` down; `blk.3/4/5` `ffn_down_exps` crushed to **`IQ1_M`**!); dense + routers + `output.weight` (`IQ3_S`, `330.0 MiB`) = **`2,231.65 MiB`**.
  - **`IQ2_S`**: `56` routed MoE = **`28,524.00 MiB`** (`15,156.0` up + `13,368.0` down; **`0` `IQ1_M` on `ffn_down_exps`**, `1` `IQ1_M` on `blk.4` up); dense + routers + `output.weight` (`IQ4_XS`, `408.0 MiB`) = **`2,395.88 MiB`**.
- **Why `IQ2_S` jumps `+10.1` TB 2.1 / `+8.0` DeepSWE 1.1 over `IQ2_XS`:** `blk.3` jumps `+2/+4` tiers (`IQ2_XXS/IQ1_M → IQ3_XXS/IQ3_XXS`), `blk.5` down jumps `IQ1_M → IQ2_XS`, `blk.12` jumps `+1/+3` tiers (`IQ2_S/IQ2_XS → IQ3_XXS/IQ3_S`), `blk.10/14/15` jump to `IQ3_XXS/IQ3_S`, and `48` dense tensors + `output.weight` move to `IQ4_XS`.

### Built-In Grafting Recipes in `scripts/phase16_gsq_rco_graft.py`
- **`iq2s_trim_r1`** (`base = IQ2_S`, **`-312.0 MiB`** → `~30,606 MiB` GPU weights): trims the **3 non-monotonic RCO anomalies** where `IQ3_XXS` allocated fewer bits than `IQ2_S`:
  - `blk.25.ffn_up_exps.weight`: `IQ3_S → IQ2_S` (`IQ2_XS` slice, `-168 MiB`)
  - `blk.36.ffn_up_exps.weight`: `IQ3_S → IQ3_XXS` (`IQ2_XS` slice, `-72 MiB`)
  - `blk.12.ffn_down_exps.weight`: `IQ3_S → IQ3_XXS` (`IQ3_XXS` slice, `-72 MiB`)
- **`iq2s_trim_r2`** (`base = IQ2_S`, **`-600.0 MiB`** → `~30,318 MiB` GPU weights): `r1` + `blk.17/23/24.ffn_up_exps.weight` `IQ3_XXS → IQ2_S` (`IQ2_XS` slices, `-96 MiB` each). Comfortable `2×64K d=0` headroom even at `-b 1024 -ub 1024`.
- **`iq2s_trim_r3`** (`base = IQ2_S`, **`-960.0 MiB`** → `~29,958 MiB` GPU weights): `r2` + `blk.19/27.ffn_up_exps.weight` (`-96 MiB` each) + `blk.37.ffn_up_exps.weight` (`-168 MiB`). Leaves room for optional `--graft-q5k-lmhead` (`+120 MiB`).
- **`iq2xs_plus`** (`base = IQ2_XS`, **`+156.0 MiB`** → `~28,251 MiB` GPU weights): Regime B `2×64K + MTP` candidate upgrading `blk.3` up/down (`+192/+252 MiB`), `blk.4` down (`+60 MiB`), and `blk.5` down (`+108 MiB`) from `IQ2_S` (eliminating `IQ1_M` cliff), offset by `blk.9` up (`-48`), `blk.13` up (`-168`), `blk.17` down (`-48`), `blk.22` up (`-96`), `blk.29` up (`-96`) from `IQ2_S`.

---

## 2. `2×64K` VRAM Fork (`d=0` No-MTP vs `d=2` MTP) & Baselines to Beat

- **MTP VRAM cost (`15A-3`, `--fit off`, `1×64K`):** **`+2,130.5 MiB`** (`~1,717 MiB` unique `blk.40` after Patch `0006` borrows target `token_embd`/`output` + `264 MiB` DVM3 `128K` head + `27 MiB` proxy + `~122 MiB` MTP KV/compute).
  - *Verification caveat:* `canon5` `1×16K` runs without `--fit off` showed a smaller `-186..-418 MiB` delta (likely `llama_params_fit` peak polling). **Always run `phase16_d0_vram_probe.py --with-mtp` first** to lock in the exact `--fit off` `2×64K` `d=0` overhead!
- **Batch scratch knob (Phase 4B):** `-b 512 -ub 512` saves **`-260.6 MiB`** vs `-b 1024 -ub 1024` (`stock 2×64K`: `28,533.2 → 28,793.8 MiB`).
- **Two regimes:**
  - **Regime A (`2×64K` `d=0`, no MTP):** Estimated non-weight overhead `~1,700–2,140 MiB` (`-b 1024`) / `~1,440–1,880 MiB` (`-b 512`), leaving **`~30,160–30,860 MiB`** for GPU weights → fits **`GSQ-RCO-IQ2_S`** (`30,918 MiB` or trimmed `r1`/`r2`/`r3`). Eliminates the `14B`/`15A-2` MTP calibration bottleneck completely (recall `15A-2` cut WikiText-2 PPL by `-0.13` to `-0.14` and was only rejected because fixed `mtp-MXFP4` acceptance dropped).
  - **Regime B (`2×64K` `d=2`, with MTP):** Non-weight overhead `~3,830–4,274 MiB` (`-b 1024`), leaving **`~28,025–28,470 MiB`** → fits `iq2xs_plus` (`28,251 MiB`) or a Hybrid `BF16NoIQ1S` fast-trunk (`2,846 MiB`) + GSQ-RCO MoE graft. Must hold `canon5 acc >= 0.67`.

### Current `BF16NoIQ1S` (`opt14-rc1`) Baselines to Beat
- **WikiText-2 PPL** (`eval_wikitext_test.txt`, `-c 512 --chunks 25`): **`7.3552 ± 0.2383`** (`15A-2` best rejected MoE graft reached `7.2178`, `-0.1374`)
- **Hard Coding / Quality:** `Step 1B 16K`: **`20/20`** (`182.22 t/s`, `trunc=0`) · `spb40` (`rb8192, c=2`): **`40/40`** (`113.38 t/s`, `trunc=0`) · `Qualify10 @ 1024`: **`8/10`** (`192.17 t/s`; `t09 PASS @ 4096`) · `stock_q10`: **`10/10`** · `qwen4_q10`: **`10/10`**
- **Speed:** `llama-bench d0_tg128`: **`124.70 t/s`** (`d8192_tg128`: `119.23`) · `canon5 d0`: **`137.09 t/s` greedy / `132.27–132.88 t/s` sampled** · `canon5 d2`: **`194.32 t/s` greedy (`acc 0.6782`) / `181.20 t/s` sampled (`acc 0.6432`)**

---

## 3. `opt14-rc1` Custom Vulkan Kernel Compatibility Matrix

| `opt14` Kernel / Patch | `GGML_TYPE` Gate | Impact on Unmodified `GSQ-RCO-IQ2_S` / `IQ2_XS` | Fix Path (If Needed) |
| :--- | :--- | :--- | :--- |
| **`LMHEAD_SCREEN_*`** (`0048/0050/0053/0059`) & **`DRAFT_PROXY_HEAD`** (`0049`) | **`Q5_K` ONLY** | **DISABLED** (`IQ2_S`: `IQ4_XS`; `IQ2_XS`: `IQ3_S`) → `~600 us/step` (`~6–8%` decode hit) | Extend shaders to `IQ4_XS`/`IQ3_S` (`0` extra weight VRAM, `~108 MiB` 1-bit shadow) — or `--graft-q5k-lmhead` (`+120 MiB`) |
| **`GDN_WAB_FUSED`** (`0055/0057/0058`) | **`Q8_0` ONLY** (`ssm_alpha`, `ssm_beta`) | **DISABLED** (32/32 GDN layers are `BF16`) → loses `-94..142 us/step` | **Instant zero-shader fix:** pass `--quantize-wab-q8_0` to `graft` (64 tiny tensors, `< 10 MiB`) |
| **`MUL_MAT_VEC_TRIPLE`** (`0040`) & **`DECODE_MULTI_PROJ`** (`0039`) | `(Q5_K, Q4_K, Q5_K)` / `(Q5_K, Q5_K)` | **DISABLED** on all 32 GDN layers (heterogeneous RCO `IQ*`) | Keep as-is on stock GSQ-RCO (or Hybrid fast-trunk in Regime B) |
| **`MMID_IQ_W32_RELU_SQR`** (`0011/0017/0046`) | **`IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S` ONLY** | Misses `IQ1_M`/`IQ3_XXS`/`IQ3_S`: `IQ2_S` misses `16/28` up (`1 IQ1_M + 11 IQ3_XXS + 4 IQ3_S`); `IQ2_XS` misses `7/28` up | Port Wave32 `IQ3_XXS`/`IQ3_S`/`IQ1_M` (`qwen4` Patch `0055` zero-LDS L1-cached `iq3s_grid` design) |
| **`MOE_DOWN_SUM` Wave32 `IQ_MOE_W32` (`0011`) & `MOE_DOWN_OPT` (`0047`)** | Wave32: `IQ1_S`, `IQ2_*`; `ROWS=4`: +`Q2_K` | `IQ2_S` misses `5/28` down (`4 IQ3_XXS + 1 IQ3_S`); `IQ2_XS` misses `3/28` (`IQ1_M`). **Phase 6D measured `IQ3_S` `rows_dot_generic` at `110.7 us` vs `68.9–72.5 us` (`-35%`)** | Port Wave32 `rows_dot` + `ROWS=4` for `IQ3_XXS`/`IQ3_S`/`IQ1_M` (zero-LDS `iq3s_grid`); verify `anpao47/llama.cpp` `bcb9f1f`/`8c582bb` (`LOAD_VEC_A=8` prefill) is in `cbe12fcef` |
| **`MMID_ACT_FUSE` (`0037`), `MMID_SMALL_N` (`0031`), `MMID_DOWN_SUM_PREFILL` (`0042`), `MOE_N3_SCHED_OPT` (`0061`), `TOPK_MOE` (`0060`), `GDN_POST_EPILOGUE`, `GDN_PAD_FUSED`, `GDN_REPLAY_STORE`, `HC_WRITE_MIX_*`, `SCALE+TANH+SCALE+RELU+SQR`** | Covers `IQ1_*`, `IQ2_*`, `IQ3_*`, `Q8_0` latents, `F32` routers | **100% COMPATIBLE** | None needed |

---

## 4. Step-by-Step Phase 16 Execution Plan

### Track 16A — Sync Scripts, Header Audit & `d=0` `2×64K` VRAM Probe (~5 min GPU)
```bash
# 1. Sync Phase 16 scripts from GYLF to DISIRI
scp /home/<user>/workspace/mistral5-nano-opt/scripts/phase16_gsq_rco_graft.py \
    /home/<user>/workspace/mistral5-nano-opt/scripts/phase16_d0_vram_probe.py \
    disiri:/home/<user>/Projects/mistral5-nano-r9700-opt/scripts/

# 2. Run zero-GPU header inspect + MTP header diff on DISIRI
ssh -o BatchMode=yes disiri '
  cd /home/<user>/Projects/mistral5-nano-r9700-opt &&
  mkdir -p runs/phase16 /home/<user>/Models/mistral5-nano/gsq-rco &&
  python3 scripts/phase16_gsq_rco_graft.py inspect \
    --donors IQ2_S,IQ2_XS,IQ3_XXS,IQ2_XXS \
    --out runs/phase16/gsq_rco_manifest.json &&
  python3 scripts/phase16_gsq_rco_graft.py mtp-diff \
    --local-mtp /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
    --out runs/phase16/mtp_header_diff.json
'

# 3. Verify card1 idle (< 500 MiB) and run --fit off d=0 vs d=2 VRAM probe
ssh -o BatchMode=yes disiri '
  cat /sys/class/drm/card1/device/mem_info_vram_used &&
  cd /home/<user>/Projects/mistral5-nano-r9700-opt &&
  LD_LIBRARY_PATH=builds/mistral5-nano-opt14-rc1/bin \
  python3 scripts/phase16_d0_vram_probe.py --with-mtp \
    --out runs/phase16/d0_vram_probe.json
'
```
*(Note: `phase16_d0_vram_probe.py` imports `start_server` from `phase0_common.py`, which launches `REPO_ROOT/build-vk/bin/llama-server`. Confirm `build-vk/bin/llama-server` matches `builds/mistral5-nano-opt14-rc1/bin/llama-server` on DISIRI before running, or symlink/update accordingly.)*

**Decision rule from `d0_vram_probe.json`:** Add `30,918 MiB` (`IQ2_S` GPU weights) to the measured `2×64K` `d=0` non-weight overhead (remembering stock `IQ2_S` skips the `~111 MiB` `Q5_K` `LMHEAD_SCREEN` shadow):
- Fits `< 32,200 MiB` unmodified (`-b 1024` or `-b 512`) → test unmodified `GSQ-RCO-IQ2_S` (plus `--quantize-wab-q8_0`).
- Over `32,200 MiB` → select the lightest recipe fitting `< 32,200 MiB` with `0.0` swap: `iq2s_trim_r1` (`-312`), `iq2s_trim_r2` (`-600`), or `iq2s_trim_r3` (`-960`).

### Track 16B — Download, Graft & Verify Candidate(s)
Store strictly additively under `/home/<user>/Models/mistral5-nano/gsq-rco/`:
```bash
# Example for iq2s_trim_r2 (adjust recipe per Track 16A result)
python3 scripts/phase16_gsq_rco_graft.py fetch \
  --recipe iq2s_trim_r2 \
  --manifest runs/phase16/gsq_rco_manifest.json \
  --slices-dir /home/<user>/Models/mistral5-nano/gsq-rco/slices_iq2s_trim_r2 \
  --fetch-base /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf

python3 scripts/phase16_gsq_rco_graft.py graft \
  --base /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf \
  --recipe iq2s_trim_r2 \
  --slices-dir /home/<user>/Models/mistral5-nano/gsq-rco/slices_iq2s_trim_r2 \
  --quantize-wab-q8_0 \
  --out /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR2-WabQ8.gguf

python3 scripts/phase16_gsq_rco_graft.py verify \
  --base /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf \
  --gguf /home/<user>/Models/mistral5-nano/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR2-WabQ8.gguf \
  --recipe iq2s_trim_r2 \
  --expect-wab-q8_0
```
*(Optional Regime B check: also fetch/graft `iq2xs_plus` with `GSQ-RCO-IQ2_XS.gguf` as base to compare `2×64K + MTP` speed vs `2×64K d=0` accuracy.)*

### Track 16C — Accuracy, VRAM & Speed Shootout vs `BF16NoIQ1S`
1. Confirm exact `2×64K` `d=0` peak VRAM `< 32,300 MiB` and `0.0` swap via `phase16_d0_vram_probe.py --models iq2s=/path/to/candidate.gguf --slots 131072:2 --batches 1024,512`.
2. Run **WikiText-2 PPL** (`llama-perplexity -c 512 --chunks 25 -f /home/<user>/experiments/realtime1-mini-viability/calib/eval_wikitext_test.txt`) vs `BF16NoIQ1S` `7.3552 ± 0.2383`.
3. **Critical real-task validation** (echoing `qwen4` Phase `19D`, where `GSQ-RCO-Q4_K_S` looked good on paper but trailed `UD-Q4_K_XL` `25/40` vs `29/40` on `LCB v6`): run **`Qualify10 @ 1024`** (+ `t09 @ 4096`), **`Step 1B 16K`** (20 hard coding problems), **`spb40`** (`rb8192, c=2`), and **`llama-bench`** (`d0`/`d8192` `pp`/`tg`).
4. If testing `iq2xs_plus` (Regime B), also verify `canon5 d2` greedy/sampled `acc >= 0.67` and `t/s`.

### Track 16D — Conditional `opt15` Vulkan Kernel Extensions (Only If Track 16C Wins Accuracy)
Branch `mistral5-nano-opt15` off `3ef90f100`:
1. **`LMHEAD_SCREEN_ARGMAX` / `TOPK` for `IQ4_XS`** (`0048`/`0050`): recovers `~600 us/step` (`+6–8%` decode) at `0` extra weight VRAM.
2. **Wave32 `IQ3_XXS`, `IQ3_S`, `IQ1_M` in `mmid_iq_w32` & `mul_mat_vec_moe_dot.glsl` (+ `MOE_DOWN_OPT` `ROWS=4`):** reuse `qwen4-35b-a3b-r9700-opt` Patch `0055` **zero-LDS L1-cached `iq3s_grid`** design (copying `iq3s_grid` to LDS regressed `n=1` decode by `-2%`), and check whether `anpao47/llama.cpp` `bcb9f1f`/`8c582bb` (`LOAD_VEC_A=8` for `IQ3_*` prefill) is already in `cbe12fcef`.
3. Every new kernel behind its own `GGML_VK_DISABLE_*=1` kill switch, passing `test-backend-ops -b Vulkan1` ON/OFF and `5/5` bit-exact parity.

### Track 16E — Certification Gates 1–4 & Report
- Delete rejected temporary GGUFs & slice caches; keep `ud-iq2-xxs/`, `mxfp4/`, and `custom-ud-iq2-plus/BF16NoIQ1S` untouched.
- Certify winning config across Gates 1–4 (`< 32,300 MiB`, `0.0` swap, full TBO + all kill switches, 60-min soak, `card1` idle `< 500 MiB`).
- Write `handoff/PHASE16_REPORT.md` with an **UNAPPLIED** proposed `/home/<user>/.config/llama-swap/config.yaml` diff, commit & tag (`mistral5-nano-opt15-rc1` if kernels changed).

---

## 5. Operational Invariants & Do-Not-Retry Reminders
- **Never** modify live `/home/<user>/.config/llama-swap/config.yaml` without explicit user sign-off; **0** external `llama.cpp` pushes/PRs.
- **Never** overwrite or delete existing models under `/home/<user>/Models/mistral5-nano/{ud-iq2-xxs,mxfp4,custom-ud-iq2-plus}/`.
- Respect `handoff/phase15-unsloth-mtp-iq3-graft-q8-gdn-moe-handoff/state_phase15.json` `do_not_retry`: no double-quantization (`BF16→MXFP4→IQ*`), no `F16` MoE router, no un-cached dynamic `n=3↔4` graph switching, no on-device verify expert dedup, no LDS copy of `iq3s_grid`, and do not revisit `mtp-Q8_0.gguf` (28/29 tensors byte-identical to `mtp-MXFP4.gguf`).
