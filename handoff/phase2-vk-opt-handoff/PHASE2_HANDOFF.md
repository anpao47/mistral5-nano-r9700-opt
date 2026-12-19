# Phase 2 Handoff Package — `mistral5-nano-opt1` (`UD-IQ2_XXS` Vulkan1 on R9700)

**Baseline Anchor**: Repo [`anpao47/mistral5-nano-r9700-opt`](https://github.com/anpao47/mistral5-nano-r9700-opt) (`main` at `21b3b66`) · Stock upstream `ggml-org/llama.cpp` `master` at `a5377922fc65d365f423e58a6999dbbfddbda2bd` (includes `#35028` NemoChonk, `#35052` built-in MTP, `#35206` GDP recurrent rollback) · Zero custom patches applied yet.  
**Target Host**: `DISIRI` — AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, Mesa RADV `Vulkan1`, `KHR_coopmat`, `fp4: 0`), Ryzen 9 9950X (16c/32t Zen 5, `Vulkan0` / `ROCm1` iGPU — exclude!), `64 GiB` DDR5-6000 EXPO I (`59.2 GiB` usable, `74.7 GB/s` CPU read / `80.8 GB/s` dual-bus IMC), PCIe 5.0 x16 (`32.0 GT/s`, `~55.3 GB/s` H2D), `210 GiB` free on `/`.  
**Primary Optimization Target**: **Regime B — `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` 100% VRAM on Mesa RADV `Vulkan1`** (`qwen4-opt19` lineage), with standalone `MXFP4` MTP sidecar (`-md ... -ngld 999`).  
**High-Fidelity Fallback / Reference**: **Regime A — Native `MXFP4` Dual-Band on ROCm 7.13 HIP** (`STRATA-DISIRI` lineage; retained read-only as fallback if uncapped LCB-Hard reveals an unacceptable `UD-IQ2_XXS` gap).

---

## 1. Verified Phase 0 & Phase 1 Baseline Numbers (Stock `llama.cpp` `a5377922fc`)

| Benchmark / Gate | `UD-IQ2_XXS` `Vulkan1` (Primary) | `MXFP4` `ROCm0` HIP (Reference) | Notes |
|---|---:|---:|---|
| **`llama-bench` (`-ngl 999 -fa 1 -r 3`)** | **`1,474.86 pp512` / `95.38 tg128`** | — | No MTP, `24.90 GiB` file (`2.0625 bpw` avg) |
| **MTP Sweep (`5` prompts, `max_tok=512`, `dmax=0`)** | `93.92 t/s` (`27,500 MiB`, `0.99 GiB` RSS) | `46.64 t/s` (`26,809 MiB`, `46.99 GiB` RSS) | `0.0 MiB` swap, `0` restores |
| **MTP Sweep (`dmax=1, p_min=0.0`)** | **`109.31 t/s`** (`+16.4%`, **`75.40%` acc**, `28,380 MiB`, `1.13 GiB` RSS) | `61.86 t/s` (`+32.6%`, `76.79%` acc) | Only `-1.39 pp` drift on `UD-IQ2_XXS`! |
| **MTP Sweep (`dmax=2, p_min=0.0`)** | `107.32 t/s` (`+14.3%`, `61.59%` acc, `118.8` JSON peak) | **`70.23 t/s`** (`+50.6%`, `68.32%` acc) | `-6.73 pp` drift; stock VK needs DVM/Wave32 to flip `dmax=2` |
| **MTP Sweep (`dmax=3, p_min=0.0`)** | `101.99 t/s` (`+8.6%`, `51.89%` acc) | `69.23 t/s` (`+48.4%`, `55.33%` acc) | `0` GDP checkpoint restores (`#35206` active) |
| **`Qualify10` (`max_tok=1024`, `temp=0`)** | **`9/10`** (`9/9` completed, `94.34 t/s`, `27,513 MiB`, `1.60 GiB` RSS) | `9/10` no-MTP (`47.92 t/s`) / `8/10` `d2` (`74.22 t/s`) | All misses were `1024`-tok thinking truncation |
| **Hard Quality Gate (`n=20`, `max_tok=8192`, `temp=0`)** | **`13/20`** (`5/6` Med, `0/6` Hard, `8/8` HEFix; **`13/13` completed = 100%**; `7` trunc) · **`112.04 t/s`** · `28,374 MiB` · `0.0 MiB` swap | `14/20` (`5/6` Med, `1/6` Hard, `8/8` HEFix; **`14/14` completed = 100%**; `6` trunc) · `68.27 t/s` · `25,489 MiB` · `19.2 MiB` swap | Zero wrong answers on either model; `UD-IQ2_XXS` is **`+64.1%` faster** |
| **Long-Context `29,052` tok Needle (`-c 65536`)** | **`1,309.72 pp / 58.21 tg`** (**PASS**) | `602.07 pp / 40.06 tg` (PASS) | `-fa on -ub 512 -ctk q8_0 -ctv q8_0` |
| **Long-Context `58,053` tok Needle (`-c 65536`)** | **`1,263.52 pp / 83.26 tg`** (**PASS**) · **`27,564 MiB`** (`+51 MiB` vs 16K!) · **`0.95 GiB` RSS** · `0.0 MiB` swap | `643.05 pp / 42.81 tg` (PASS) · `27,284 MiB` · `46.98 GiB` RSS · `0.0 MiB` swap | `#35129` does **NOT** reproduce up to `58K` |
| **Held-Out OOS `MCT1` Skew (Regime A ref)** | N/A (all experts in VRAM!) | `K=288`: **`88.63%`** OOS (`93.81%` oracle) · `K=311`: **`90.78%`** OOS (`95.28%` oracle) | `47.33 GiB` HIP RSS saw `2,156.6 MiB` swap Δ in Step 2A |

---

## 2. Environment, Paths & Read-Only Reference Assets on `DISIRI`

* **Project Repo:** `/home/<user>/Projects/mistral5-nano-r9700-opt` (origin `git@github.com:anpao47/mistral5-nano-r9700-opt.git`)
  * `llama.cpp/` — upstream `a5377922fc` (create local optimization branch `mistral5-nano-opt1` off `a5377922fc`; **never** push to upstream `ggml-org/llama.cpp`)
  * `build-vk/` — Vulkan1 build (`Vulkan SDK /home/<user>/.local/vulkan-sdk/1.4.363.0/x86_64`, `libvulkan.so.1`)
  * `build-hip/` — ROCm `7.13.0rc2` HIP build (`gfx1201`, `GGML_HIP_GRAPHS=ON`)
  * `.venv/` — Python `3.12.15`, `cmake 4.5.1`, `ninja 1.13.2`, `huggingface_hub 2.8.0`, `rocm[libraries,devel]==7.13.0rc2`
  * Phase 0–1 harnesses: `scripts/phase0_common.py`, `scripts/phase1_step1a_vk_mtp.py`, `scripts/phase1_step2b_longctx.py`, `harness/phase0_qualify10.py`, `harness/phase1_hard_quality_gate.py`, `tools/analyze_mct1.py`, `tools/eval_mct1_oos.py`
  * State snapshot: `handoff/phase2-vk-opt-handoff/state_phase2.json`
  * Phase 0–1 reports: `handoff/PHASE0_REPORT.md`, `handoff/PHASE1_DECISION_REPORT.md`
* **Models (`/home/<user>/Models/mistral5-nano/` — DO NOT MODIFY IN PLACE):**
  * `ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`25 GiB`, 40 trunk blocks, no embedded MTP; dynamic experts: `13 IQ1_S`, `25 IQ2_XXS`, `9 IQ2_XS`, `9 IQ2_S`; dense body `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`)
  * `mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`50 GiB`, 40 trunk blocks, 56 `MXFP4` expert tensors, no `ffn_gate_exps`, no embedded MTP)
  * `mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.3 GiB`, standalone `-md` sidecar, 41 blocks, 29 tensors including `2` `MXFP4` `blk.40` expert tensors)
* **Read-Only Reference Campaign & Cached Datasets:**
  * `/home/<user>/Projects/Qwen4_35B_A3B Optimization/` (**STRICTLY READ-ONLY**)
    * `patches/upstream_candidates/` (`01..09`: `01` `fadvise`, `02` reasoning budget override, `03` lazy CPU `mmproj`, `04` Vulkan `IQ3_S`/`IQ3_XXS` `load_vec_a8`, `05` RDNA4 zero-spill midbatch `q8_1`, `06` strict prompt lookup + adaptive longctx MTP, `07` busy-aware prefill ITL cap, `08` batch-aware MTP auto-backoff, `09` KV-only MTP + host-bubble trims)
    * `patches/0001..0070` (full `qwen4-opt19` Vulkan1 RDNA 4 series, incl. `0012` DVM3, `0019` Wave32 `LIGHTNING_INDEXER`, `0031` GPU lossless grammar sampling, `0038` Hermes prefix anchor, `0039` fused probabilistic sampler, `0069` `IQ4_XS`/`Q3_K` grouped MoE)
    * Cached datasets: `runs/phase13_opt13/13c2/datasets/{lcb_test6.jsonl,aime_2025.json}` and `runs/phase17_opt17/17b3/datasets/humanevalfix_20.json`
    * Reference guards: `/home/<user>/Projects/Qwen4_35B_A3B Optimization/harness/amdgpu_guard.py` (for D3cold / energy / soak patterns)

---

## 3. Hard Invariants & 4-Gate Promotion Criteria

1. **Non-destructive:** Never modify existing GGUFs, `fleet-inference.service`, `/home/<user>/.config/llama-swap/config.yaml`, `~/Models/qwen4-35b-a3b/`, OS drivers, kernel, or firmware. Treat `/home/<user>/Projects/Qwen4_35B_A3B Optimization/` strictly read-only. Never push to external upstream `llama.cpp` remotes.
2. **Isolation:** Test servers bind to `127.0.0.1:18080`. Always check R9700 `card1` VRAM is idle (`< 500 MiB`) before launching GPU runs. Use `--device Vulkan1` for Vulkan1 and `HIP_VISIBLE_DEVICES=0` for HIP (never touch `Vulkan0`/`ROCm1` 9950X iGPU).
3. **Memory & Swap:** Peak VRAM strictly **`< 32,300 MiB`** (`>= 324 MiB` below `32,624 MiB`), Host RSS low (`<= 4 GiB` target for Regime B), **`0.0 MiB` swap delta**.
4. **4-Gate Certification (for final `mistral5-nano-opt1-rc1`):**
   * **Gate 1 (VRAM & D3cold):** `0.0 MiB` swap, clean D3cold idle/wake across target profiles (`1×64K`, `2×64K`, `1×256K` if fits).
   * **Gate 2 (Parity):** `test-backend-ops -b Vulkan1` 100% PASS (zero regressions on modified shaders/ops) + deterministic greedy parity vs stock `a5377922fc` (or documented FP tolerance).
   * **Gate 3 (Eval & ABBA Speed):** Counterbalanced ABBA `llama-bench` (`p512`, `p2048`, `tg128` @ `d=0, 8192`) + `Qualify10` + `Step 1B` LCB/HEFix (`max_tokens=16384`) + `29K`/`58K` needle retrieval (plus `108K`/`200K` if `1×256K` profile enabled).
   * **Gate 4 (Soak):** 60-minute guarded soak (`0.0 MiB` swap, `< 32,300 MiB` VRAM, `< 1%` throughput drift, zero GPU hangs/errors).

---

## 4. Ordered Phase 2 Tracks (`2A → 2B → 2C → 2D → 2E`)

### Track 2A — Upstream NemoChonk PRs & Clean Backend-Agnostic Ports
1. Create local branch `mistral5-nano-opt1` in `llama.cpp/` off `a5377922fc`.
2. Cherry-pick / apply and ABBA-benchmark individually:
   * **PR `#35102`** (`head 254503ec4d`): `vulkan: add a mul_mat path for very small K` (targets NemoChonk's 3-stream hyper-connection `K=3` mixes across all 72 blocks!).
   * **PR `#35176`** (`head 8874766a40`): `model : pass indexer_top_k as n_kv_max for NemoChonk`.
3. Port & ABBA-test clean standalone patches from `Qwen4_35B_A3B Optimization/patches/upstream_candidates/`:
   * `01-load-mode-none-posix-fadv-dontneed.patch` (prevents page-cache bloat).
   * `05-vulkan-rdna4-zero-spill-midbatch-q8-1.patch` (verify clean apply + parity on `a5377922fc`).
   * `07-server-busy-aware-prefill-itl-cap.patch` and `08-spec-mtp-batch-aware-auto-backoff.patch` (concurrency protection for `2×64K`).
4. **Gate:** `test-backend-ops -b Vulkan1` PASS + retain only wins/neutral fixes in `patches/`.

### Track 2B — MTP Acceleration (`262K` DVM Shortlist & Draft Overhead Cuts)
**Goal:** Flip `dmax=2` (and evaluate `dmax=3`) cleanly ahead of `dmax=1` (`109.3 t/s` → target `135–160+ t/s` before Track 2C!).
1. **Audit external MTP VRAM:** Confirm why `-md mtp-...MXFP4.gguf` only added `+880 MiB` (`27.5 → 28.4 GiB`) — check whether `token_embd`/`output` are already shared or still duplicated (`~816 MiB` each in `Q8_0`), and port `borrow_shared_tensors` only if duplicate weights remain.
2. **Build `262K → 32K/64K` DVM Draft Vocab Shortlist:** Adapt `build_qwen4_dvm2.py` + `qwen4-opt19` Patch `0012` for Nano's **`262,144` `tekken-num3` vocab** (`4–8×` less MTP `lm_head` traffic!). Generate shortlist profile in `profiles/` from coding/agentic/JSON corpus.
3. **Adapt `09-qwen4exp-kv-only-mtp-and-host-bubble-trims.patch`** for `nemochonk` (`build_mtp` in `src/models/nemochonk.cpp`, skip dead draft KV/indexer work, keep `h_nextn` device-resident).
4. **Re-sweep `dmax=1, 2, 3, 4` (`p_min=0.0`)** on the 5-prompt suite + `Qualify10` + `llama-bench` equivalents; also test `UD-IQ2_XXS` at `-c 65536` and `-c 131072` with MTP to log exact KV+MTP VRAM headroom.

### Track 2C — NemoChonk-Specific RDNA 4 `Vulkan1` Kernels
Profile decode (`dmax=0` and winning `dmax`) with timestamps / shader counters first, then tackle the top bottlenecks in order:
1. **Wave32 Grouped MoE for `IQ1_S` / `IQ2_XXS` / `IQ2_XS` / `IQ2_S` (2-Matrix Squared-ReLU, clamp `16.0`):**
   * Remember `UD-IQ2_XXS` has **`13 IQ1_S`, `25 IQ2_XXS`, `9 IQ2_XS`, `9 IQ2_S`** `ffn_{up,down}_exps` tensors and **NO `ffn_gate_exps`** (`LLM_FFN_RELU_SQR`, clamped at `16.0f`).
   * Follow `qwen4-opt19` `0007`, `0010`, `0024`, `0069` patterns to add Wave32 grouped decode + `KHR_coopmat` prefill paths (no SwiGLU gate!).
2. **Rectangular `128×64` Gated DeltaProduct (GDP) State Kernel:**
   * Upstream `src/models/nemochonk.cpp` currently pads `v=64 → d=128` via `ggml_pad` across **32 GDP layers (`r=3` Householder updates/token)** — wasting **2× state bandwidth and 2× state VRAM**. Removing that padding is a clean, high-ROI NemoChonk-exclusive win.
3. **Wave32 Decode `LIGHTNING_INDEXER` + 3-Stream HC/RMSNorm & Fused Probabilistic Sampler:**
   * Adapt `qwen4-opt19` `0019` (`LIGHTNING_INDEXER` for the 8 MQA layers + MTP, `topk=2048`), fuse 3-stream HC read/write + `RMS_NORM`, and port `0039` (`fused_prob_sampler.comp`).
4. **Target:** **`150–200+ t/s` all-VRAM** (`dmax=2` or `3`), `1,700–2,200+ t/s` prefill, `< 32,300 MiB` VRAM, `~1.1–1.5 GiB` RSS, `0.0 MiB` swap.

### Track 2D — Agentic Serving Layer & Uncapped `LCB-Hard` Quality Check
1. **Serving features:**
   * Prompt-lookup / Hybrid N-Gram + MTP chaining (`upstream_candidates/06`, `qwen4-opt19` code-edit lookup).
   * GPU-assisted lossless grammar sampling (`qwen4-opt19` `0031`).
   * Hermes static prefix anchor checkpointing (`qwen4-opt19` `0038` — high ROI with 32 GDP recurrent layers).
   * Optional: test lazy CPU `mmproj` (`upstream_candidates/03`) if multimodal Nano support is desired later.
2. **Uncapped Quality Parity Gate (`max_tokens=16384`, `temp=0`):**
   * Re-run `harness/phase1_hard_quality_gate.py --max-tokens 16384` (plus a larger `LCB` Hard slice if time permits) comparing `UD-IQ2_XXS` `Vulkan1` vs `MXFP4` `ROCm0` HIP.
   * **Fallback trigger:** If `UD-IQ2_XXS` drops `>= 3` problems (`>= 15 pp`) behind `MXFP4` on completed Hard tasks once truncation is removed, pause and evaluate either (a) `UD-IQ3_XXS` / `Q2_K_XL` hybrid, or (b) Regime A `Q4_K` dense body + native `MXFP4` Dual-Band on HIP.

### Track 2E — 4-Gate Certification, Patch Export & Fleet Cutover Plan
1. Run all 4 gates (Section 3) for `1×64K`, `2×64K`, and `1×256K` (if fits `< 32,300 MiB`) profiles.
2. Export clean numbered patch series `git format-patch a5377922fc..HEAD -o patches/`.
3. Write `handoff/PHASE2_REPORT.md` + `runs/phase2/MANIFEST.json`, push to `origin/main`, and tag `mistral5-nano-opt1-rc1`.
4. **Propose** (do NOT auto-apply without explicit approval unless `/goal` grants it) the `llama-swap` (`disiri`), LiteLLM (`hermes-control`), and Hermes profile config entries for operator review.

---

## 5. Known Pitfalls from Phase 0–1

* **RADV `Vulkan1` single-buffer limit:** `--moe-cache-mib 20480` fails on Vulkan1 (`Requested buffer size exceeds device buffer size limit: ErrorOutOfDeviceMemory` for a `10.7 GB` buffer). All-VRAM `UD-IQ2_XXS` does NOT use `--moe-cache-mib`, so this does not affect Regime B.
* **Vulkan ExternalProject build:** Always `export PATH="$PWD/.venv/bin:$PATH"` before invoking `cmake --build build-vk` so `vulkan-shaders-gen` finds `ninja`.
* **Quantized V cache:** `-ctv q8_0` requires `-fa on` (use `-ctk f16 -ctv f16` if ever comparing against `-fa off`).
* **iGPU exclusion:** Always pass `--device Vulkan1` on Vulkan1 and `HIP_VISIBLE_DEVICES=0` on HIP (`ROCm0`).
* **External MTP sidecar:** Neither `ggml-org` `MXFP4` nor `unsloth` `UD-IQ2_XXS` embeds `blk.40`/`nextn` tensors — always pass `-md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999`.
* **Extended thinking truncation:** Mistral 5 Nano defaults to `High` reasoning effort and routinely thinks past `8,192` tokens on LCB-Hard — always use `max_tokens=16384` (or explicitly test `reasoning_effort=low`) for hard algorithm evals.
* **Python over SSH:** Never place escaped double quotes `\"` inside Python f-strings in `ssh '...'` heredocs; use stdin heredocs (`ssh disiri 'cat > file' << 'EOF'`) for markdown/scripts.
