# Campaign Plan — Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) on DISIRI

## Objectives & Promotion Gates

Every optimization or quantization change must pass:
1. **Quality / Parity:** Verified greedy output parity (or strict quality gate for alternative quantizations such as `UD-IQ2_XXS` vs native `MXFP4`).
2. **VRAM & Host Memory:** Peak VRAM strictly `< 32,300 MiB` (`>= 324 MiB` below physical `32,624 MiB`), Host RSS well within `59.2 GiB` usable DDR5, **`0.0 MiB` swap delta**.
3. **Stability:** Zero HIP-graph / Vulkan compute errors, clean long-context retrieval, and sustained soak stability.

---

## Phase 0 — Empirical Validation on Stock `llama.cpp` `master` (+ `#35025`)

Before rebasing 70+ patches from prior campaigns onto post-`#35028` `llama.cpp`, answer four cheap empirical questions:

1. **Isolate ROCm R9700 FA Bug (`#35129`)**
   * Download `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (plus built-in/shared MTP).
   * Compare greedy outputs across:
     * ROCm HIP (`-ub 64` vs `-ub 512`, `-fa on` vs `-fa off`)
     * Vulkan1 (`RADV`)
   * Document exact failure boundary and immediate workaround before profiling.

2. **Expert Routing Skewness (`EPF1` Profile)**
   * Profile Nano routing counts across coding, agentic, JSON, and prose prompts.
   * Measure actual VRAM hit rate at `K = 288..311 / 512` hot experts (`56–61%` of experts).
   * Estimate CPU cold-band traffic for `MXFP4` vs `IQ3_S` vs `IQ2_XS` cold experts.

3. **MTP `depth=3` Acceptance Rate (with `#35025` GDP Replay)**
   * Measure draft acceptance with `dmax = 1, 2, 3` and verify zero checkpoint restores under `#35025`.
   * Estimate `262K -> 32K/64K` DVM shortlist headroom.

4. **Regime A vs Regime B Quality Gate**
   * Compare native `MXFP4` (Dual-Band HIP) vs `UD-IQ2_XXS` (`26.8 GB`, 100% VRAM Vulkan1) on a representative coding/reasoning subset.
   * Decide whether to keep Regime A only, or ship Regime B as an optional D3cold fast tier.

---

## Phase 1+ — Porting & Architecture-Specific Optimization Roadmap

### High-ROI Architecture-Independent Ports
* **Dual-Band Per-Expert Packing + Two-Section `munmap()`** (`STRATA-DISIRI` `pack_dual_band.py`; no `--fuse-gate-up` since NemoChonk is 2-matrix Squared-ReLU; handle built-in MTP layer `blk.40`).
* **Zero-Copy 3-Slot Prefill Ring & Async `copy_be` Prefetch** (`STRATA-DISIRI` Tracks C/E).
* **Concurrent Hot/Cold Overlap & Dual-Bus Split-Cold** (`STRATA-DISIRI` Tracks C/R1.1/W1.1/Z1.2 — schedule `ffn_shexp` before PCIe `cold_gpu` to avoid DDR5 IMC collision with CPU `cold_out`).
* **Draft Vocab Shortlist (`DVM`) for `262,144` Vocab** (`qwen4-opt19` `0012` / `STRATA-DISIRI` `0062`–`0063`).
* **Hybrid N-Gram + MTP Chaining** (`STRATA-DISIRI` Q1/S2.1/V2.2 / `qwen4-opt19` code-edit lookup).
* **GPU-Assisted Lossless Grammar Sampling & Fused Probabilistic Sampler** (`qwen4-opt19` 9A-2 / 10C).
* **Hermes Static Prefix Anchor Checkpointing** (`qwen4-opt19` 10B — high ROI with 32 GDP recurrent layers).
* **`--load-mode none` + Incremental `posix_fadvise(POSIX_FADV_DONTNEED)`** (`qwen4-opt19` 9A-1).

### NemoChonk-Specific Optimizations
* **2-Matrix `MXFP4` Squared-ReLU (`clamp=16`) MoE Kernels:** Adapt Dual-Band `build_moe_ffn` (`ffn_gate_exps_cold == nullptr`) and Track Z1-style pure-GDDR6 multi-band dispatch for `MXFP4` + `RELU_SQR`.
* **Zen 5 AVX-512 CPU Cold-Band Kernel Selection:** Benchmark `MXFP4` vs `IQ3_S` vs `IQ2_XS` on Ryzen 9 9950X (`cold_out`).
* **Rectangular `128×64` GDP State Kernel:** Remove `v=64 -> d=128` padding in upstream `nemochonk.cpp` to halve GDP state VRAM and bandwidth.
* **GDP Recurrent Replay + Conv Replay Fusion:** Land `#35025` and fuse `GDN_CONV_REPLAY_SILU`-equivalent replay.
* **3-Stream Hyper-Connection Mixes:** Track `#35102` for Vulkan small-`K` and apply HC+RMSNorm fusions on HIP.
* **DSA Lightning Indexer Fusions:** Adapt `qwen4-opt19` `0019` / `STRATA-DISIRI` Track Y2 for Nano 8 MQA layers + MTP.
* **ROCm `DKQ=256` Sparse FA Fix:** Fix `#35129` in RDNA 4 HIP FA if not yet fixed upstream.
