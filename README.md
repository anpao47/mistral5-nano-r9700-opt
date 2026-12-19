# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) Optimization on DISIRI

Optimization, heterogeneous MoE serving, and certification campaign for running **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** on **DISIRI**, combining lessons learned from [`qwen4-35b-a3b-r9700-opt`](https://github.com/anpao47/qwen4-35b-a3b-r9700-opt) and [`DISIRI_strata_qwen3.8-flash-next`](https://github.com/anpao47/DISIRI_strata_qwen3.8-flash-next).

## Target Hardware (`DISIRI`)

| Component | Spec |
|---|---|
| **GPU** | AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` / `~31.45 GiB` usable GDDR6 @ `640 GB/s`, `64 MiB` Infinity Cache) |
| **Interconnect** | PCIe 5.0 x16 (`32.0 GT/s`, `~55.3 GB/s` pinned H2D) |
| **CPU** | AMD Ryzen 9 9950X (16c/32t Zen 5, AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3) |
| **System RAM** | `64 GiB` DDR5-6000 EXPO I (`59.2 GiB` usable, `74.7 GB/s` CPU read / `80.8 GB/s` dual-bus IMC) |

## Target Model (`mistralai/NemoChonk-Nano-95B-A7B-Preview`)

| Spec | Value |
|---|---|
| **Parameters** | `95.2B` total trunk (`+3.3B` MTP) / `5.95B` active per token (`4.19B` dense+head + `1.76B` routed) |
| **Layer Mix** | `32` Gated DeltaProduct (`r=3` Householder) + `8` MQA-1 (`n_kv_heads=1`) with DSA Lightning Indexer (`topk=2048`) |
| **FFN / MoE** | `28` Latent Shortcut MoE (`768 -> 4096`, `512` exps, `top-10` + `1` shared, 2-matrix Squared-ReLU clamp `16.0`, native `MXFP4`), `4` dense FFN, `8` no-FFN |
| **Vocabulary / Context** | `262,144` (`tekken-num3`) / `1,048,576` native |
| **KV + Indexer (`Q8_0`)** | `~340 MiB` @ 64K, `~1.36 GiB` @ 256K, `~5.31 GiB` @ 1M |
| **GDP State / slot** | `~54.2 MiB` (FP32 padded `128×128`) |
| **Quantized Size** | `53.4 GB` (`49.7 GiB`) native `MXFP4`, `+1.68 GiB` shared `MXFP4` MTP |

## Target Operating Regimes

| Regime | Stack Lineage | Layout | Footprint | Purpose |
|---|---|---|---|---|
| **A. Primary (High-Fidelity)** | `STRATA-DISIRI` (ROCm 7.13 HIP `gfx1201`) | `Q8_0` or `Q4_K` body + **56–61% hot `MXFP4`** (`288–311/512` exps) in VRAM + cold `MXFP4`/`IQ3_S`/`IQ2_XS` in DDR5 | `~31.5–32.2 GiB` VRAM / `~14–24 GiB` RSS | Preserves native `MXFP4` expert fidelity with Dual-Band + Split-Cold overlap |
| **B. Exploratory (Fast Tier)** | `qwen4-opt19` (Mesa RADV `Vulkan1`) | 100%-VRAM-resident `UD-IQ2_XXS` (`26.8 GB`) or custom `Q4_K`/`IQ2_XXS` | `~26–29 GiB` VRAM / `<1 GiB` RSS (D3cold-capable) | Zero PCIe/DDR5 decode stall; gated strictly on quality parity vs native `MXFP4` |

## Upstream `llama.cpp` Baseline & Tracked Items

* **Merged:**
  * [`#35028`](https://github.com/ggml-org/llama.cpp/pull/35028) — `model : add Mistral NemoChonk Nano and Flash support`
  * [`#35052`](https://github.com/ggml-org/llama.cpp/pull/35052) — `model : support built-in MTP for NemoChonk`
  * [`#35206`](https://github.com/ggml-org/llama.cpp/pull/35206) — `models : enable NemoChonk recurrent rollback`
* **Open (cherry-pick / track):**
  * [`#35025`](https://github.com/ggml-org/llama.cpp/pull/35025) — GDP recurrent replay for fast MTP (eliminates checkpoint restores on rejected drafts)
  * [`#35129`](https://github.com/ggml-org/llama.cpp/issues/35129) — **Critical:** R9700 ROCm HIP Flash Attention tile bug after `ubatch 64`
  * [`#35176`](https://github.com/ggml-org/llama.cpp/pull/35176) — Pass `indexer_top_k` as `n_kv_max` for NemoChonk
  * [`#35102`](https://github.com/ggml-org/llama.cpp/pull/35102) — Vulkan `mul_mat` path for very small `K` (3-stream HC mixes)

## Reference Campaigns

* [`anpao47/qwen4-35b-a3b-r9700-opt`](https://github.com/anpao47/qwen4-35b-a3b-r9700-opt) — Vulkan1 RDNA 4 fusions, DVM3 shortlist, GPU lossless grammar sampling, fused probabilistic sampler, Hermes prefix anchor, `--load-mode none` fadvise.
* [`anpao47/DISIRI_strata_qwen3.8-flash-next`](https://github.com/anpao47/DISIRI_strata_qwen3.8-flash-next) — ROCm HIP Dual-Band packing, zero-copy 3-slot prefill ring, Dual-Bus Split-Cold, Hybrid N-Gram + MTP chaining, Zen 5 AVX-512 kernels.

## Directory Layout

* `patches/` — Rebased `llama.cpp` patch series for `nemochonk` on DISIRI
* `profiles/` — `EPF1` expert routing profiles and `262K` DVM draft vocab shortlists
* `scripts/` — Build, launcher, Dual-Band packer wrapper, and benchmark scripts
* `tools/` — Profiling, packing, and verification utilities
* `harness/` — Reproducible evaluation, parity, and soak harnesses
* `runs/` — Recorded JSON/text benchmark outputs and gate summaries
* `handoff/` — Phase handoff notes and final reports
