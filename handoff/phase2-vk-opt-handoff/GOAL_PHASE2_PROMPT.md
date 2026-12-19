/goal Execute Phase 2 (`mistral5-nano-opt1`, Tracks 2A → 2B → 2C → 2D → 2E) of the Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) optimization campaign on DISIRI's AMD Radeon AI PRO R9700 (`Vulkan1`, `gfx1201`) following `handoff/phase2-vk-opt-handoff/PHASE2_HANDOFF.md` and `handoff/phase2-vk-opt-handoff/state_phase2.json`.

**Baseline & Workspace**:
- Repo root: `/home/<user>/Projects/mistral5-nano-r9700-opt` (origin `git@github.com:anpao47/mistral5-nano-r9700-opt.git`, `main` at `21b3b66`)
- Upstream `llama.cpp`: `/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp` at `a5377922fc65d365f423e58a6999dbbfddbda2bd` (includes `#35028`, `#35052`, `#35206`) — create local branch `mistral5-nano-opt1` off `a5377922fc`.
- Prebuilt toolchains: `build-vk/` (`Vulkan1`, SDK `1.4.363.0`), `build-hip/` (`ROCm0`, TheRock `7.13.0rc2`), `.venv/` (`cmake 4.5.1`, `ninja 1.13.2`, Python `3.12.15`).
- Primary model (Regime B, 100% VRAM `Vulkan1`): `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`25 GiB`, no embedded MTP; `13 IQ1_S`, `25 IQ2_XXS`, `9 IQ2_XS`, `9 IQ2_S` expert tensors; no `ffn_gate_exps`) + standalone MTP `/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.3 GiB`, `-md ... -ngld 999`).
- High-fidelity reference (Regime A, `ROCm0` HIP): `/home/<user>/Models/mistral5-nano/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`50 GiB`).
- Read-only reference repo & cached datasets: `/home/<user>/Projects/Qwen4_35B_A3B Optimization/` (`patches/upstream_candidates/01..09`, `patches/0001..0070`, `lcb_test6.jsonl`, `humanevalfix_20.json`).
- Stock baselines to beat:
  - `llama-bench` (`UD-IQ2_XXS` `Vulkan1`, `-ngl 999 -fa 1 -r 3`): `1,474.86 pp512` / `95.38 tg128`
  - MTP `dmax=1, p_min=0.0`: `109.31 t/s` (`75.40%` acc, `28,380 MiB` VRAM, `1.13 GiB` RSS, `0.0 MiB` swap, `0` restores)
  - Hard quality gate (`n=20`, `max_tok=8192`): `13/20` (`5/6` Med, `0/6` Hard, `8/8` HEFix; `13/13` completed = 100%, `7` trunc) at `112.04 t/s`
  - Long-context (`-c 65536`): `29K` `1,309.7 pp / 58.2 tg` PASS · `58K` `1,263.5 pp / 83.3 tg` PASS · `27,564 MiB` VRAM · `0.95 GiB` RSS

**Hard Invariants**:
1. Never modify existing GGUFs, `fleet-inference.service`, `/home/<user>/.config/llama-swap/config.yaml`, `~/Models/qwen4-35b-a3b/`, OS drivers/kernel/firmware, or `/home/<user>/Projects/Qwen4_35B_A3B Optimization/` (strictly read-only).
2. Never push to external upstream `llama.cpp` remotes; export patches into `patches/`.
3. Bind test servers to `127.0.0.1:18080`, always confirm `card1` VRAM idle (`< 500 MiB`) before GPU runs, pass `--device Vulkan1` (or `HIP_VISIBLE_DEVICES=0` on HIP), and export `PATH="$PWD/.venv/bin:$PATH"` before `cmake --build build-vk`.
4. Strict promotion ceilings: Peak VRAM `< 32,300 MiB`, `0.0 MiB` swap delta, 100% `test-backend-ops -b Vulkan1` parity, ABBA benchmarking for every kept kernel/patch, clean D3cold wake, 60-min guarded soak. Revert any experiment that regresses throughput, parity, or memory ceilings.

**Execution Order**:
1. **Track 2A:** Cherry-pick upstream PRs `#35102` (`254503ec4d`) & `#35176` (`8874766a40`), then ABBA-port `upstream_candidates/` `01`, `05`, `07`, `08`.
2. **Track 2B:** Audit external MTP VRAM sharing, build `262K → 32K/64K` DVM shortlist, adapt `09` (KV-only MTP + host-bubble trims) for `nemochonk`, and re-sweep `dmax=1..4` (`p_min=0.0`) to flip `dmax=2` ahead of `dmax=1`.
3. **Track 2C:** Profile and implement NemoChonk RDNA 4 `Vulkan1` kernels: Wave32 grouped MoE for `IQ1_S`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S` 2-matrix Squared-ReLU (clamp `16.0`), rectangular `128×64` GDP state kernel (remove `v=64 → d=128` padding), Wave32 decode `LIGHTNING_INDEXER`, 3-stream HC/RMSNorm fusions, and fused probabilistic sampler.
4. **Track 2D:** Port Hybrid N-Gram + MTP lookup (`06`), GPU lossless grammar sampling (`0031`), and Hermes static prefix anchor (`0038`). Re-run `harness/phase1_hard_quality_gate.py --max-tokens 16384` vs `MXFP4` HIP — stop and flag Regime A fallback if `UD-IQ2_XXS` drops `>= 3` problems (`>= 15 pp`) behind `MXFP4` on completed Hard tasks.
5. **Track 2E:** Run full 4-gate certification (`1×64K`, `2×64K`, optional `1×256K`), export `patches/0001..*.patch`, write `handoff/PHASE2_REPORT.md` + `runs/phase2/MANIFEST.json`, commit & push `origin/main`, tag `mistral5-nano-opt1-rc1`, leave R9700 VRAM idle, and present a proposed (unapplied) `llama-swap` / LiteLLM / Hermes integration diff for operator approval.
