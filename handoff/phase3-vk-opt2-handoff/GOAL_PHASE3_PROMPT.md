/goal Execute Phase 3 (`mistral5-nano-opt2`, Tracks 3A → 3B → 3C → 3D → 3E → 3F) of the Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) optimization campaign on DISIRI's AMD Radeon AI PRO R9700 (`Vulkan1`, `gfx1201`) following `handoff/phase3-vk-opt2-handoff/PHASE3_HANDOFF.md` and `handoff/phase3-vk-opt2-handoff/state_phase3.json`.

**Starting Baseline (`mistral5-nano-opt1-rc1`)**:
- Repo root: `/home/<user>/Projects/mistral5-nano-r9700-opt` (origin `git@github.com:anpao47/mistral5-nano-r9700-opt.git`, tag `mistral5-nano-opt1-rc1` at `cadfca0`)
- Upstream `llama.cpp`: `/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp` branch `mistral5-nano-opt1` at `90c8609f0` (**18 patches** off `a5377922fc`) — create local branch `mistral5-nano-opt2` off `90c8609f0`.
- Primary model (Regime B, 100% VRAM `Vulkan1`): `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`24.90 GiB`) + external MTP `/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.3 GiB`) + nested `DVM3` (`profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin`).
- Certified baselines to beat:
  - `llama-bench` (`r=5`, no MTP): `1,913.73 pp512` / `2,023.91 pp2048` / `108.14 tg128` (`d=0`); `1,893.73 / 1,882.95 / 103.87` (`d=8192`)
  - Canonical MTP 5-prompt sweep (`dmax=2, p_min=0.0`): `142.74 t/s` (`27,581.2 MiB` VRAM, `0.0 MiB` swap)
  - `Qualify10`: `9/10` at `147.49 t/s` (peak `173.12 t/s`)
  - Prompt-lookup code edit: `188.01 t/s` (`631/631` exact)
  - Step 1B 16K Hard Gate: `UD-IQ2_XXS` `14/20` (`14/14 = 100.0%` comp, `142.25 t/s`) vs `MXFP4` HIP `17/20` (`68.24 t/s`)
  - Long-context needles (`4/4` PASS): `58K` `1,575.60 pp / 130.08 tg` · `200K` `1,134.76 pp / 120.36 tg`
  - 60-min soak: `1,048` reqs, `0` errors, `+0.347%` drift, `27,950.7 MiB` peak VRAM, `0.0 MiB` swap

**Hard Invariants**:
1. Never modify existing GGUFs (write any Track 3E quant to a new file path), `fleet-inference.service`, `/home/<user>/.config/llama-swap/config.yaml`, `~/Models/qwen4-35b-a3b/`, `runs/phase0/`, `runs/phase1/`, `runs/phase2/`, `harness/phase1_hard_quality_gate.py`, OS drivers/kernel/firmware, or `/home/<user>/Projects/Qwen4_35B_A3B Optimization/`.
2. Never push to external upstream `llama.cpp` remotes; export verified patches into `patches/`.
3. Bind test servers to `127.0.0.1:18080`, confirm `card1` VRAM idle (`< 500 MiB`) before every GPU run, pass `--device Vulkan1` (or `build_env("hip")` on HIP), and `export PATH="$PWD/.venv/bin:$PATH"` before `cmake --build build-vk`.
4. Strict promotion ceilings: Peak VRAM `< 32,300 MiB`, `0.0 MiB` swap delta, 100% `test-backend-ops -b Vulkan1` parity on all modified ops (always guard `GGML_OP_MUL_MAT_ID` fast-paths with `ctx->num_additional_fused_ops == 0`), ABBA benchmarking + `GGML_VK_DISABLE_*` toggle for every kept kernel, clean D3cold wake, 60-min guarded soak. Do NOT commit `bin_base/` directories.

**Execution Order**:
1. **Track 3A:** Fuse/eliminate the `481` GDP/graph plumbing dispatches (`CPY/CONCAT/GET_ROWS/PAD/FILL/CONT` = `2.46 ms`, `13.7%` of `p=3` verify). Patch `common/sampling.cpp` so `--reasoning-budget` keeps `--backend-sampling` active on GPU until budget exhaustion, then sweep `reasoning_effort=medium` vs `--reasoning-budget {2048,4096,8192}` vs live sampling (`temp=0.4, min_p=0.02, presence_penalty=0.2`) on `LCB-Hard` + `Qualify10` to eliminate regular thinking-length truncations.
2. **Track 3B:** Implement Wave32 expert-grouped `n_tok=2..4` IQ MoE kernels (`IQ1_S`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`) to deduplicate GDDR6 expert reads across verify tokens (`5.22 ms`, `29.1%` bucket); re-sweep `dmax=1..4` to test flipping `dmax=3` ahead of `dmax=2`.
3. **Track 3C:** Extend RDNA4 Wave32 / `q8_1` dense matvec tuning to `N=3..4` (`Q4_K`/`Q5_K`/`Q6_K`), fuse small GDP `q8_0` gate/alpha/beta matvecs (`m=24,72,256`), add Wave32 `F32` router (`m=512`), and optimize `HC_READ_RMS_NORM` (`1.01 ms`).
4. **Track 3D:** Optimize target verifier LM-head (`Q5_K m=262144, n=3..4`) + greedy argmax fast-path, and test adaptive dynamic MTP draft depth (`d=3..4` when acc `> 75%`, `d=1..2` otherwise).
5. **Track 3E (Optional):** Test upgrading only the `13 IQ1_S` expert tensors → `IQ2_XXS`/`IQ2_XS` in a **new** GGUF (staying `< 32,300 MiB` on `1×64K`) and re-run Step 1B 16K to check if it closes the `LCB-Hard` truncation gap vs `MXFP4` HIP.
6. **Track 3F:** Run full 4-gate certification (`1×64K`, `2×64K`, `1×256K` + D3cold; `test-backend-ops`; `llama-bench r=5` + `Qualify10` + Step 1B 16K + `29K/58K/108K/200K` needles; 60-min guarded soak), export & `git am`-verify `patches/0001..*.patch`, write `handoff/PHASE3_REPORT.md` + `runs/phase3/MANIFEST.json`, commit & push `origin/main`, tag `mistral5-nano-opt2-rc1`, leave R9700 idle, and present an updated proposed (unapplied) cutover diff for operator approval.
