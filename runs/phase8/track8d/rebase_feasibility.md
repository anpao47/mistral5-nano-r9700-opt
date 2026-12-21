# Phase 8 Track 8D — Upstream Rebase Feasibility Report (Read-Only)

**Generated:** 2026-12-21  
**Base commit (`mistral5-nano-opt7` parent):** `a5377922fc65d365f423e58a6999dbbfddbda2bd`  
**Fetched `origin/master` (read-only):** `6a72ead8115d17ffe8d37bd32d49cd1135548f96`  
**Delta:** upstream `27` commits ahead of `a5377922`; `mistral5-nano-opt7` `43` commits ahead of `a5377922` (`a662cfccd`, `499fb1172`, `b22d29aa3` added in Phase 8).  
**External actions:** **NONE.** Strictly local read-only fetch & detached worktree dry-run. Zero pushes, zero GitHub PRs or Draft PRs.

## 1. Local Upstream PR Bundle Verification (`upstream-prep/`)

All 4 bundles are clean unified diffs (verified zero `diff --cc` headers and zero conflict markers).

| Bundle | Source Commit(s) | Patch Bytes | SHA-256 (prefix) | `a5377922` Standalone | `a5377922` w/ `01+02` | `origin/master` (`6a72ead81`) Standalone |
|---|---|---:|---|---|---|---|
| `01_gdn_nom1_coopmat1` | `6B-3` | `11,132` | `5f4bab98d3d3` | PASS (`rc=0`) | PASS (`rc=0`) | **PASS (`rc=0`)** |
| `02_mmid_small_n_selector` | `6B-1` | `6,542` | `f7972bb1afb1` | PASS (`rc=0`) | PASS (`rc=0`) | **PASS (`rc=0`)** |
| `03_mmid_act_epilogue` | `7C-2b` (`1265cdce0`) | `16,733` | `19e541a5441f` | PASS (`rc=0`) | PASS (`rc=0`) | **PASS (`rc=0`)** |
| `04_hc_fused_q8_1` | `2C-1`/`3C-1`/`5C-1`/`7B-1`/`7B-1b` | `56,858` | `02c362a3cdac` | PASS (`rc=0`) | PASS (`rc=0`) | **PASS (`rc=0`)** |

*Combined note:* `01+02+03` and `01+02+04` both pass `git apply --check` cleanly (`rc=0`). Applying both `03` and `04` together hits a trivial adjacent-line context conflict at `ggml-vulkan-types.h:1606` (both add flags immediately after `fused_hc_post_gate`) and `ggml-vulkan.cpp:18598` (adjacent fusion dispatch checks).

## 2. File-Level Overlap: `a5377922..origin/master` vs `a5377922..mistral5-nano-opt7`

Using `comm -12 <(git diff --name-only a5377922..origin/master | LC_ALL=C sort) <(git diff --name-only a5377922..mistral5-nano-opt7 | LC_ALL=C sort)`:

- **`ggml/src/ggml-vulkan/**` overlap: ZERO files.** All Vulkan kernel, shader, fusion, sync, and pipeline patches apply cleanly with zero upstream churn in `6a72ead81`.
- **Non-Vulkan overlapping files (8 total):**
  1. `src/llama-context.cpp`
  2. `src/llama-cparams.h`
  3. `src/llama-graph.cpp`
  4. `src/llama-graph.h`
  5. `src/llama-model.cpp`
  6. `src/llama-model.h`
  7. `src/models/models.h`
  8. `tests/test-backend-ops/gemm.cpp`

## 3. Rebase Effort Assessment

- **Overall risk: LOW.** None of the 43 commits' Vulkan backend files (`ggml/src/ggml-vulkan/*`) conflict with the 27 commits on `origin/master`.
- **Likely rebase work (~1–2 hours):** Only the 8 core/server/model-metadata files above require 3-way conflict inspection (primarily NemoChonk metadata/context flags and `test-backend-ops/gemm.cpp`).
- **Recommendation:** Keep `mistral5-nano-opt7` anchored on `a5377922` for Phase 8 certification stability. Any rebase onto newer upstream `master` should be deferred to a dedicated follow-up branch so `opt7-rc1` remains cleanly reproducible off the certified base commit.
