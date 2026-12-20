# Phase 4 Handoff — `GDP_GDN_R3` Replay Unlock, `2×64K` Coder Showdown vs `qwen4-35b-a3b-coder`, and Local Upstream PR Draft

**Target Campaign**: `mistral5-nano-opt3` (Tracks **`4A → 4B → 4C → 4D`**)
**Starting Baseline**: **`mistral5-nano-opt2-rc1`** (outer repo `main` @ `f5a549a`, tag `mistral5-nano-opt2-rc1`, `llama.cpp` branch `mistral5-nano-opt2` @ `510856e28`, **24 patches** off upstream `a5377922fc65d365f423e58a6999dbbfddbda2bd`)
**Primary Model (Regime B, 100% VRAM `Vulkan1`)**: `/home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`24.90 GiB`) + external MTP `/home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.3 GiB`) + nested `DVM3` profile (`profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin`, via env var **`LLAMA_MTP_DRAFT_VOCAB_MAP`**)
**Comparison Model (Read-Only Reference)**: `qwen4-35b-a3b-coder` (`qwen4-opt19-rc1`, `/home/<user>/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt19-rc1/bin/llama-server`, `UD-Q4_K_XL` + `MTP1207` + `engram-Q8_0` CPU + optional `Looped V22 T3 w=0.20`)
**Key Rule on GitHub PRs**: **DO NOT open any GitHub PR or GitHub Draft PR** (`ggml-org/llama.cpp` enforces a 1-PR-at-a-time limit and drafts count!). All PR audits and drafts stay **local markdown + patch files** under `patches/upstream_candidates/` for operator review.

---

## 1. Certified Starting Baseline (`mistral5-nano-opt2-rc1` @ `f5a549a` / `510856e28`)

| Metric | Phase 2 `opt1-rc1` (`90c8609f0`) | Phase 3 `opt2-rc1` (`510856e28`) | Δ vs Phase 2 |
|---|---:|---:|---:|
| `llama-bench` `pp512 / pp2048 / tg128` (`d=0`, `r=5`, defaults) | `1,913.73 / 2,023.91 / 108.14` | **`1,952.01 / 2,003.59 / 114.17`** (ss `115.6`) | `+2.0% / -1.0% / +5.6%` |
| `llama-bench` `pp512 / pp2048 / tg128` (`d=8192`, `r=5`, defaults) | `1,893.73 / 1,882.95 / 103.87` | **`1,870.39 / 1,853.78 / 108.30`** (ss `111.5`) | `-1.2% / -1.5% / +4.3%` |
| Canonical 5-prompt MTP (`dmax=2, p_min=0.0`, DVM3, `-np 1`) | `142.74 t/s` | **`150.51 t/s`** warm (`147.20` cold) | **`+5.44%`** |
| `Qualify10` (`9/10` PASS) | `147.49 t/s` (peak `173.12`) | **`164.11 t/s`** (peak **`186.85 t/s`**) | **`+11.27%`** |
| Step 1B 16K Hard Gate (`rb8192`, `-np 1`, `temp=0`, `seed=42`) | `14/20` (`6` trunc, `142.25 t/s`) | **`17/20`** (`0` trunc, **`150.61 t/s`**, `med 6/6, hard 3/6, hefix 8/8`) | Ties `MXFP4` HIP (`17/20`) @ **`2.21×` speed** |
| Prompt-lookup `LedgerAccount` code edit | `188.01 t/s` (40-line) | **`238.79 t/s`** (44-line, exact, `462/525` acc) | — |
| GBNF GPU grammar JSON | — | `152.45` greedy / `123.98` prob / `149.97` schema | All valid JSON |
| Hermes `>=4K` prefix anchor (`t2_pm`) | — | **`884.7 → 435.9 ms`** (`4,608/5,133` cached) | **`2.03×` faster** |
| Long-context Needles (`4/4` EXACT PASS) | `52.32 / 130.08 / 47.50 / 120.36 tg` | **`60.36 / 141.91 / 52.56 / 125.20 tg`** (`29K/58K/108K/200K`) | `+15.4% / +9.1% / +10.7% / +4.0%` |
| Warm `p=3` verify step time | `17,855.5 us` | **`13,488.2 us`** | **`−24.46%`** |
| **Gate 1 — VRAM & D3cold** | `1×64K 27,893.1` · `2×64K 28,400.7` | `1×64K` **`27,893.1`** · `2×64K` **`28,399.8`** · `1×256K` **`29,729.1 MiB`** · `0.94 GiB` RSS · `0.0` swap · D3cold `6.0 s` / wake `16.52 s` | **PASS** |
| **Gate 2 — Backend Ops & Parity** | `28,238/28,239` | **`28,238/28,239`** (only pre-existing upstream `MUL_MAT_ID_SHARED(q4_K,n=1,skip=0,bf16)` flake) | **PASS** |
| **Gate 4 — 60-min Guarded Soak** | `1,048` reqs / `+0.347%` drift | **`1,110` reqs**, **`0` errors**, drift **`-0.054%`**, peak VRAM **`27,963.8 MiB`**, RSS `1.38 GiB`, swap **`0.0 MiB`**, idle `57.1 MiB`, `85°C` junc / `281 W` PPT | **PASS** |

---

## 2. Environment & Hard Invariants

1. **Target host:** Local host `GYLF` has **no R9700 GPU and no models**. **ALL commands run on `DISIRI`** via `ssh -o BatchMode=yes disiri '...'`.
2. **Outer repo:** `/home/<user>/Projects/mistral5-nano-r9700-opt` (`origin` `git@github.com:anpao47/mistral5-nano-r9700-opt.git`).
3. **`llama.cpp` repo:** `/home/<user>/Projects/mistral5-nano-r9700-opt/llama.cpp` (base `a5377922fc65d365f423e58a6999dbbfddbda2bd`, `opt2` branch `mistral5-nano-opt2` @ `510856e28`). Create local branch **`mistral5-nano-opt3`** off `510856e28`.
4. **Build rule:** Always `export PATH="$PWD/.venv/bin:$PATH"` before `cmake --build build-vk`.
5. **GPU safety:** Bind test servers to `127.0.0.1:18080`, verify `/sys/class/drm/card1/device/mem_info_vram_used < 524288000` (`500 MiB`) before every GPU run, pass `--device Vulkan1`, never run concurrent GPU jobs. Avoid self-matching `pgrep -f` / `pkill -f` over SSH (use `ps -eo pid,comm,args | grep "[l]lama-server"` or `pkill -x llama-server`).
6. **Never modify:**
   - Existing GGUF model files (`~/Models/mistral5-nano/`, `~/Models/qwen4-35b-a3b/`)
   - `fleet-inference.service` or `/home/<user>/.config/llama-swap/config.yaml`
   - `/home/<user>/Projects/Qwen4_35B_A3B Optimization/` or `/home/<user>/Projects/DISIRI_MODEL_OPTIMIZATION/` (READ-ONLY reference binaries & benchmarks!)
   - `runs/phase0/`, `runs/phase1/`, `runs/phase2/`, `runs/phase3/`, `harness/phase1_hard_quality_gate.py`
   - OS drivers, kernel, firmware
7. **Git / PR safety:**
   - Never push `llama.cpp` to any external upstream remote.
   - **Never create a GitHub PR or GitHub Draft PR** (no `gh pr create`, no `--draft`). Produce local review files only in `patches/upstream_candidates/`.
   - Never commit `bin_base/` directories.
8. **Promotion ceilings:** Peak VRAM `< 32,300 MiB`, `0.0 MiB` swap delta, `100%` `test-backend-ops -b Vulkan1` pass on all modified ops, ABBA benchmarking + `GGML_VK_DISABLE_*` toggle for every kept kernel.

---

## 3. Track 4A — Unlock `GDP_GDN_R3` (`0020`) on Live MTP Replay (`p=3` & `p=4`)

**Why this matters:** In Phase 3 Track 3A-1b (`f994fd6a2`), `GDP_GDN_R3` cut `llama-bench p=3` verify step time from **`18,608 → 17,637.7 us` (`−970 us`, `−5.2%`)**, yet during Track 3C-0 live MTP profiling it fired **`0/32`** times (and was timeboxed). Unlocking it across all 32 GDP layers is the single cleanest remaining decode optimization (`~+4–8 t/s` expected).

### Exact Root-Cause Pointers (`llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp`)
1. **Primary bug (`ggml_vk_build_gdp_gdn_r3_plan`, lines `10179–10223`):**
   - During the forward scan (`lines 10148–10169`), `spv_dst` and `spgb_dst` are assigned from `cpy_v_i` / `cpy_g_i` / `cpy_b_i`, which are intentionally **not** added to `skip_list[]` (because `e.spv_dst = nullptr; e.spgb_dst = nullptr;` at lines `10252–10253` — `MAX_PARAMETER_COUNT == 12`!).
   - **HOWEVER**, line `10190` still puts them in:
     ```cpp
     const ggml_tensor * outs[] = { s_dst, out_dst, spv_dst, spgb_dst };
     ```
   - Then the intervening-node overlap check (`lines 10199–10223`) iterates `k` in `(gi, last_i]`, encounters the **unskipped** `CPY` nodes (`cpy_v_i`, `cpy_g_i`, `cpy_b_i`), sees they overlap `spv_dst`/`spgb_dst` (and/or `gdn->src[7..8]`), and sets `conflict = true` on **every single replay layer (`0/32`)**!
   - Also check `ins[]` vs the unskipped `CPY` nodes writing into `cache_spv_l0` / `cache_spgb_l0` (`gdn->src[7]`, `gdn->src[8]`) while `gdn` reads from them! (Verify ordering: in `gdp_mtp_nodes.txt`, `#103 CPY` writes into `cache_spv_l0 (view)` **after** `#102 GATED_DELTA_NET` reads `pk/pv/pgb` — the kernel must read all `pk/pv/pgb` before any unskipped `CPY` overwrites them, and `outs[]` must only contain `{ s_dst, out_dst }` when `spv_dst`/`spgb_dst` are unskipped.)
2. **Secondary checks to verify against `runs/phase3/track3a/gdp_mtp_nodes.txt`:**
   - `cont_out_i` matcher (`lines 10141–10146`): verify `VIEW` nesting depth of `#109 attn_output-0` (it shows `src=[#102]`, 1 `VIEW` deep before `CONT`, vs 2 `VIEW`s checked).
   - `gdn->src[6..8]` stride checks (`lines 10174–10176`) vs live replay tensors `#95/#96/#97` (`nb=[4,512,12288,552960]`, `[4,256,6144,276480]`, `[4,4,96,8640]`).
   - `ggml_vk_graph_optimize` (`lines 20933–20975`): confirm `dep_anchor` (`last_out_i + 1`) keeps `q_unpad, g_unpad, k_in, v_in, b_in, s_in, src[6..9]` alive without aliasing `PAD`/state buffers, matching the `3C-0` fix (`40a7243ce`).
   - Also check whether `replay` still skips `g_pad_i` (`if (!replay) skip_list[n_skip++] = g_pad_i;`) and whether `cpy_g_i` reads `g_rsh` directly — if `g_pad` stays unskipped, verify zero overhead or whether `g_pad` can be skipped safely.

### Execution & Acceptance Gate (Track 4A)
1. Branch `mistral5-nano-opt3` off `510856e28`; keep changes minimal & clean, strictly behind `GGML_VK_DISABLE_GDP_GDN_FUSE=1`.
2. Verify `test-backend-ops -b Vulkan1 -o GATED_DELTA_NET` → **`105/105 PASS`**.
3. Run perf logger on live MTP `p=3` (`dmax=2`) and `p=4` (`dmax=3`): confirm **`32/32` `GDP_GDN_R3`** dispatches fire (and record exact per-layer us delta vs `13,488.2 us`).
4. Verify **`5/5` exact greedy parity** (`opt3` ON vs `GGML_VK_DISABLE_GDP_GDN_FUSE=1` OFF).
5. Run warm **ABBA** (`A1_OFF / B1_ON / B2_ON / A2_OFF`) on canonical 5-prompt MTP (`-np 1`, `dmax=2` and `dmax=3`) and `Qualify10`. Re-check whether `dmax=3` flips ahead of `dmax=2` once `GDP_GDN_R3` fires `32/32`!
6. If net positive + exact parity: commit as patch `0025` on `mistral5-nano-opt3`. If neutral/regressing: cleanly revert and document findings in `PHASE4_REPORT.md`, then continue Track 4B on `510856e28`.

---

## 4. Track 4B — Concurrent `2×64K` Coder Qualification & Head-to-Head vs `qwen4-35b-a3b-coder` (`opt19-rc1`)

**Goal:** Decide objectively whether **`mistral5-nano` (`2×64K`)** beats **`qwen4-35b-a3b-coder` (`opt19-rc1`, `2×64K`)** as the daily `2×64K` coding server on DISIRI's R9700 — across **latency/ITL under concurrency**, **multi-turn Hermes caching**, **code editing speed**, and **coding accuracy**.

### 4.1 Target `mistral5-nano` `2×64K` Profile
```bash
LLAMA_MTP_DRAFT_VOCAB_MAP=/home/<user>/Projects/mistral5-nano-r9700-opt/profiles/draft_vocab_nemochonk_dvm3_32k_64k_128k.bin \
LD_LIBRARY_PATH=/home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin \
/home/<user>/Projects/mistral5-nano-r9700-opt/build-vk/bin/llama-server \
  -m /home/<user>/Models/mistral5-nano/ud-iq2-xxs/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf \
  --device Vulkan1 --split-mode none -ngl 999 --fit off \
  -c 131072 -np 2 -ctk q8_0 -ctv q8_0 --no-kv-unified \
  --load-mode none --jinja -fa on -b 512 -ub 512 \
  --no-context-shift --cache-reuse 0 \
  -md /home/<user>/Models/mistral5-nano/mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -ngld 999 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 \
  --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 14 \
  --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2 \
  --spec-draft-batch-slots 1 --spec-draft-batch-n 2 \
  --prefill-itl-target-ms 100 --prefill-itl-min-chunk 256 \
  --backend-sampling \
  --reasoning-budget 8192 --reasoning-budget-message "\nThinking budget reached. Provide the final answer now.\n" \
  --host 127.0.0.1 --port 18080
```
*(Also run a quick ablation toggling `--spec-draft-batch-n {1,2}` and `-b/-ub {512,1024}` if ITL or dual-32K throughput has easy headroom; keep VRAM `< 32,300 MiB` and `0.0 MiB` swap.)*

### 4.2 Certified `qwen4-35b-a3b-coder` (`opt19-rc1`) Reference Baselines (READ-ONLY)
Source root: `/home/<user>/Projects/Qwen4_35B_A3B Optimization/` (exact scripts — copy or invoke read-only with `--port 18080` and write outputs strictly into `runs/phase4/track4b/`!).

| Benchmark | Script (Read-Only) | Qwen4 `opt19-rc1` Certified Baseline | Result JSON |
|---|---|---|---|
| **Concurrent `2×64K` ITL** | `scripts/bench_concurrent_itl.py` | `idle_32k`: **`4,204.9 pp / 183.6 tg`** (`p99 15.67 ms`) · `concurrent_16k` slot0: **`162.81 t/s`** (`p99 115.78 ms`, `0` stalls `>200ms`) · `concurrent_32k` slot0: **`147.67 t/s`** (`p99 115.95 ms`, `0` stalls `>200ms`) · `dual_32k`: **`18.371 s`** (`117.97 / 158.90 t/s`) | `runs/phase19_opt19/19e/gate3_concurrent_itl.json` |
| **Structured Planning + HumanEvalFix-40** | `scripts/bench_structured_planning_bugfix.py` | **`v22_t3_w020`:** **`39/40 (97.5%)`** (`planner 19/20, hefix 20/20`) @ **`91.21 t/s`** (`266.0 s`) · **`t1`:** **`37/40 (92.5%)`** (`17/20, 20/20`) @ **`142.50 t/s`** (`153.8 s`) | `runs/phase17_opt17/17b3/structured_planning_bugfix_40.json` |
| **Qwen4 `Qualify10`** | `harness/qwen4_eval.py` | **`t1`:** **`10/10`** @ **`221.19 t/s`** mean (`203.99` agg, `14.662 s`, `1.2032 Wh`) | `runs/phase19_opt19/19e/gate3_q10_t1_mtp1207.json` |
| **Code-Edit Prompt-Lookup (`max=22`)** | `scripts/bench_code_edit_spec.py` | **`224.51 → 622.11 t/s`** (`+177.1%`, bit-exact; `py_file_edit 662.23 t/s`) | `runs/phase19_opt19/19e/gate3_code_edit_spec_max22.json` |
| **Hermes Multi-Turn Prefix Cache** | `scripts/bench_hermes_cache.py` | `cold_8k`: `2,064.3 ms` (`~3,959 pp`) · `sys_mutation` (`7,680/8,192` hit): **`251.4 ms`** · `aux_isolation` + `mixed_depth` PASS | `runs/phase19_opt19/19e/gate3_hermes_v22_mixed.json` |
| **LCB v6 40-problem (Bo4 / repair)** | `scripts/bench_lcb_aime_paired.py` | `UD-Q4` `t1` `pass@1`: **`23/40 (57.5%)`** (`bo4+repair 28+/40`); adaptive `1x→2x`: `18/40 (45.0%)` single | `runs/phase18_opt18/18b2/bo4_repair_codet_udq4_4x32k_lcb40.json` |

### 4.3 Head-to-Head Suite to Run in Track 4B
Run **all** of these on `mistral5-nano` **`2×64K`** (saving to `runs/phase4/track4b/`):
1. **`bench_concurrent_itl.py`** (adapted port `18080`, `model=nemochonk`, exact same `idle_32k`, `concurrent_16k`, `concurrent_32k`, `dual_32k` workload + needle check + VRAM/RSS/swap/ITL p50/p95/p99/max/stalls `>200ms`).
2. **`bench_structured_planning_bugfix.py`** (`40` tasks: 20 agentic planner + 20 HumanEvalFix — exact comparison vs Qwen4 `39/40` / `37/40`).
3. **`qwen4_eval.py` (`qualify10`)** (exact Qwen4 10-task suite vs Qwen4 `10/10 @ 221.19 t/s`).
4. **`bench_code_edit_spec.py`** (exact Qwen4 edit fixtures, comparing `mistral5-nano` `lookup_min=12, lookup_max=14` vs Qwen4 `622.11 t/s`; also test `lookup_max=22` if supported by `0015`!).
5. **`bench_hermes_cache.py`** (multi-turn `>=4K` prefix cache, system mutation, aux isolation vs Qwen4 `251.4 ms`).
6. **`Step 1B 16K` (`harness/phase1_hard_quality_gate.py`) — Run `qwen4-35b-a3b-coder` (`v22_t3_w020` AND/OR `t1`)!**
   - `mistral5-nano` already scored **`17/20`** (`med 6/6, hard 3/6, hefix 8/8`, `150.61 t/s`, `0` trunc, `4.52 GiB` RSS).
   - Launch `qwen4-35b-a3b-coder` read-only on `127.0.0.1:18080` using its exact production command from `/home/<user>/.config/llama-swap/config.yaml` (frozen `qwen4-opt19-rc1` binary, existing GGUFs — **never modify!**) and run `Step 1B 16K` so both models have an **exact apples-to-apples** `LCB-Med / LCB-Hard / HEFix` score! (Re-run `mistral5-nano` `Step 1B 16K` too if Track 4A changed code.)
7. *(Optional if time permits after #1–#6):* Single-shot `pass@1` on `LCB40` for `mistral5-nano` vs Qwen4 `23/40 (57.5%)`.

**Deliverable:** Head-to-head scorecard table + clear recommendation (`mistral5-nano 2×64K` vs `qwen4-35b-a3b-coder 2×64K` vs task-routed dual-model setup) including VRAM, **host RAM** (`~1–5 GiB` for Mistral 5 Nano vs `~22 GiB`+ engram for Qwen4!), swap, prefill, single/dual decode, ITL p99, and coding accuracy.

---

## 5. Track 4C — Upstream Patch Audit & Local PR Draft (NO GitHub PR / NO GitHub Draft!)

**Hard Constraint:** `ggml-org/llama.cpp` limits contributors to **1 open PR at a time (including drafts)**. **Do NOT run `gh pr create` or push to any upstream remote.** Everything stays local in `patches/upstream_candidates/`.

### 5.1 Pre-Audit Map of Current 24 Patches (`0001..0024`)
Cross-reference against `/home/<user>/Projects/Qwen4_35B_A3B Optimization/patches/upstream_candidates/` (read-only — already contains PR drafts `01..09`!):
- **Already Upstream (`a5377922fc`):** `0001` (PR `#35102`), `0002` (PR `#35176`) — verify no follow-up needed.
- **Already in Qwen4 `upstream_candidates/`:** `0003` (`01`), `0004` (`05`), `0005` (`07`), `0006` (`08`), `0015` (`06`) — note overlap & do NOT duplicate!
- **New `mistral5-nano` Upstream Candidates to Audit & Rank:**
  - **Tier 1 (High-value, clean, general-purpose — top PR #1 candidates):**
    * **`0022` (`bdd318305`) — 2-pass parallel `argmax_f32` for large vocab rows (`vulkan`)**: Pure bug/perf fix (~**105× kernel speedup** on `262K` vocab, `3 × 818 → 3 × 7.76 us`, **`+3.74%` live MTP**), zero model-specific logic, affects *every* large-vocab model on Vulkan (`Mistral`, `Gemma`, `Qwen`, etc.), tiny self-contained diff (`argmax_p1.comp`, `argmax_p2.comp`, `ggml-vulkan.cpp`).
    * **`0021` (`66aa6c52b`) — Keep `--backend-sampling` active with `--reasoning-budget` until `FORCING`**: Clean universal bug/perf fix in `common/sampling.cpp` benefiting *every* reasoning model on Vulkan/CUDA/Metal that combines `--reasoning-budget` + `--backend-sampling`.
    * **`0011` (`27b8b087c`) — Rectangular `128×64` `GATED_DELTA_NET` support (`vulkan`)**: General op correctness/support fix.
  - **Tier 2 (RDNA4 / NemoChonk-specific — larger or narrower scope):**
    * `0012 + 0018` (Wave32 IQ MoE down-sum + clamped `ReLU^2`, must include `ctx->num_additional_fused_ops == 0` guard)
    * `0013` (Wave32 decode `LIGHTNING_INDEXER`)
    * `0014` (Single-WG fused probabilistic sampler)
    * `0010 + 0024` (3-stream HC read+RMSNorm + unrolled `n_embd=3072`)
    * `0019 + 0023` (`GDP_QKV_CONV_SILU` fusion)
    * `0020` (+ `0025` if unlocked in 4A: `GDP_GDN_R3` fusion)
    * `0007`, `0008`, `0009` (external MTP borrow / KV-only / DVM3 — check NemoChonk specificity & Qwen4 `09` overlap)
    * `0016` (GPU-assisted grammar sampling), `0017` (Hermes `>=4K` prefix anchor)

### 5.2 Execution Steps (Track 4C)
1. Fetch latest `ggml-org/llama.cpp` `master` read-only (check remote URL first — do NOT push; inspect if any of `0001..0025` already landed upstream!).
2. Write **`patches/upstream_candidates/PR_AUDIT.md`**: complete table covering all 24 (or 25) patches — upstream status, Qwen4 overlap, diff size/risk, generality, recommended PR queue order (1 PR at a time!).
3. Select the **#1 standalone PR candidate** (expected: **`0022` parallel `argmax_f32`** or **`0021` `--reasoning-budget` + `--backend-sampling`**, confirm by diff cleanliness and whether upstream `master` still lacks it).
4. In an isolated temp worktree `/tmp/upstream_pr_verify` at latest upstream `master`:
   - Rebase/apply candidate patch cleanly (`git apply --check` + `git am`).
   - Build clean Release Vulkan binary (`-DGGML_VULKAN=ON`, `export PATH="$PWD/.venv/bin:$PATH"`).
   - Run targeted `test-backend-ops -b Vulkan1` (e.g., `-o ARGMAX` `10/10` or sampling parity tests).
   - Run clean upstream-master ABBA microbenchmark (`OFF` vs `ON`, e.g., `argmax_f32 m=262144` + live throughput) so PR numbers are measured strictly against *upstream master*, not our forked tree!
   - Remove `/tmp/upstream_pr_verify` cleanly after capturing results.
5. Save local review deliverables (NEVER push or open a GitHub PR!):
   - `patches/upstream_candidates/01-<slug>.patch` (exact `format-patch` output against upstream `master` SHA)
   - `patches/upstream_candidates/PR_DRAFT_01.md` (ready-to-paste GitHub PR title, summary, motivation, design, files changed, upstream-master verification & benchmark table, AI-assistance/testing disclosure checklist matching `llama.cpp` contributing guidelines)
   - *(Optional)* `02-<slug>.patch` + `PR_DRAFT_02.md` for the #2 queued candidate once PR #1 merges.

---

## 6. Track 4D — Certification Delta, Report, Manifest, Commit & Cleanup

1. If Track 4A keeps **`0025`**:
   - Run certification delta (`Gate 1` `1×64K`/`2×64K` VRAM+swap, `Gate 2` full `test-backend-ops -b Vulkan1` + toggle parity, `Gate 3` `llama-bench r=5` + `canon5` + `Qualify10`).
   - Re-export `patches/0001..0025*.patch` off `a5377922fc65d365f423e58a6999dbbfddbda2bd` and verify clean sequential `git am` replay producing a byte-identical tree.
   - Tag & push annotated tag **`mistral5-nano-opt3-rc1`**.
   - *(If Track 4A reverts `0025`, keep `mistral5-nano-opt2-rc1` at `510856e28` / 24 patches untouched.)*
2. Write **`handoff/PHASE4_REPORT.md`** (Track 4A outcome, Track 4B full `2×64K` head-to-head table vs `qwen4-35b-a3b-coder` + clear coder routing verdict + updated proposed **unapplied** `llama-swap`/LiteLLM/Hermes diff, Track 4C upstream audit summary + PR #1 draft link).
3. Write **`runs/phase4/MANIFEST.json`** (matching `runs/phase3/MANIFEST.json` schema).
4. Commit & push `origin main` (never push `llama.cpp` to upstream remotes; never commit `bin_base/` or huge logs).
5. Confirm `card1` VRAM `< 500 MiB`, no stray `llama-server` processes, and `/home/<user>/.config/llama-swap/config.yaml` + `fleet-inference.service` + Qwen4 dirs untouched.
6. Present final summary with: `GDP_GDN_R3` verdict, `2×64K` coder recommendation vs `qwen4-35b-a3b-coder`, and pointer to `patches/upstream_candidates/PR_DRAFT_01.md` + `<!-- GOAL_COMPLETE -->`.
