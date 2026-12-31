# Hermes Agent Live Deployment & Orchestration Guidelines

Production guidelines for serving **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (`GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf`, `31.38 GiB`) on an **AMD Radeon AI PRO R9700 (`32 GiB` GDDR6, Mesa RADV `Vulkan1`)** behind `llama-swap`, LiteLLM, and **Hermes Agent**.

- **Currently LIVE:** **`mistral5-nano-opt18-rc3`** (`llama.cpp` build `13716`, `78` patches in [`patches/opt18/`](patches/opt18/), `--spec-ngram-mod-n-max 3`).
- **Certified Ready for Promotion:** **`mistral5-nano-opt19-rc1`** (`llama.cpp` build `13718`, `80` patches in [`patches/opt19/`](patches/opt19/), recommended `--spec-ngram-mod-n-max 6` — see [`handoff/PHASE21_REPORT.md`](handoff/PHASE21_REPORT.md) for the unapplied promotion diff and full Gate 1–4 certification).

All hostnames, API keys, and local paths below use placeholders.

---

## 1. Architecture Overview

```text
Hermes Orchestrator (main agent)
  └─ delegate_task ──> Hermes worker profiles (coder | reviewer-heavy)
                         └─ OpenAI API (chat_completions)
                              └─ Local LiteLLM Proxy (http://127.0.0.1:4000/v1)
                                   └─ llama-swap (http://<DISIRI_HOST>:8000/v1)
                                        └─ llama-server (mistral5-nano-opt18-rc3, Vulkan1, 1×96K)
```

> [!IMPORTANT]
> **`mistral5-nano-opt18-rc3` (Patch `0078`) is mandatory for Hermes multi-turn tool calling.**
> Earlier builds (`opt15-rc1` through `opt18-rc2`) hit a pre-existing upstream `llama.cpp` Vulkan shader defect in `soft_max_large2.comp` and `soft_max_large3.comp` when Hermes omitted per-request sampling overrides and fell back to GGUF defaults (`temp=1.0`, `top_p=1.0`, `min_p=0.005`, `top_k=0`) with `--backend-sampling`. The broken workgroup max-reduction produced `NaN` softmax values and injected token ID `262143` (`'・ベ'`) into reasoning text and tool arguments on Turn 1. Patch `0078` fixes both shaders cleanly (`0` corruptions across `10/10` + `225`-check multi-turn tool-calling soak). See [`handoff/DIAGNOSTIC_HANDOFF_OPT18_RC2_TOKEN_CORRUPTION.md`](handoff/DIAGNOSTIC_HANDOFF_OPT18_RC2_TOKEN_CORRUPTION.md) for the full root-cause analysis.

---

## 2. Live `llama-swap` / `llama-server` Configuration

### Production Hermes Profile (`1×96K`, Single Slot — LIVE)

```yaml
# ~/.config/llama-swap/config.yaml
healthCheckTimeout: 300
logLevel: info
apiKeys:
  - <LLAMA_SWAP_API_KEY>

models:
  mistral5-nano-max:
    ttl: 600
    aliases:
      - mistral5_nano_opt18_rc3_iq2s_2x64k
      - mistral5_nano_opt18_rc2_iq2s_2x64k
      - mistral5_nano_opt18_iq2s_2x64k
      - mistral5_nano_opt17_iq2s_2x64k
      - mistral5_nano_opt16_iq2s_2x64k
      - mistral5_nano_opt15_iq2s_2x64k
    env:
      - LD_LIBRARY_PATH=/path/to/builds/mistral5-nano-opt18-rc3/bin
      - GGML_VK_MAX_CACHED_GRAPHS=16
    cmd: >-
      /path/to/builds/mistral5-nano-opt18-rc3/bin/llama-server
      -m /path/to/models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf
      --alias mistral5-nano-max
      --device Vulkan1
      --split-mode none
      -ngl 999
      --fit off
      -c 98304
      -np 1
      -ctk q8_0
      -ctv q8_0
      --no-kv-unified
      --load-mode none
      --jinja
      -fa on
      -b 1024
      -ub 1024
      --no-context-shift
      --cache-reuse 0
      --cache-ram 0
      --slot-prompt-similarity 0.50
      --prefill-itl-target-ms 80
      --prefill-itl-min-chunk 32
      --backend-sampling
      --spec-type ngram-mod
      --spec-ngram-mod-n-min 2
      --spec-ngram-mod-n-max 3
      --spec-ngram-mod-n-match 12
      --reasoning-budget 4096
      --reasoning-budget-message "Thinking budget reached. Provide the final answer now."
      --metrics
      --no-webui
      --no-webui-mcp-proxy
      --host 127.0.0.1
      --port ${PORT}
```

### Live `1×96K` Hermes Profile vs Certified `2×64K` / Hard-Eval Profile

| Setting | Live Hermes Production (`1×96K`) | Certified Dual-Slot / Hard-Eval (`2×64K`) | Why It Differs |
| :--- | :---: | :---: | :--- |
| `-c / -np` | `-c 98304 -np 1` | `-c 131072 -np 2` | `1×96K` gives a single coding/review agent 96K uninterrupted context with `0.0 MiB` swap and zero cross-slot KV contention; use `2×64K` when serving two concurrent slots. |
| `--reasoning-budget` | `4096` | `16384` | `4096` keeps interactive multi-turn tool-calling turns fast and bounded. Track 18B proved `16384` maximizes standalone reasoning accuracy (`86/90 = 95.56%` AIME 2025 + LCB v6, `p99 = 176.71 s`, `0` truncations) when offline depth outweighs turn latency. |
| `--spec-type` | `ngram-mod` (`2/3/12`, `rs_replay=true`) | `none` *(default)* or `ngram-mod` (`2/3/12` / `4/12/16`) | `mod_nm12_m3` boosts code edits **`+68%`** (`244 t/s`, `97%+` acceptance) for only `~30 MiB` extra VRAM. Use `--spec-type none` if zero overhead on non-repetitive text (`canon5`) is preferred. |
| `GGML_VK_MAX_CACHED_GRAPHS` | `16` | `16` (or default `256` with patch `0077` reaping) | Caps Vulkan captured-graph cache memory across dynamic tool-calling shapes so VRAM stays flat over long sessions (`-305.8 MiB` peak vs `opt18-rc1`). |

### Critical Flag Rationale

- **`--no-kv-unified --cache-reuse 0 --cache-ram 0 --slot-prompt-similarity 0.50` (with Patch `0017`):** Enables the static system+tools prefix anchor checkpoint (`>= 99%` warm hit rate, `~67–80 ms` warm TTFT) while keeping host RAM paging at zero.
- **`--load-mode none` (with Patch `0003` + `opt15` async-upload skip):** Avoids Linux page-cache thrash and eliminates the `+1.3 GiB` transient Vulkan load VRAM spike.
- **`--prefill-itl-target-ms 80 --prefill-itl-min-chunk 32` (with Patch `0069`):** Busy-only prefill EWMA scheduler keeps inter-token latency bounded (`p99 ~65 ms`, `0` stalls `> 200 ms`) whenever concurrent slots are active.
- **`--backend-sampling --jinja`:** Keeps full-vocab (`262,144`) sampling on GPU (fast and lossless with patch `0078`) and renders OpenAI `tools` schemas natively.
- **`--no-context-shift`:** Prevents silent context truncation/corruption during long multi-turn agent sessions.

---

## 3. LiteLLM Proxy Configuration

```yaml
# ~/stack/litellm/config.yaml (relevant stanzas)
model_list:
  - model_name: disiri-coder
    litellm_params:
      model: openai/mistral5-nano-max
      api_base: http://<DISIRI_HOST>:8000/v1
      api_key: os.environ/DISIRI_API_KEY
      timeout: 300
      max_tokens: 24576
      additional_drop_params: ["reasoning_effort"]

  - model_name: disiri-reviewer-heavy
    litellm_params:
      model: openai/mistral5-nano-max
      api_base: http://<DISIRI_HOST>:8000/v1
      api_key: os.environ/DISIRI_API_KEY
      timeout: 300
      max_tokens: 24576
      additional_drop_params: ["reasoning_effort"]

router_settings:
  routing_strategy: least-busy
  num_retries: 0
  retry_after: 5
  allowed_fails: 5
  cooldown_time: 10
  timeout: 360
  retry_policy:
    RateLimitErrorRetries: 0
    TimeoutErrorRetries: 0
    ServiceUnavailableErrorRetries: 0
    BadRequestErrorRetries: 0
    AuthenticationErrorRetries: 0
  fallbacks: []

general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  disable_spend_logs: true

litellm_settings:
  drop_params: true
  modify_params: true
  request_timeout: 360
```

Why these proxy settings matter:
- **`additional_drop_params: ["reasoning_effort"]`:** Prevents client-sent `reasoning_effort` fields from conflicting with the server's fixed `--reasoning-budget` flag.
- **`fallbacks: []` and `num_retries: 0` (fail closed):** Ensures coding and heavy-review delegations fail loudly instead of silently retrying or degrading onto a smaller/different model family.
- **`max_tokens: 24576` and `timeout: 300` (router `360`):** Provides ample answer headroom even when running the offline `--reasoning-budget 16384` profile (`p99 = 176.71 s`).

---

## 4. Hermes Worker Profiles

Both profiles target `mistral5-nano-max` via the local LiteLLM proxy with `context_length: 98304` and offload session compaction to a separate lightweight model (`baki-compress`) so compaction never steals the `1×96K` slot or evicts the active session's KV cache.

### `coder` (Primary Heavy Engineer — Local RW Workspace)

```yaml
model:
  provider: custom
  default: disiri-coder
  base_url: http://127.0.0.1:4000/v1
  api_key: <LITELLM_MASTER_KEY>
  api_mode: chat_completions
  context_length: 98304
agent:
  max_turns: 90
  disabled_toolsets: []
terminal:
  backend: local
  cwd: /path/to/workspace
  timeout: 240
compression:
  threshold: 0.72
  prepare_ahead: false
  proactive_prune_min_result_chars: 3500
auxiliary:
  compression:
    provider: custom
    model: baki-compress # lightweight aux model (max_tokens: 4096, low reasoning)
    base_url: http://127.0.0.1:4000/v1
    max_concurrency: 1
```

### `reviewer-heavy` (Cross-Family Heavy Reviewer — Read-Only SSH Sandbox)

```yaml
model:
  provider: custom
  default: disiri-reviewer-heavy
  base_url: http://127.0.0.1:4000/v1
  api_key: <LITELLM_MASTER_KEY>
  api_mode: chat_completions
  context_length: 98304
agent:
  max_turns: 90
  disabled_toolsets: []
terminal:
  backend: ssh
  ssh_host: 127.0.0.1
  ssh_user: hermes-reviewer # kernel-enforced read-only ACL on workspace
  ssh_port: 22
  ssh_key: /path/to/id_ed25519_hermes_reviewer
  cwd: /path/to/workspace
  timeout: 240
compression:
  threshold: 0.72
  prepare_ahead: false
  proactive_prune_min_result_chars: 3500
auxiliary:
  compression:
    provider: custom
    model: baki-compress
    base_url: http://127.0.0.1:4000/v1
    max_concurrency: 1
```

**Why `prepare_ahead: false` and `auxiliary.compression` offload matter:**
- Setting `compression.threshold: 0.72` with `prepare_ahead: false` avoids speculative background compaction while a coding turn is active.
- Routing compaction through a dedicated auxiliary model (`max_concurrency: 1`, `max_tokens: 4096`, low reasoning) keeps the single `1×96K` R9700 slot exclusively for the active coding or review worker.

---

## 5. Live Fleet Orchestration & Delegation Guidelines

### Single-Slot Concurrency Rule
- `coder` and `reviewer-heavy` share the single `mistral5-nano-max` **`1×96K` slot** on the R9700 (`0.0 MiB` swap).
- **Never dispatch `coder` and `reviewer-heavy` concurrently.** Run at most **1 active R9700 worker** at a time.
- Set the parent orchestrator's `delegation.max_concurrent_children: 2` only when pairing **1 R9700 worker + 1 worker on a separate GPU** (e.g., overlapping a read-only audit on the other GPU with the next coding slice).

### Contract-First Fan-Out
- Before launching parallel workers across services (API, worker, frontend), lock exact HTTP paths, request/response field names, env vars, error codes, and auth/session contracts in a concise `docs/CONTRACTS.md` (`<= 150` lines).
- Require every parallel worker to read `docs/CONTRACTS.md` first to prevent cross-service drift.

### Tight Slice Sizing & File Ownership
- Keep code/test slices tight (**`<= 3` files per delegation**) so workers stay comfortably under context-compression thresholds and turn limits.
- When a task integrates across many existing modules or a large spec (`> 20 KB`), pre-extract the exact needed API signatures into the task `context`.
- Assign explicit, non-overlapping owned paths to each parallel worker.
- **Forbid parallel writers from running `git add` / `git commit`** in the same repo (avoids `.git/index.lock` races); serialize checkpoint commits between waves.
- Dispatch version-bump / packaging / commit passes as a separate short mechanical slice.

### Turn Pacing & Completion Discipline (`max_turns: 90`)
- **Checkpoint by call 40**, **stop discovery by 60**, **verify and close owned resources by 75**, **report by 80**.
- Track an `ID -> evidence -> verdict` ledger in parent context outside compressed child history; reissue only missing IDs.
- Treat `exit_reason=max_iterations` or any missing assigned ID as **incomplete**, even if child status reports `completed`.
- Avoid unexpanded `{var}` / `<var>` placeholders in `delegate_task` goals (use `:id` notation instead).
- Bail cleanly with partial progress after 2–3 failed/blocked attempts instead of burning the remaining turn budget.
- Capture and report exact exit codes; never mask failures through pipes (e.g., `| tail`).
- If a worker stops mid-flight, inspect `git status`, `Files it changed`, and `Checks it ran` before re-dispatching so completed work is not redone.

### Cross-Family Review & Read-Only Verification
- Always pair coder and reviewer across **different model families**:
  - `coder` (Mistral 5 Nano) → audited by a lightweight/different-family reviewer.
  - Lightweight-model diffs → audited by **`reviewer-heavy`** (Mistral 5 Nano).
- Coders own writing tests and running full builds/test suites until green.
- Reviewers own adversarial static audit plus targeted independent verification tests / `/tmp` reproducers (never editing repo files). For suites that write inside the repo tree, `reviewer-heavy` clones into a disposable `/tmp` directory with `git clone --no-hardlinks` and cleans it up on exit.

### Diagnostic & Rollback Hygiene
- **During inference-anomaly triage:** preserve live backend state read-only (collect transcripts and redacted configs without restarting the server or sending extra completions) so shared ngram tables, graphs, and caches remain intact for root-cause analysis.
- **Keep prior frozen builds** (`opt17-rc1`, `opt18-rc1`, `opt18-rc2`, `opt18-rc3`, `opt19-rc1`) on disk for instant rollback by reverting `LD_LIBRARY_PATH` and `cmd` in `llama-swap`.
- **Phase 21 `opt19-rc1` promotion recommendation (`1×96K`):**
  - Switch `LD_LIBRARY_PATH` / binary path from `opt18-rc3` to `opt19-rc1` and bump `--spec-ngram-mod-n-max` from `3` to `6` (`n=7` verify batch stays inside `<= 8`-token Vulkan fast paths; `+115.3%` / `2.15×` agg on Hermes numbered edits, `283.40 t/s` clean code edits, `9.70×` Turn-3 canonical replay speedup).
  - Run post-load pre-warming after server load/restart to cut cold Turn-1 TTFT from `~3.66 s` to `~69 ms` (`99.76%` hit):
    ```bash
    python3 scripts/phase21_prewarm_hermes.py --base-url http://<DISIRI_HOST>:8000/v1 --model mistral5-nano-max --api-key-env LLAMA_SWAP_API_KEY
    ```
- **Zero-rebuild runtime kill switches** for instant isolation:
  - `LLAMA_SERVER_DISABLE_SHADOW_NGRAM=1` — disables line-number-stripped shadow indexing for `ngram-mod` (`opt19-rc1` patch `0079`)
  - `LLAMA_SERVER_DISABLE_CANONICAL_MSG_CACHE=1` — disables canonical assistant `tool_calls[].function.arguments` replay cache (`opt19-rc1` patch `0080`)
  - `LLAMA_SERVER_DISABLE_DRAFTLESS_SPEC_OPT=1` — disables draftless `ngram-*` `rs_replay`
  - `GGML_VK_DISABLE_GRAPH_RETIRE_STALE=1` — disables stale captured-graph reaping (patch `0077`)
  - `GGML_VK_DISABLE_LMHEAD_SCREEN=1` — disables coarse-to-fine `lm_head` screening
  - `GGML_VK_DISABLE_INDEXER_K_QUANT=1` — disables Wave32 `Q8_0` `LIGHTNING_INDEXER` (patch `0073`)
  - `GGML_VK_DISABLE_GDN_REPLAY_FUSE=1`, `GGML_VK_DISABLE_GDN_WAB_FUSE=1`, `GGML_VK_DISABLE_GDN_EPILOGUE_FUSE=1` — disables GDN fusions
  - `LLAMA_SERVER_DISABLE_ITL_OPT=1` — disables busy-only prefill ITL EWMA scheduler (patch `0069`)
