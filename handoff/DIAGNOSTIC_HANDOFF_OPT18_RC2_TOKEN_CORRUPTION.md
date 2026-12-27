# Diagnostic Handoff — `opt18-rc2` Token Corruption Under Hermes Multi-Turn Tool Calling

**Date:** 2026-12-26 (EST)
**Status:** RESOLVED — fixed in `mistral5-nano-opt18-rc3` (build `13716`, commit `d8219bc20`, Patch `0078`) and promoted live on DISIRI.
**Target build:** `mistral5-nano-opt18-rc2` (build `13715`, commit `469cb9f47`), promoted live with `mod_nm12_m3` (`ngram-mod`, `rs_replay=true`).
**Evidence sources (read-only):**
- `/home/<user>/.hermes/cache/delegation/live/deleg_b694652e/task-0.log`
- `/home/<user>/.hermes/cache/delegation/live/deleg_5d872dff/task-1.log`
- `/home/<user>/.hermes/profiles/coder/config.yaml`
- `/home/<user>/stack/litellm/config.yaml`
- `/home/<user>/workspace/mistral5-nano-opt/handoff/PHASE20_REPORT.md`
- `/home/<user>/workspace/mistral5-nano-opt/runs/phase20/gate4/gate4_soak_opt18_rc2_mod_nm12_m3.json`
- One unauthenticated read-only `GET http://<DISIRI_HOST>:8000/v1/models` (see §4.4 — returned HTTP 401; no credentials were used or recorded).

> Secrets are redacted throughout. No `api_key`, `master_key`, or token values are reproduced; only `os.environ/...` references and `[REDACTED]` placeholders appear.

---

## 1. Incident Summary & Timeline

| Time (EST, 2026-12-26) | Event |
|---|---|
| ~19:42 | `PHASE20_REPORT.md` finalized. `opt18-rc2` promoted live with `mod_nm12_m3`, `GGML_VK_MAX_CACHED_GRAPHS=16` (per `PHASE20_REPORT.md` §10; manifest `created_utc: 2026-12-26T23:40:48Z`). |
| 20:13:24 | `deleg_b694652e` / `task-0` dispatched (`disiri-coder` → `mistral5-nano-max`). **Failed.** 13 `api_calls` per dispatch metadata, `112.73s`. Corruption present from the **first** `think`/`assistant`/`tool` turn (20:13:52). No edits made. |
| 20:20:19 | `deleg_5d872dff` / `task-1` dispatched. **Failed.** 11 `api_calls` per dispatch metadata, `17.11s`. Corruption present from the **first** turn (20:20:24). No edits made. |
| (same period) | BAKI `glimmer-1.5-30b` succeeded 3/3 on the exact same tasks. |

Both failures ran at `c=1` concurrency on DISIRI — **only one DISIRI worker was active during each run**; the sibling worker was on BAKI. Concurrency / cross-slot contamination is therefore **not** required to explain either failure. Both runs produced only `status=completed` (Hermes-level completion), not task success: zero owned files were edited, no tests were run, and both final summaries describe blocked/corrupted tool arguments.

**Headline finding:** Turn 1 is already corrupted in *both* runs. This rules out "clean first turn, corruption only after tool-result continuation / KV reuse" as the primary explanation for these two incidents. The trigger, if any, is present in the initial request itself (system prompt + tool schema + Jinja rendering + first generation), or in a state already present before the first token (e.g. a poisoned shared ngram table / cached graph / recurrent state left by prior traffic). See §5.

---

## 2. Active Deployment Context (`opt18-rc2`)

From `PHASE20_REPORT.md` §10:

| Field | Value |
|---|---|
| Tag | `mistral5-nano-opt18-rc2` |
| Upstream base SHA | `cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4` |
| Final `HEAD` SHA | `469cb9f474d84fa9935f2cc32e6a779f0964cbe8` |
| Verified `tree_sha` | `d0cbd8fff52d1ae4fe84e354941516bace8d99f6` |
| Version string | `version: 1.2.0-dev (build 13715, commit 469cb9f47)` (no `-dirty`) |
| Patch stack | `patches/opt18/` — **77** patches, `0001..0077` |
| Frozen dir (DISIRI) | `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt18-rc2/bin` |
| Manifest | `runs/phase20/opt18_rc2_freeze_manifest.json` |
| `llama-server` SHA-256 | `7233dbcff77f8a2fbbc680130b9d16bd05044fe1fc470941bc3896bc2e3a8fb0` |
| `libggml-vulkan.so.1.3.0` SHA-256 | `586d48691eafc59c9c8e50fdc6d1effa80e4961fd7331af15bb6f12a6df8baf5` |

### Live flags (DISIRI, `http://<DISIRI_HOST>:8000`)

- Model: `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S-TrimR1-WabQ8.gguf` (`31.38 GiB`), `-c 131072 -np 2 -ctk q8_0 -ctv q8_0` (`2×64K`), `--no-kv-unified`, `--cache-reuse 0 --cache-ram 0`, `--slot-prompt-similarity 0.50`
- `--jinja`, `--backend-sampling`, `--reasoning-budget 16384`
- Spec: `--spec-type ngram-mod --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 3 --spec-ngram-mod-n-match 12` (`mod_nm12_m3`), with draftless `rs_replay=true` (patch `0075`)
- Env: `GGML_VK_MAX_CACHED_GRAPHS=16`
- Top alias: `mistral5_nano_opt18_rc2_iq2s_2x64k` (previous aliases retained)

### Recent patches relevant to this incident

| Patch | Change | Kill switch |
|---|---|---|
| `0073` (`ad7ed4c1a`) | Wave32 Q8_0 decode `LIGHTNING_INDEXER`, coalesced loads | `GGML_VK_DISABLE_INDEXER_K_QUANT=1` |
| `0074` (`93934efed`) | GDN `WAB_FUSED` sync/overlap, epilogue `skip_nodes` guard, `rs_replay` t=1 fusions | `GGML_VK_DISABLE_GDN_REPLAY_FUSE=1`, `GGML_VK_DISABLE_GDN_WAB_FUSE=1`, `GGML_VK_DISABLE_GDN_EPILOGUE_FUSE=1` |
| `0075` (`c6272ce63`) | Enable `rs_replay` for draftless `ngram-*` (`need_n_rs_seq`, capped `32`) | `LLAMA_SERVER_DISABLE_DRAFTLESS_SPEC_OPT=1` |
| `0076` (`b5ee2ed49`) | `LMHEAD_SCREEN_ARGMAX` emitted at argmax node; `dst_off` push constant; fixes `gallocr` aliasing that overwrote greedy token IDs with float32 logits | `GGML_VK_DISABLE_LMHEAD_SCREEN=1` |
| `0077` (`469cb9f47`) | Reap stale captured graphs; `GGML_VK_MAX_CACHED_GRAPHS` configurable | `GGML_VK_DISABLE_GRAPH_RETIRE_STALE=1` |

### Rollback backups (per `PHASE20_REPORT.md` §10)

- `/home/<user>/.config/llama-swap/config.yaml.bak-opt18-rc1-none-20261226` — `opt18-rc1` + `--spec-type none`
- `/home/<user>/.config/llama-swap/config.yaml.bak-opt17-20261226` — `opt17-rc1`

Note: these paths are DISIRI-side (`/home/<user>/.config/llama-swap/`). A local `ls` from the workspace host on 2026-12-26 did **not** find them locally — verify presence on DISIRI before relying on them. See §7.

---

## 3. Request Path & Payload Profile (Why This Differs From Phase 20 Gate Soaks)

### 3.1 Hermes `coder` profile → LiteLLM → DISIRI

Hermes `coder` (`/home/<user>/.hermes/profiles/coder/config.yaml`, redacted):

```yaml
model:
  provider: custom
  default: disiri-coder
  base_url: http://127.0.0.1:4000/v1        # LiteLLM proxy
  api_key: [REDACTED]
  api_mode: chat_completions
  context_length: 65536
agent:
  max_turns: 60
terminal:
  backend: local
  cwd: /home/<user>/workspace
  timeout: 240
```

LiteLLM (`/home/<user>/stack/litellm/config.yaml`, `disiri-coder` stanza, redacted):

```yaml
- model_name: disiri-coder
  litellm_params:
    model: openai/mistral5-nano-max
    api_base: http://<DISIRI_HOST>:8000/v1
    api_key: os.environ/DISIRI_API_KEY          # [REDACTED value]
    timeout: 300
    max_tokens: 24576
    additional_drop_params: ["reasoning_effort"]
# global: drop_params: true, modify_params: true, request_timeout: 360
# router: least-busy, num_retries: 3, retry_after: 5; fallback disiri-coder -> baki-coder-light
```

No `extra_body`, temperature/top-p, seed, grammar, or tool-choice overrides are set in either config. Sampling/reasoning parameters, if any, come from Hermes defaults or the server's `--backend-sampling` / `--reasoning-budget 16384` defaults — **not** from an explicit per-request stanza. That absence is itself diagnostic: any parameter-forwarding bug would have to be in Hermes→LiteLLM `drop_params`/`modify_params` handling or in DISIRI's Jinja/backend-sampling path, not in a hand-written `extra_body`.

### 3.2 Shape of the failing requests

- Multi-turn OpenAI `tools` JSON tool calling (`read_file`, `terminal`, `skill_view`, `execute_code`, `skills_list`, …) with a large system prompt (few-K tokens) and a long kickoff/context block (the two logs show `(+5437 chars)` and `(+4559 chars)` of truncated kickoff context alone).
- First assistant turn must emit **reasoning/thinking + `tool_calls`** — i.e. structured JSON arguments (`path`, command strings, skill names) generated under `--jinja` chat-template rendering.
- Subsequent turns append `tool` role responses (error JSON from failed reads, `similar_files`, loop warnings) and regenerate — the loop the model itself noticed ("The tool calls are being malformed…").
- `max_turns: 60`, `context_length: 65536`, `max_tokens: 24576` (LiteLLM) — nothing truncates early; the model burned its budget retrying corrupted arguments.

### 3.3 Contrast with the Phase 20 gate soaks

`gate4_soak_opt18_rc2_mod_nm12_m3.json` (verified locally): `duration_s=3602.3`, `requests=1764`, `c2_waves=252`, `deep32k_runs=126/126`, `spec_accepted=90216/92988` (`97.02%`), `errors=0`, `peak_vram_mib=32224.2`, `max_proc_vmswap_mib=0.0`. It exercised single-turn / fixed-shape prompts: `probe_mergesort`, `code_edit_json`, `code_lookup`, `sampled_reason`, `sampled_code`, `json_structured`, deep-32K needles — **no** multi-turn Hermes `tools` schema, no Jinja tool-call templates, no `tool`-role continuation loop, no reasoning+`tool_calls` co-generation. `spec_code_edit` SHA checks (3/3) likewise used a fixed code-edit JSON shape.

**Conclusion:** Gate 4 proved `mod_nm12_m3` + `rs_replay` safe for repetitive, fixed-shape, single-shot generation. It did **not** cover the Hermes agentic shape that failed twice at 20:13/20:20. A regression test must use the real tool-calling loop (§6.5), not another fixed prompt.

---

## 4. Empirical Evidence from Live Transcripts

### 4.0 Method & counting caveats

Both logs were read in full. Dispatch metadata in the tasking (13 `api_calls` / `112.73s` and 11 `api_calls` / `17.11s`) is quoted as given; the transcripts themselves record `duration=112.73s` / `17.11s` in their `final` lines. Counting `tool | -> …` invocation lines in the transcripts gives **16** invocations in `deleg_b694652e` and **9** in `deleg_5d872dff` — i.e. transcript tool invocations ≠ dispatch `api_calls` (model calls vs tool dispatches). Both counts are reported; do not conflate them. Non-ASCII codepoint counts below were computed over the full log text (including tool *results*, which echo the corrupted arguments back).

### 4.1 `deleg_b694652e/task-0.log` — Workstream 3, dispatched 20:13:24 EST

**Onset: Turn 1 (20:13:52, 28 s after dispatch).** The very first `think`, `assistant`, and both tool calls are corrupted. There is no clean first turn.

Codepoint profile (full log): `ベ` U+30D9 ×282, `ー` U+30FC ×281, `タ` U+30BF ×281, `・` U+30FB ×278 — i.e. the dominant injected string is **`・ベータ`** (middle dot + ベータ), repeated ~280 times. Legitimate non-ASCII (`’` ×13, `…` ×11, `—` ×2) is negligible by comparison.

Corruption is in **every** channel: reasoning (`think`), visible assistant text, tool *names/arguments*, and the final summary. It is not confined to tool JSON.

Verbatim excerpts:

```text
20:13:52 think    | I・ベータ’ll inspect the・ベータ contracts・ベータ・ベータ and current test conventions,・ベータ the
20:13:52 tool     | -> skill_view(・ベータ test-driven-development)
20:13:52 tool     | -> read_file(w・ベータ・ベータorkspace・ベータ)
20:13:52 result   | read_file ERROR 0.3s: {… "error": "File not found: /home・ベータ・ベータ/w・ベータ・ベータorkspace・ベータ" …}
20:13:56 tool     | -> terminal(・ベータ git status・ベータ・ベータ --・ベータ short --branch)
20:13:56 result   | terminal ERROR 0.0s: {… "Blocked: workdir contains disallowed character '・'. …"}
20:14:05 tool     | -> skills_list()                      ← CLEAN (no-arg call succeeded)
20:14:11 tool     | -> terminal(pwd)                     ← CLEAN (short literal succeeded)
20:14:15 tool     | -> read_file(CONTRACTS.md)           ← argument clean, but path resolved as …/・ベータ/docs/CONTRACTS.md
20:14:56 tool     | -> read_file(・・ベータu0・ベータ64u0・ベータ…base64…)   ← model tried encoding the path; still corrupted
20:15:16 final    | status=completed duration=112.73s summary: ・ベータ Blocked・ベータ before any・ベータ edits. Repeated corruption of tool・ベータ arguments by a non-・ベータ・ベータ-・ベータ ASCII token …
```

Key observations:

- The model **diagnosed the symptom correctly in-band** ("The tool calls are being malformed…", "The path reads are failing because the tool arguments are being corrupted") yet could not escape it — retries, a no-arg call, `pwd`, and a base64-encoded path all failed or were re-corrupted.
- Two clean tool calls (`skills_list()`, `terminal(pwd)`) prove the corruption is **not** a constant prefix/suffix or a broken transport: short, simple arguments sometimes pass verbatim while longer/structured arguments are interleaved with `・ベータ`. This points to token-level generation corruption, not a Hermes-side string-mangling bug.
- No owned file was edited; `pytest`/`ruff`/`bandit` never ran. Final state: blocked before any edits.

### 4.2 `deleg_5d872dff/task-1.log` — Track 2A voice turn loop, dispatched 20:20:19 EST

**Onset: Turn 1 (20:20:24, 5 s after dispatch).** First `think`/`assistant`/`tool` are already corrupted; **every one of the 9 tool invocations is corrupted**. No clean call exists in this run.

Codepoint profile: `ベ` U+30D9 ×105, `・` U+30FB ×93, `ー` U+30FC ×52, `シ` U+30B7 ×4, `は` U+306F ×2 — a truncated/variant family: **`・ベー`**, **`・ベ`**, **`・ベベ`**, **`・ベーシ`**, **`・ベーシー`** etc. The run never stabilised on the full `・ベータ` form seen in the first run.

Verbatim excerpts:

```text
20:20:24 think    | I・ベーシ・ベー
20:20:24 tool     | -> read_file(home・ベーシーは・ベ・ベ・ベ・ベ・ベ)
20:20:25 tool     | -> skill_view(・ベ・ベー・ベ・ベー・ベ・ベ・ベー)
20:20:27 tool     | -> read_file(home・ベー)   → ERROR "File not found: /home・ベー"
20:20:29 tool     | -> terminal(・ベベ)        → Blocked: disallowed character '・'
20:20:33 tool     | -> execute_code(from・ベベ) → BLOCKED (background delegation, unattended)
20:20:36 final    | status=completed duration=17.11s summary: The delegated・ベー context appears to contain corrupted non・ベー path/s・ベー commands・ベー; repeated inspection・ベー attempts failed. …
```

Why 11 `api_calls` in 17.1 s: the model collapsed to a degenerate loop — repeated `read_file(home・ベー)` / `skill_view(・ベ…)` with near-identical corrupted arguments, hitting Hermes `repeated_exact_failure_warning` (counts 2, then 3), with no recovery strategy. In `deleg_b694652e` the model at least attempted workarounds over 112.7 s; here it gave up in 17 s. The difference is severity/degeneracy of the first generation, not a different mechanism: both start corrupted at Turn 1.

### 4.3 Cross-run comparison

| | `deleg_b694652e` | `deleg_5d872dff` |
|---|---|---|
| Dispatch | 20:13:24 | 20:20:19 |
| Duration / `api_calls` (metadata) | 112.73 s / 13 | 17.11 s / 11 |
| Tool invocations in transcript | 16 | 9 |
| First corrupted turn | **1** (20:13:52) | **1** (20:20:24) |
| Dominant injected string | `・ベータ` (full) | `・ベー` / `・ベ` / `・ベベ` (truncated variants) |
| Clean calls | 2 (`skills_list()`, `terminal(pwd)`) | **0** |
| Edits / tests | none | none |
| Model recognised corruption | yes, repeatedly | yes, then gave up |

The injected tokens are **not** random garbage: they are a small, recurring Japanese katakana fragment inserted at word/argument boundaries in English text. That signature (a fixed, high-frequency token sequence appearing where a normal token was expected) is consistent with a speculative-decoding / recurrent-state / argmax-selection fault emitting a wrong-but-plausible token, rather than a tokenizer or UTF-8 transport bug (which would not preserve clean `skills_list()`/`pwd` calls in the same session, and would not produce a *stable* katakana fragment).

### 4.4 Live `/v1/models` check (read-only, no chat completions)

```python
urllib.request.urlopen('http://<DISIRI_HOST>:8000/v1/models', timeout=5)
# → HTTPError: HTTP Error 401: Unauthorized
```

No credentials were sent and none are recorded. The unauthenticated endpoint therefore did **not** confirm live aliases at collection time. Alias confirmation must come from an authenticated read-only request by the diagnostic operator, or from the llama-swap config on DISIRI — not from this probe. This 401 is itself a data point: do not assume `/v1/models` is open; preserve the server state and use the operator's existing credentials only for GETs.

---

## 5. Leading Root-Cause Hypotheses (Ranked)

### H1 — `ngram-mod` (`mod_nm12_m3`) + `rs_replay=true` (`0074`/`0075`) poisoning under Jinja tool-calling generation (leading)

The ngram table is *shared* and warmed by prior traffic (Gate 4's `+1.554%` drift was attributed to table warmup). A draftless `ngram-mod` proposal that matches a short n-gram (n-min 2, n-max 3, match 12) inside tool-schema / system-prompt boilerplate could repeatedly propose a katakana token sequence that then gets accepted, especially with `rs_replay` reusing GDN recurrent state across speculative steps. Turn-1 onset fits: the first generation already draws on a table/state populated by earlier sessions, and the prompt's repetitive tool-schema text gives many short n-gram hits. The fixed `・ベータ` fragment is exactly the kind of short, repeated n-gram a mod-2/3 proposer would surface. **Test first** with `LLAMA_SERVER_DISABLE_DRAFTLESS_SPEC_OPT=1` and `--spec-type none` (§6).

### H2 — `0076` `LMHEAD_SCREEN_ARGMAX` / `0077` stale-graph reaping under dynamic tool-calling graph shapes

`0076` fixed `gallocr` aliasing that overwrote greedy token IDs with float32 logits under mixed greedy+sampled `c=2` speculation. Tool-calling turns mix greedy-ish structured generation with sampled reasoning in a single request, and `GGML_VK_MAX_CACHED_GRAPHS=16` reaping could retire a graph still referenced by a tool-call-shaped decode. Either could emit a wrong token ID (a plausible katakana token) without HTTP errors. The occasional clean short call (`pwd`) argues for a shape-dependent, not constant, fault. **Test** with `GGML_VK_DISABLE_LMHEAD_SCREEN=1` and `GGML_VK_DISABLE_GRAPH_RETIRE_STALE=1`.

### H3 — GDN recurrent-state replay / fusion fault (`0074`) triggered by reasoning + `tool_calls` co-generation

`0074` restored `gdn_replay_store` / `g_pad` skip and `GDN_WAB_FUSE` at `t == 1` and guarded the epilogue. If replay of the GDN state across a reasoning→tool-call boundary is still wrong for this prompt shape, the first generated tokens would already be off — matching Turn-1 onset. **Test** with `GGML_VK_DISABLE_GDN_REPLAY_FUSE=1`, `GGML_VK_DISABLE_GDN_WAB_FUSE=1`, `GGML_VK_DISABLE_GDN_EPILOGUE_FUSE=1`.

### H4 — `0073` `LIGHTNING_INDEXER` Wave32 Q8_0

Less likely: the failing prompts are few-K tokens, not the 32K–64K depths where `LIGHTNING_INDEXER` was profiled, and Gate 3/4 deep-context checks passed 126/126. Still cheap to exclude with `GGML_VK_DISABLE_INDEXER_K_QUANT=1`.

### H5 — Tokenizer / chat-template / LiteLLM parameter-forwarding issue

No `extra_body`, temperature, or tool-choice overrides exist in either config; `drop_params`/`modify_params` are global. A forwarding bug would more likely produce constant errors or malformed JSON structure, not a stable katakana fragment interleaved in otherwise well-formed English and occasional clean calls. Keep as fallback: replay the exact Hermes request against `opt17-rc1`/`opt18-rc1` (`--spec-type none`) and inspect the raw DISIRI response for the first bad token. **Do not** change LiteLLM/Hermes configs until the server-side A/B is done — the request path is the control, not the suspect.

---

## 6. Structured Diagnostic & Isolation Runbook (Zero-Rebuild First)

Preserve live state until the diagnostic session is ready. **No chat completions to DISIRI** until the operator explicitly starts the runbook; all steps below are for that session.

### 6.1 Minimal reproducer (capture the first bad token)

1. Use the **exact** Hermes `coder` profile, `disiri-coder` alias, and one of the two original kickoff prompts (Workstream 3 or Track 2A). Record the raw DISIRI response (streaming off, logprobs if available) and identify the **first** token where `・ベータ`/`・ベー` appears — reasoning token, `tool_calls` JSON, or both.
2. Repeat 3× on a **cold** slot (fresh server / cleared cache) vs. after Gate-4-like warmup traffic. If cold passes and warm fails, H1 (shared ngram-table / cached-graph state) is strongly favoured.
3. Vary only one axis at a time: (a) system prompt only, (b) + tool schema only, (c) + reasoning budget, (d) full Hermes loop. The smallest shape that reproduces Turn-1 corruption is the regression-test shape (§6.5).

### 6.2 Binary-search matrix (existing kill switches, no rebuild)

Run the minimal reproducer under each, in order, one switch at a time:

| # | Switch | Isolates |
|---|---|---|
| 1 | `LLAMA_SERVER_DISABLE_DRAFTLESS_SPEC_OPT=1` (forces `n_rs_seq=0, rs_replay=false`) | `ngram-*` + `rs_replay` (H1) |
| 2 | `--spec-type none` | All speculation (H1, clean control) |
| 3 | `GGML_VK_DISABLE_LMHEAD_SCREEN=1` | `0076` argmax screening (H2) |
| 4 | `GGML_VK_DISABLE_GRAPH_RETIRE_STALE=1` (+ restore `GGML_VK_MAX_CACHED_GRAPHS` default) | `0077` graph reaping (H2) |
| 5 | `GGML_VK_DISABLE_GDN_REPLAY_FUSE=1` | GDN replay fuse (H3) |
| 6 | `GGML_VK_DISABLE_GDN_WAB_FUSE=1` | GDN WAB fuse (H3) |
| 7 | `GGML_VK_DISABLE_GDN_EPILOGUE_FUSE=1` | GDN epilogue fuse (H3) |
| 8 | `GGML_VK_DISABLE_INDEXER_K_QUANT=1` | `0073` indexer (H4) |

Then A/B the **same** reproducer against preserved builds: `opt18-rc1` (`--spec-type none`), `opt18-rc1` + `mod_nm12_m3`, `opt17-rc1`. A build that passes with the identical request while `opt18-rc2` fails localises the fault to `0073..0077` / live flags rather than the model or client.

### 6.3 Decision rules

- Switch 1 or 2 fixes it → `ngram-mod`/`rs_replay` interaction (H1); keep `--spec-type none` or a safer `n-min/n-max` until a fix lands.
- Only 3 or 4 fixes it → `0076`/`0077` (H2).
- Only 5–7 fix it → GDN replay/fusion (H3).
- No switch fixes it, but `opt17-rc1` passes → `0073` or an untested interaction; escalate to a rebuild with instrumentation on the first bad token.
- All builds fail on the identical request → client/template/forwarding (H5); capture the raw request and diff Hermes→LiteLLM→DISIRI payloads.

### 6.4 Acceptance criteria for "fixed"

1. 10/10 consecutive Hermes `coder` delegations on the two original tasks complete with **zero** non-ASCII corruption in `think`/`assistant`/`tool` channels, valid tool JSON, and real edits/tests.
2. A 10-minute soak of the multi-turn tool-calling reproducer at `c=1` and `c=2` with `0` errors, `0` HTTP 500s, `proc_vmswap == 0`.
3. `spec_code_edit` SHA checks still 3/3 and `canon5` within the previously certified band (no silent quality regression from the fix).
4. VRAM peak remains under the `32,300 MiB` ceiling and flat over the soak (the `0077` property).

### 6.5 Permanent regression test

Add a **multi-turn tool-calling** case to Gate 2/3/4 (not another single-turn prompt): a Hermes-shaped request with system prompt + `tools` schema + reasoning + `tool_calls`, followed by a `tool` role response and a second turn, asserting (a) no katakana/non-ASCII injection in tool arguments, (b) valid JSON tool calls, (c) correct file paths. Run it under `mod_nm12_m3` **and** `--spec-type none`, cold and warm, as part of every future RC promotion. The two logs in §4 are the seed fixtures — preserve them verbatim as regression inputs.

---

## 7. Quick Rollback Options

Per `PHASE20_REPORT.md` §8 & §10 (DISIRI-side; verify the backups exist on DISIRI before use — see §2 note):

1. **Instant flag rollback (no rebuild):** set `LLAMA_SERVER_DISABLE_DRAFTLESS_SPEC_OPT=1` and/or switch `mistral5-nano-max` to `--spec-type none` — restores `opt18-rc2` without speculation. This is the first move if H1 is confirmed.
2. **Config rollback:** restore `/home/<user>/.config/llama-swap/config.yaml.bak-opt18-rc1-none-20261226` (`opt18-rc1`, `--spec-type none`), or `config.yaml.bak-opt17-20261226` (`opt17-rc1`), and restart `fleet-inference.service` / llama-swap. Revert `LD_LIBRARY_PATH` and `cmd` to the corresponding preserved build dir.
3. **Single-switch rollbacks:** `GGML_VK_DISABLE_LMHEAD_SCREEN=1`, `GGML_VK_DISABLE_GRAPH_RETIRE_STALE=1`, `GGML_VK_DISABLE_INDEXER_K_QUANT=1`, `GGML_VK_DISABLE_GDN_REPLAY_FUSE=1` — use only as diagnostics, not as long-term fixes.

Do **not** `git commit` or `git push` from this handoff; no files under `/workspace/sample-project` were modified by the failing runs or by this investigation.

---

## 8. Open Questions for the Diagnostic Session

1. Which token position emits the first `・`/`ベ` — reasoning, tool-call name, or tool argument — and does the same position corrupt on cold vs warm slots?
2. Does the corruption survive with `--spec-type none` on the identical Hermes request? (Single most decisive experiment.)
3. Are the DISIRI-side rollback backups present, and is `mistral5-nano-max` currently on `opt18-rc2` + `mod_nm12_m3` + `GGML_VK_MAX_CACHED_GRAPHS=16` (confirm via authenticated GET / config inspection, not the unauthenticated 401 probe)?
4. Does BAKI's success on the same tasks reflect only a different binary/model, or does it also indicate the Hermes request is well-formed (i.e. the fault is server-side)?

---

## Appendix — Sources & Redaction

- Transcripts: `deleg_b694652e/task-0.log` (56 lines, 13,154 bytes), `deleg_5d872dff/task-1.log` (34 lines, 6,328 bytes).
- Configs: Hermes `coder` (32 lines) and LiteLLM (79 lines) — `api_key`/`master_key` values redacted; only `os.environ/...` references retained.
- `PHASE20_REPORT.md` (352 lines) — §1–§10, especially §10 (`opt18-rc2`, `0076`/`0077`, live soak, backups).
- Gate soak JSON: `gate4_soak_opt18_rc2_mod_nm12_m3.json` — `1764` requests, `0` errors, `97.02%` spec acceptance.
- Live probe: unauthenticated `GET /v1/models` → **HTTP 401** (no alias data obtained; no credentials used).

---

## Resolution (2026-12-26)

**Root cause (NOT H1–H5):** A pre-existing upstream `llama.cpp` Vulkan shader bug in `soft_max_large2.comp:39` and `soft_max_large3.comp:41` (`cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4`, also present on `master`) affected every build from `opt15-rc1` through `opt18-rc2`, independent of `ngram-mod`/`rs_replay` or Vulkan fusion.

- In `NemoChonk-Nano-95B`, token ID **`262143`** (`vocab_size - 1`) is literally **`'・ベ'`**, and GGUF defaults are `temp=1.0, top_p=1.0, min_p=0.005, top_k=0`.
- Because Hermes `coder` omits sampling overrides, `--backend-sampling` ran full-vocab (`ncols = 262144`) GPU `min_p` + `dist`, invoking `soft_max_large{1,2,3}.comp` (`ncols > 16384`).
- In `soft_max_large2.comp:39` and `soft_max_large3.comp:41`, the tree reduction wrote `vals[tid] = max(max_val, vals[tid + s]);` (using local scalar `max_val` instead of `vals[tid]`), leaving only 8/128 workgroup partials (`tid ∈ {0,1,3,7,15,31,63,127}`) in `vals[0]`. When `min_p > 0` masked most logits to `-inf` without `top_p < 1.0` sorting, missing those 8 buckets gave `vals[0] = -inf` → `NaN` softmax/cumsum → `clamp(0, 1, N)` → `262143` (`'・ベ'`).
- Grep audit across all Vulkan `*.comp`/`*.glsl` shaders confirmed these two lines were the only occurrences.

**Fix & Live Promotion (`mistral5-nano-opt18-rc3`):**
- Exported `patches/opt18/0078-ggml-vulkan-fix-workgroup-max-reduction-in-soft_max_.patch` (`d8219bc20`, `build 13716`, `tree_sha = 1e937cbcbb2d85c374ddebb588dcdfb8a406cddc`), replacing `max(max_val, vals[tid + s])` with `max(vals[tid], vals[tid + s])` in both shaders.
- Frozen at DISIRI `/home/<user>/Projects/mistral5-nano-r9700-opt/builds/mistral5-nano-opt18-rc3/bin` (`runs/phase20/opt18_rc3_freeze_manifest.json`) and promoted live on `fleet-inference.service` (`mistral5_nano_opt18_rc3_iq2s_2x64k`, `mod_nm12_m3`, `GGML_VK_MAX_CACHED_GRAPHS=16`; rollback backup `config.yaml.bak-opt18-rc2-20261226`).

**Verification:**
- `test-backend-ops -b Vulkan1 -o SOFT_MAX,MUL_MAT,ARGMAX,TOP_K`: **`4,483/4,483` PASS**.
- Isolated reproducer matrix (`:18089`, `seed=42`): `0` corruptions across `gguf_default`, `min_p=0.5`, `top_k ∈ {16384..131072}`, `top_k=40`, and greedy; GPU matches CPU character-for-character on both `spec=none` and `mod_nm12_m3`.
- Isolated 10/10 multi-turn tool-calling regression (`scripts/phase20_tool_calling_regression.py`): **`10/10` PASS** for both `spec=none` and `mod_nm12_m3`.
- `spec_code_edit_rc3.json`: `baseline ce=145.12 t/s (3/3 SHA), c5=147.50 t/s (5/5 SHA)`; `mod_nm12_m3 ce=243.94 t/s (935/961, 3/3 SHA), c5=144.72 t/s (5/6, 0/5 SHA, identical to rc2)`.
- Live end-to-end via local LiteLLM `disiri-coder` (`http://127.0.0.1:4000/v1`): **`10/10` PASS** (`runs/phase20/opt18_rc3_tool_calling_10x.json`) and **10-min multi-turn soak** (`runs/phase20/opt18_rc3_tool_calling_soak.json`): `601.8s`, `135` waves, `225` checks, `0` errors, `0` corruptions, `peak_vram = 32,188.4 MiB`, `max_proc_vmswap = 0.0 MiB`.
