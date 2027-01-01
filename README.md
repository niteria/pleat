<div align="center">
  <img src="docs/assets/logo.png" alt="pleat context proxy" width="180" />

  <h1>pleat</h1>

  <p>
    <strong>Continuous hierarchical memory for long coding-agent sessions.</strong><br />
    A single-binary Rust OpenAI-compatible proxy that folds history instead of cliff-compacting it.
  </p>

  <p>
    <a href="#why-pleat">Why Pleat</a> ·
    <a href="#architecture">Architecture</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#what-pleat-is-and-isnt">Tradeoffs</a> ·
    <a href="#cli-flags--environment-variables">CLI &amp; Env</a> ·
    <a href="integrations/pi/README.md">Pi Integration</a>
  </p>
</div>

## Why Pleat

Long coding-agent sessions tend to fail in two stages: long before you hit the context window limit, stale build logs and dead-end hypotheses drag down quality and local prefill speed (*context rot*); then client-side auto-compaction fires a single lossy pass that crushes hours of work into a summary you cannot inspect, search, or undo.

**`pleat` keeps session memory bounded without throwing the transcript away:**

- **Continuous folding, not a cliff** — once the active window passes `--fold-trigger-tokens` (default `32000`), older completed turns are archived verbatim in SQLite (FTS5), distilled into structured digests, and rolled into a prefix-anchored *k*-ary summary tree (`--tree-branch-factor 4`). The memory prefix grows `O(log N)` while raw history stays searchable on disk.
- **Prefix KV-cache hygiene** — historical messages are never mutated between turns. Working memory sits in a stable `<pleat_memory>` system prefix that only updates on fold boundaries, and passive `<memory_hints>` footer injection is **off by default** (`--enable-recall-hints` to opt in) so local prefix caches stay hot.
- **Editable working memory + tombstoning** — `PLAN.md` (goals and standing rules, version-guarded against stale background folds) and `INVARIANTS.md` (bounded verified facts) are plain Markdown files on disk. When an old hypothesis turns out to be wrong, `pleat_update_memory` can **tombstone** poisoned episodes or tree nodes—keeping the raw record for provenance while scrubbing them from rollups and `INVARIANTS.md`.

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg" />
  <img alt="01 — Continuous Hierarchical Folding: bounded prefix, k-ary summary tree, verbatim SQLite FTS5 archive, and native memory tools" src="docs/assets/architecture-light.svg" width="100%" />
</picture>

Per session, `pleat` maintains four layers under `$XDG_DATA_HOME/pleat`:

1. **Verbatim Archive (`EP_0001.md` + SQLite FTS5)** — every completed user → tool-loop → reply episode is saved untouched on disk and indexed in FTS5.
2. **Prefix-Anchored *k*-ary Tree (`N1_*` → `N2_*` → `N3_*` …)** — every *k* completed episodes roll up into an L1 node, *k* L1s into an L2 node, and so on. Node retractions cascade cleanly down subtrees.
3. **Human-Editable Markdown (`PLAN.md`, `INVARIANTS.md`, `LEDGER.md`)** — `PLAN.md` and `INVARIANTS.md` live in the system prefix; `LEDGER.md` stays on disk as a fuzzy-deduplicated log.
4. **Memory Tools (`pleat_*`)** — exposed by the proxy or a client harness (such as the included Pi extension):
   - `pleat_search_episodes(query, limit)` — exact substring + FTS5 search across verbatim transcripts.
   - `pleat_read_episode(episode_id, offset_chars, max_chars)` — paginated raw transcript reads.
   - `pleat_zoom_node(node_id)` — expand a collapsed tree node down to its children or episode digests.
   - `pleat_update_memory(...)` — edit `PLAN.md`/`INVARIANTS.md`, append to `LEDGER.md`, or tombstone retracted episodes/nodes.

## Quick Start

### Build &amp; Run

Requires Rust 1.85+ (Edition 2024):

```bash
cargo build --release

./target/release/pleat \
  --host 127.0.0.1 \
  --port 8123 \
  --upstream http://127.0.0.1:8000/v1 \
  --model-map my-model-pleat=my-upstream-model
```

Point any OpenAI-compatible coding agent at `http://127.0.0.1:8123/v1` (works in front of `llama.cpp`, `vLLM`, `SGLang`, `LiteLLM`, or cloud APIs).

If `--api-key` (`PLEAT_API_KEY`) is omitted and `--auth-token` is unset, `pleat` forwards the client's `Authorization` header upstream. When `--auth-token` is active, inbound `Authorization` headers are **never** forwarded upstream; set `--api-key` explicitly if your upstream also requires auth.

### Inspecting State &amp; Offline Replay

Everything `pleat` remembers is plain SQLite (`pleat.sqlite`) and Markdown (`PLAN.md`, `INVARIANTS.md`, `LEDGER.md`, `episodes/EP_*.md`) under `$XDG_DATA_HOME/pleat/sessions/<session_id>/`, plus lightweight JSON inspection routes:

```bash
curl http://127.0.0.1:8123/health
curl http://127.0.0.1:8123/v1/pleat/sessions
curl http://127.0.0.1:8123/v1/pleat/sessions/<session_id>
curl http://127.0.0.1:8123/v1/pleat/sessions/<session_id>/tree
```

To compare flat prefix growth against the bounded tree on any copied data directory (opened strictly read-only):

```bash
cargo run --example replay -- \
  --data-dir /path/to/pleat-data \
  --session-id <session_id> \
  --needle "symbol_or_filename" \
  --retract-range 10..=14
```

## What Pleat Is (and Isn't)

- **Context management, not magic.** `pleat` keeps a clean, searchable desk across multi-million-token sessions. It does not consolidate knowledge into weights and will not make a model smarter than its weights allow.
- **Summarization quality depends on your distiller.** Deciding what matters out of 30k tokens of compiler logs takes real reasoning headroom. `--distill-max-tokens` defaults to `32768` (with a `240s` timeout) so reasoning models don't truncate mid-thought and fall back to crude excerpts.
- **Trust the oracle, not the summary.** A distiller can still parrot an optimistic commit message or stale hypothesis. Pair long sessions with real mechanical checks (compilers, tests, hardware) and stateless read-only diff reviews; tombstone bad episodes when they slip in.
- **Plain HTTP today.** Sitting on standard `/v1/chat/completions` streams means zero server patches, at the cost of running folds as separate upstream requests and taking a partial re-prefill when the system prefix updates.

## CLI Flags &amp; Environment Variables

Most setups only touch a handful of flags (every flag also accepts a `PLEAT_*` env var):

| Flag | Default | Description |
| --- | --- | --- |
| `--upstream` | `http://127.0.0.1:8000/v1` | Upstream OpenAI-compatible base URL |
| `--model-map` | *(empty)* | Repeatable `alias=upstream_model` mapping (unmapped models pass through) |
| `--fold-trigger-tokens` | `32000` | Estimated prompt tokens above which older completed episodes fold |
| `--distill-max-tokens` | `32768` | Max output tokens for distillation (headroom for reasoning models) |
| `--auth-token` | *(none)* | Inbound bearer token required on non-`/health` routes (set when binding non-loopback) |

<details>
<summary><strong>All CLI flags &amp; environment variables</strong> (<code>pleat --help</code>)</summary>

| Flag | Default | Description |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Bind address (keep loopback unless `--auth-token` is set) |
| `--port` | `8123` | Listen port |
| `--upstream` | `http://127.0.0.1:8000/v1` | Upstream OpenAI-compatible base URL |
| `--api-key` | *(passthrough)* | Static upstream bearer key (if empty and `--auth-token` is unset, forwards client `Authorization`) |
| `--auth-token` | *(none)* | Optional inbound bearer token required on all non-`/health` endpoints (disables `Authorization` passthrough) |
| `--data-dir` | `$XDG_DATA_HOME/pleat` | SQLite database (`pleat.sqlite`) and per-session Markdown/episode directory |
| `--model-map` | *(empty)* | Repeatable `alias=upstream_model` mapping (models pass through if unmapped) |
| `--distill-model` | *(chat model)* | Optional separate upstream model for episode distillation |
| `--distill-max-tokens` | `32768` | Max output tokens for distillation |
| `--distill-timeout-sec` | `240` | Per-attempt distillation timeout in seconds |
| `--distill-reasoning-effort` | *(omitted)* | Optional `reasoning_effort` value sent on distillation calls |
| `--fold-trigger-tokens` | `32000` | Estimated prompt tokens above which older completed episodes fold |
| `--hot-episodes` | `2` | Max recent completed episodes kept verbatim after folding |
| `--hot-max-tokens` | `32000` | Token budget for verbatim hot episodes + active episode |
| `--active-episode-max-tokens` | `40000` | Threshold above which an oversized active turn splits early chunks |
| `--tree-branch-factor` | `4` | Branching factor *k* of the hierarchical summary tree |
| `--recent-digests-count` | `6` | Number of recent non-retracted episode digests shown in full |
| `--invariants-max-chars` | `8000` | Character budget for `INVARIANTS.md` |
| `--enable-recall-hints` | `false` | Opt-in `<memory_hints>` footer on the last message (off by default for KV-cache stability) |

</details>

## Integrations &amp; Deployment

- **Pi Coding Agent:** see [`integrations/pi/README.md`](integrations/pi/README.md) for the native Pi extension (`pleat-session.ts` — cancels client auto-compaction, attaches stable session IDs, registers `pleat_*` tools, and includes an optional bash timeout guardrail) and provider registration script (`register_pi.py`).
- **Systemd User Service:** see [`deploy/pleat.service.example`](deploy/pleat.service.example) for a sample user unit.

## Security Notes

- Binds to `127.0.0.1:8123` by default.
- Rejects cross-origin browser `Origin` headers with `403`, and enforces loopback `Host` headers on loopback bindings to guard against DNS rebinding and CSRF against local session/tool routes.
- When binding non-loopback (`--host 0.0.0.0`), set `--auth-token` (`PLEAT_AUTH_TOKEN`).

## License

MIT — see [`LICENSE`](LICENSE).
