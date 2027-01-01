# Pi Coding Agent Integration

This directory provides native integration between `pleat` and the Pi coding agent:

- `pleat-session.ts`: Pi extension that:
  - Registers the four `pleat_*` memory tools (`pleat_search_episodes`, `pleat_read_episode`, `pleat_zoom_node`, `pleat_update_memory`) as native tool cards, strictly gated to the `pleat` provider.
  - Sends `x-session-id` and `x-pleat-client-tools: 1` headers so the proxy maintains continuous session identity across restarts.
  - Cancels proactive client-side `session_before_compact` triggers (while keeping manual `/compact` and hard-overflow recovery intact).
  - Applies a `pleat`-scoped runaway `bash` timeout guardrail (default `120s` cap unless an explicit `timeout` up to `900s` is supplied; set `PLEAT_DEFAULT_BASH_TIMEOUT_SEC=0` to disable).
- `register_pi.py`: flock-safe helper to add or remove a `pleat` provider entry in `~/.pi/agent/models.json`.

## Setup

1. Copy the extension into your Pi extensions directory:

```bash
mkdir -p ~/.pi/agent/extensions
cp integrations/pi/pleat-session.ts ~/.pi/agent/extensions/pleat-session.ts
```

2. Register the provider (pointing at your running `pleat` instance):

```bash
python3 integrations/pi/register_pi.py \
  --base-url http://127.0.0.1:8123/v1 \
  --model-id my-model-pleat \
  --model-name "My Model · Pleat"
```

3. Start `pleat` with a matching `--model-map` (or use your upstream model ID directly):

```bash
pleat \
  --upstream http://127.0.0.1:8000/v1 \
  --model-map my-model-pleat=my-upstream-model
```

## Extension Environment Variables

| Variable | Default | Description |
|---|---|---|
| `PLEAT_URL` | `http://127.0.0.1:8123/v1` | Proxy base URL for native tool HTTP callbacks |
| `PLEAT_PROVIDER` | `pleat` | Pi provider ID to activate tools/guardrails on |
| `PLEAT_AUTH_TOKEN` | *(unset)* | Optional bearer token if proxy was started with `--auth-token` |
| `PLEAT_DEFAULT_BASH_TIMEOUT_SEC` | `120` | Default `bash` timeout for `pleat` sessions (`0` disables guardrail) |
| `PLEAT_MAX_BASH_TIMEOUT_SEC` | `900` | Maximum explicit `bash` timeout allowed by guardrail |
