#!/usr/bin/env python3
"""Flock-safe registration/unregistration of a `pleat` provider in ~/.pi/agent/models.json.

Leaves all other providers untouched.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import tempfile
from pathlib import Path


def build_provider_entry(
    provider_name: str,
    base_url: str,
    api_key: str,
    model_id: str,
    model_name: str,
    context_window: int,
    max_tokens: int,
    reasoning: bool,
) -> dict:
    return {
        "name": provider_name,
        "baseUrl": base_url,
        "api": "openai-completions",
        "apiKey": api_key,
        "compat": {
            "supportsStore": False,
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": reasoning,
            "supportsUsageInStreaming": True,
            "maxTokensField": "max_tokens",
            "thinkingFormat": "openai",
            "supportsStrictMode": False,
        },
        "models": [
            {
                "id": model_id,
                "name": model_name,
                "reasoning": reasoning,
                "input": ["text"],
                "contextWindow": context_window,
                "maxTokens": max_tokens,
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            }
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Register or remove a pleat provider in Pi's models.json."
    )
    parser.add_argument("--provider-id", default="pleat")
    parser.add_argument("--provider-name", default="Pleat")
    parser.add_argument("--base-url", default="http://127.0.0.1:8123/v1")
    parser.add_argument("--api-key", default="local")
    parser.add_argument("--model-id", default="local-pleat")
    parser.add_argument("--model-name", default="Local Model · Pleat")
    parser.add_argument(
        "--context-window",
        type=int,
        default=100_000_000,
        help="Virtual context window advertised to Pi so client-side auto-compaction stays dormant.",
    )
    parser.add_argument("--max-tokens", type=int, default=16_384)
    parser.add_argument("--no-reasoning", action="store_true")
    parser.add_argument("--unregister", action="store_true")
    args = parser.parse_args()

    agent_dir = Path(os.environ.get("PI_CODING_AGENT_DIR") or (Path.home() / ".pi" / "agent"))
    agent_dir.mkdir(parents=True, exist_ok=True)
    target = agent_dir / "models.json"
    lock_path = agent_dir / ".pleat-models.lock"

    with open(lock_path, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        data = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
        if not isinstance(data, dict):
            raise SystemExit(f"Invalid JSON object in {target}")
        providers = data.setdefault("providers", {})

        if args.unregister:
            removed = providers.pop(args.provider_id, None) is not None
            action = "removed" if removed else "not present"
        else:
            providers[args.provider_id] = build_provider_entry(
                provider_name=args.provider_name,
                base_url=args.base_url,
                api_key=args.api_key,
                model_id=args.model_id,
                model_name=args.model_name,
                context_window=args.context_window,
                max_tokens=args.max_tokens,
                reasoning=not args.no_reasoning,
            )
            action = "registered"

        fd, tmp_name = tempfile.mkstemp(prefix=".pleat-models.", dir=str(agent_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
                json.dump(data, tmpf, indent=2, ensure_ascii=False)
                tmpf.write("\n")
            os.chmod(tmp_name, 0o600)
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    print(
        f"{action} provider '{args.provider_id}' in {target} "
        f"(baseUrl={args.base_url}, model={args.model_id})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
