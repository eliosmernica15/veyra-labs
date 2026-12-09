"""Start the authenticated local gateway, never on a public bind address."""
from __future__ import annotations

import sys

import uvicorn

from integrations.claude_desktop.app import create_app
from integrations.claude_desktop.config import GatewaySettings


def main() -> None:
    try:
        settings = GatewaySettings.from_env()
    except ValueError as exc:
        print(f"Gateway configuration error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    # Access logs and proxy headers are disabled: local bearer credentials and
    # prompts must not be forwarded to or logged by a public reverse proxy.
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port,
                access_log=False, proxy_headers=False, server_header=False)


if __name__ == "__main__":
    main()
