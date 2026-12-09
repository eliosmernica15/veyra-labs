"""Local gateway configuration. Secrets are never included in repr/errors."""
from __future__ import annotations

import ipaddress
import os
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class GatewaySettings:
    api_key: str = field(repr=False)
    checkpoint: Path = Path("checkpoints/checkpoint_final.pt")
    tokenizer: Path = Path("datasets/processed/tokenizer.json")
    model_id: str = "veyra-prime"
    host: str = "127.0.0.1"
    port: int = 8001
    checkpoint_sha256: str = ""

    def validate(self) -> None:
        # A static key is mandatory even on loopback. Bearer tokens must be ASCII
        # header-safe; this also avoids compare_digest's non-ASCII string trap.
        if not isinstance(self.api_key, str) or not 32 <= len(self.api_key) <= 512:
            raise ValueError("VEYRA_GATEWAY_API_KEY must be a 32–512 character local secret")
        if not re.fullmatch(r"[A-Za-z0-9._~+/\-]+={0,2}", self.api_key):
            raise ValueError("VEYRA_GATEWAY_API_KEY must be a header-safe Bearer token")
        try:
            loopback = self.host == "localhost" or ipaddress.ip_address(self.host).is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            raise ValueError("VEYRA_GATEWAY_HOST must be a loopback address (127.0.0.1, ::1, or localhost)")
        if isinstance(self.port, bool) or not isinstance(self.port, int) or not 1 <= self.port <= 65535:
            raise ValueError("VEYRA_GATEWAY_PORT must be between 1 and 65535")
        if not isinstance(self.model_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", self.model_id):
            raise ValueError("VEYRA_GATEWAY_MODEL_ID must contain only letters, digits, dot, underscore, or hyphen")
        if self.checkpoint_sha256 and not re.fullmatch(r"[0-9a-fA-F]{64}", self.checkpoint_sha256):
            raise ValueError("VEYRA_GATEWAY_CHECKPOINT_SHA256 must be a SHA-256 hex digest")

    @classmethod
    def from_env(cls) -> "GatewaySettings":
        try:
            port = int(os.environ.get("VEYRA_GATEWAY_PORT", "8001"))
        except ValueError as exc:
            raise ValueError("VEYRA_GATEWAY_PORT must be an integer") from exc
        settings = cls(
            api_key=os.environ.get("VEYRA_GATEWAY_API_KEY", ""),
            host=os.environ.get("VEYRA_GATEWAY_HOST", "127.0.0.1"),
            port=port,
            model_id=os.environ.get("VEYRA_GATEWAY_MODEL_ID", "veyra-prime"),
            checkpoint=Path(os.environ.get("VEYRA_GATEWAY_CHECKPOINT", "checkpoints/checkpoint_final.pt")),
            tokenizer=Path(os.environ.get("VEYRA_GATEWAY_TOKENIZER", "datasets/processed/tokenizer.json")),
            checkpoint_sha256=os.environ.get("VEYRA_GATEWAY_CHECKPOINT_SHA256", ""),
        )
        settings.validate()
        return settings
