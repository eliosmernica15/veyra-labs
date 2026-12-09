"""Soft statistical watermarking helpers for generated text (research protocol)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass
class WatermarkConfig:
    key: str = "veyra"
    green_fraction: float = 0.5
    strength: float = 2.0


def _bucket(token: str, key: str) -> str:
    h = hashlib.sha256(f"{key}:{token}".encode()).hexdigest()
    return "green" if int(h[:8], 16) % 2 == 0 else "red"


def score_text(text: str, config: WatermarkConfig | None = None) -> dict[str, float]:
    cfg = config or WatermarkConfig()
    toks = [t for t in text.lower().split() if t]
    if not toks:
        return {"green_ratio": 0.0, "n": 0.0, "z": 0.0}
    green = sum(1 for t in toks if _bucket(t, cfg.key) == "green")
    n = len(toks)
    ratio = green / n
    # simple z vs expected 0.5
    import math

    z = (ratio - 0.5) * math.sqrt(n) / 0.5
    return {"green_ratio": round(ratio, 4), "n": float(n), "z": round(z, 4)}


def prefer_green_bias(candidates: list[str], config: WatermarkConfig | None = None) -> str:
    """Pick candidate with highest green ratio (soft watermark preference)."""
    if not candidates:
        return ""
    cfg = config or WatermarkConfig()
    return max(candidates, key=lambda c: score_text(c, cfg)["green_ratio"])
