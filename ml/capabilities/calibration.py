"""Uncertainty quantification and confidence calibration helpers."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass
class CalibrationReport:
    confidence: float
    entropy: float
    agreement: float
    calibrated: float
    abstain: bool
    rationale: str


def token_entropy(probs: Sequence[float]) -> float:
    """Shannon entropy of a discrete distribution (nats)."""
    h = 0.0
    for p in probs:
        if p > 0:
            h -= p * math.log(p)
    return h


def normalize_logits(logits: Sequence[float]) -> list[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    z = sum(exps) or 1.0
    return [e / z for e in exps]


def pairwise_agreement(samples: Sequence[str]) -> float:
    if len(samples) < 2:
        return 1.0
    normed = [" ".join(s.lower().split()) for s in samples]
    agrees = 0
    total = 0
    for i in range(len(normed)):
        for j in range(i + 1, len(normed)):
            total += 1
            a, b = set(normed[i].split()), set(normed[j].split())
            if not a or not b:
                continue
            jaccard = len(a & b) / len(a | b)
            if jaccard >= 0.45:
                agrees += 1
    return agrees / max(1, total)


def verbalized_confidence(text: str) -> float | None:
    import re

    m = re.search(r"confidence\s*[:=]\s*([01](?:\.\d+)?|\d{1,3})\s*%?", text.lower())
    if not m:
        return None
    raw = m.group(1)
    val = float(raw)
    if val > 1.0:
        val = val / 100.0
    return max(0.0, min(1.0, val))


def calibrate(
    samples: Sequence[str],
    *,
    logits: Sequence[float] | None = None,
    abstain_threshold: float = 0.35,
) -> CalibrationReport:
    agreement = pairwise_agreement(samples)
    if logits:
        probs = normalize_logits(logits)
        ent = token_entropy(probs)
        # map entropy to [0,1] confidence inverse (assume vocab-ish max ~ ln(1000))
        conf_from_ent = max(0.0, 1.0 - ent / math.log(1000))
    else:
        ent = 0.0
        conf_from_ent = 0.55

    verbal = verbalized_confidence(samples[0]) if samples else None
    parts = [agreement, conf_from_ent]
    if verbal is not None:
        parts.append(verbal)
    confidence = sum(parts) / len(parts)
    # temperature-style calibration toward mid if unstable
    calibrated = 0.5 * confidence + 0.5 * (confidence * agreement)
    abstain = calibrated < abstain_threshold
    rationale = (
        f"agreement={agreement:.2f}, entropy={ent:.2f}, "
        f"verbal={verbal if verbal is not None else 'n/a'}"
    )
    return CalibrationReport(
        confidence=round(confidence, 3),
        entropy=round(ent, 4),
        agreement=round(agreement, 3),
        calibrated=round(calibrated, 3),
        abstain=abstain,
        rationale=rationale,
    )


def expected_calibration_error(
    confidences: Iterable[float],
    correctness: Iterable[float],
    *,
    bins: int = 10,
) -> float:
    """Classic ECE over equal-width confidence bins."""
    confs = list(confidences)
    corr = list(correctness)
    if not confs or len(confs) != len(corr) or bins < 1:
        return 0.0
    bucket_sum = [0.0] * bins
    bucket_corr = [0.0] * bins
    bucket_n = [0] * bins
    for c, y in zip(confs, corr):
        idx = min(bins - 1, max(0, int(c * bins)))
        bucket_sum[idx] += c
        bucket_corr[idx] += y
        bucket_n[idx] += 1
    ece = 0.0
    n = len(confs)
    for i in range(bins):
        if bucket_n[i] == 0:
            continue
        avg_conf = bucket_sum[i] / bucket_n[i]
        avg_acc = bucket_corr[i] / bucket_n[i]
        ece += (bucket_n[i] / n) * abs(avg_conf - avg_acc)
    return ece
