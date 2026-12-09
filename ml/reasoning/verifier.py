"""Lightweight answer verifier / scorer for candidate ranking."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F

from ml.models.transformer import VeyraPrime
from ml.reasoning.cot import normalize_answer

NUMERIC_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class VerifierScore:
    text: str
    score: float
    length_penalty: float
    entropy_penalty: float
    format_bonus: float
    details: dict[str, float]


def heuristic_score(text: str, *, question: str = "") -> VerifierScore:
    """Model-free quality heuristic used when no logprob pass is available."""
    stripped = text.strip()
    words = re.findall(r"[A-Za-z0-9']+", stripped)
    length = len(words)
    # Prefer medium-length answers
    length_penalty = abs(length - 12) / 20.0
    has_answer_tag = 1.0 if re.search(r"answer\s*:", stripped, re.I) else 0.0
    has_steps = 1.0 if re.search(r"(?:step\s*\d+|^\s*[-*•]|\d+\.)", stripped, re.I | re.M) else 0.0
    overlap = 0.0
    if question:
        q_tokens = set(normalize_answer(question).split())
        a_tokens = set(normalize_answer(stripped).split())
        if q_tokens:
            overlap = len(q_tokens & a_tokens) / len(q_tokens)
    # Empty / tiny answers are bad
    emptiness = 1.0 if length < 2 else 0.0
    score = (
        1.0
        + 0.25 * has_answer_tag
        + 0.15 * has_steps
        + 0.2 * overlap
        - 0.35 * length_penalty
        - 0.8 * emptiness
    )
    return VerifierScore(
        text=stripped,
        score=float(score),
        length_penalty=float(length_penalty),
        entropy_penalty=0.0,
        format_bonus=float(has_answer_tag + has_steps),
        details={"overlap": overlap, "emptiness": emptiness, "word_count": float(length)},
    )


@torch.no_grad()
def mean_token_entropies(model: VeyraPrime, input_ids: torch.Tensor) -> float:
    logits = model(input_ids)
    probs = F.softmax(logits[:, -1, :], dim=-1)
    log_probs = torch.log(probs.clamp_min(1e-12))
    entropy = -(probs * log_probs).sum(dim=-1)
    return float(entropy.mean().item())


@torch.no_grad()
def sequence_avg_logprob(
    model: VeyraPrime,
    prompt_ids: torch.Tensor,
    continuation_ids: torch.Tensor,
) -> float:
    """Average log-prob of continuation tokens given prompt prefix."""
    if continuation_ids.numel() == 0:
        return float("-inf")
    full = torch.cat([prompt_ids, continuation_ids], dim=0).unsqueeze(0)
    # Predict tokens at positions corresponding to continuation
    logits = model(full[:, :-1])
    log_probs = F.log_softmax(logits, dim=-1)
    targets = full[0, 1:]
    start = prompt_ids.numel() - 1
    if start < 0:
        start = 0
    relevant = log_probs[0, start : start + continuation_ids.numel()]
    gathered = relevant.gather(-1, continuation_ids.unsqueeze(-1)).squeeze(-1)
    return float(gathered.mean().item())


def rank_candidates(
    candidates: Iterable[str],
    *,
    question: str = "",
    model: VeyraPrime | None = None,
    prompt_ids: torch.Tensor | None = None,
    tokenizer=None,
) -> list[VerifierScore]:
    scored: list[VerifierScore] = []
    for text in candidates:
        base = heuristic_score(text, question=question)
        entropy_penalty = 0.0
        lp_bonus = 0.0
        if model is not None and prompt_ids is not None and tokenizer is not None:
            cont = tokenizer.encode(text, add_special_tokens=False).ids
            if cont:
                cont_t = torch.tensor(cont, dtype=torch.long)
                avg_lp = sequence_avg_logprob(model, prompt_ids, cont_t)
                lp_bonus = max(-5.0, min(0.0, avg_lp)) / 5.0  # map roughly into [-1, 0]
                # High final entropy → less confident continuation point
                prefix = torch.cat([prompt_ids, cont_t]).unsqueeze(0)
                if prefix.shape[1] > model.config.context_length:
                    prefix = prefix[:, -model.config.context_length :]
                ent = mean_token_entropies(model, prefix)
                entropy_penalty = min(ent / 10.0, 1.0)
        score = base.score + 0.5 * lp_bonus - 0.3 * entropy_penalty
        scored.append(
            VerifierScore(
                text=base.text,
                score=float(score),
                length_penalty=base.length_penalty,
                entropy_penalty=float(entropy_penalty),
                format_bonus=base.format_bonus,
                details={**base.details, "lp_bonus": lp_bonus},
            )
        )
    scored.sort(key=lambda item: item.score, reverse=True)
    return scored


def extract_numeric_consensus(answers: Iterable[str]) -> str | None:
    values: list[float] = []
    for answer in answers:
        matches = NUMERIC_RE.findall(answer)
        if matches:
            try:
                values.append(float(matches[-1]))
            except ValueError:
                continue
    if not values:
        return None
    # Mode of rounded values
    rounded = [round(v, 6) for v in values]
    best = max(set(rounded), key=rounded.count)
    if best.is_integer():
        return str(int(best))
    return str(best)
