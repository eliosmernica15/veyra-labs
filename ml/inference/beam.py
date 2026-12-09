"""Beam search and entropy-adaptive sampling for advanced decoding."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from ml.models.transformer import VeyraPrime


@dataclass
class BeamHypothesis:
    tokens: list[int]
    logprob: float
    finished: bool = False

    @property
    def score(self) -> float:
        # Length-normalized logprob
        length = max(len(self.tokens), 1)
        return self.logprob / (length ** 0.6)


def _apply_top_k_top_p(
    logits: torch.Tensor,
    *,
    top_k: int | None,
    top_p: float,
) -> torch.Tensor:
    filtered = logits
    if top_k is not None and top_k > 0:
        k = min(top_k, filtered.size(-1))
        values, _ = torch.topk(filtered, k, dim=-1)
        min_val = values[:, -1].unsqueeze(-1)
        filtered = torch.where(filtered < min_val, torch.full_like(filtered, float("-inf")), filtered)
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumsum = probs.cumsum(dim=-1)
        remove = cumsum > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        for b in range(filtered.size(0)):
            delete = sorted_indices[b][remove[b]]
            if delete.numel():
                filtered[b, delete] = float("-inf")
    return filtered


@torch.no_grad()
def entropy_of_logits(logits: torch.Tensor) -> float:
    probs = F.softmax(logits, dim=-1)
    log_probs = torch.log(probs.clamp_min(1e-12))
    return float((-(probs * log_probs).sum(dim=-1)).mean().item())


def adaptive_temperature(
    base_temperature: float,
    entropy: float,
    *,
    low: float = 0.4,
    high: float = 1.3,
    entropy_target: float = 4.0,
) -> float:
    """Lower temperature when model is peaked; raise when highly uncertain."""
    if entropy_target <= 0:
        return base_temperature
    ratio = entropy / entropy_target
    scaled = base_temperature * (0.7 + 0.6 * ratio)
    return float(min(high, max(low, scaled)))


@torch.no_grad()
def generate_adaptive(
    model: VeyraPrime,
    idx: torch.Tensor,
    *,
    max_new_tokens: int = 32,
    temperature: float = 0.9,
    top_k: int | None = 50,
    top_p: float = 0.95,
    eos_token_id: int | None = None,
    seed: int | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Greedy-stochastic decode with per-step entropy-adaptive temperature."""
    if seed is not None:
        torch.manual_seed(seed)
    temperatures: list[float] = []
    finished = torch.zeros(idx.shape[0], dtype=torch.bool, device=idx.device)
    for _ in range(max_new_tokens):
        idx_cond = idx if idx.shape[1] <= model.config.context_length else idx[:, -model.config.context_length :]
        logits = model(idx_cond)[:, -1, :]
        ent = entropy_of_logits(logits)
        temp = adaptive_temperature(temperature, ent)
        temperatures.append(temp)
        scaled = logits / temp
        scaled = _apply_top_k_top_p(scaled, top_k=top_k, top_p=top_p)
        probs = F.softmax(scaled, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        if eos_token_id is not None:
            next_token = torch.where(
                finished.unsqueeze(1),
                torch.full_like(next_token, eos_token_id),
                next_token,
            )
            finished |= next_token.squeeze(1).eq(eos_token_id)
        idx = torch.cat([idx, next_token], dim=1)
        if eos_token_id is not None and torch.all(finished):
            break
    return idx, temperatures


@torch.no_grad()
def beam_search(
    model: VeyraPrime,
    idx: torch.Tensor,
    *,
    beam_width: int = 4,
    max_new_tokens: int = 32,
    eos_token_id: int | None = None,
    length_penalty: float = 0.6,
) -> list[BeamHypothesis]:
    """Standard beam search for batch size 1."""
    if idx.shape[0] != 1:
        raise ValueError("beam_search currently supports batch size 1")
    if beam_width <= 0:
        raise ValueError("beam_width must be positive")
    beams = [BeamHypothesis(tokens=idx[0].tolist(), logprob=0.0)]
    for _ in range(max_new_tokens):
        candidates: list[BeamHypothesis] = []
        all_finished = True
        for beam in beams:
            if beam.finished:
                candidates.append(beam)
                continue
            all_finished = False
            tokens = torch.tensor([beam.tokens], dtype=torch.long, device=idx.device)
            tokens = tokens if tokens.shape[1] <= model.config.context_length else tokens[:, -model.config.context_length :]
            logits = model(tokens)[:, -1, :]
            log_probs = F.log_softmax(logits, dim=-1)[0]
            top_logprobs, top_ids = torch.topk(log_probs, beam_width)
            for lp, token_id in zip(top_logprobs.tolist(), top_ids.tolist()):
                new_tokens = beam.tokens + [int(token_id)]
                finished = eos_token_id is not None and int(token_id) == eos_token_id
                candidates.append(
                    BeamHypothesis(
                        tokens=new_tokens,
                        logprob=beam.logprob + float(lp),
                        finished=finished,
                    )
                )
        # Rank with length penalty
        candidates.sort(
            key=lambda hyp: hyp.logprob / (max(len(hyp.tokens), 1) ** length_penalty),
            reverse=True,
        )
        beams = candidates[:beam_width]
        if all_finished or all(b.finished for b in beams):
            break
    beams.sort(key=lambda hyp: hyp.score, reverse=True)
    return beams


def decode_beams(tokenizer, beams: list[BeamHypothesis], prompt_len: int) -> list[str]:
    texts = []
    for beam in beams:
        cont = beam.tokens[prompt_len:]
        texts.append(tokenizer.decode(cont))
    return texts
