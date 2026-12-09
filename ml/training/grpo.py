#!/usr/bin/env python3
"""Group Relative Policy Optimization with *verifiable* rewards.

For math/code prompts the reward is computed by deterministic verifiers
(exact answers, unit tests) — never by the model's own opinion. GRPO
compares a group of sampled completions per prompt and uses the group
relative advantage, removing the need for a separate value network.
This is the justified first RL method for Veyra ($0 CPU, small native
models, binary/categorical rewards); PPO with a learned critic is
deliberately not the first step.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

RewardFn = Callable[[str, str], float]  # (prompt, completion) -> reward


def math_reward(expected_answer: str) -> RewardFn:
    def _r(prompt: str, completion: str) -> float:
        # last numeric token of the completion must equal the expected answer
        import re
        nums = re.findall(r"-?\d+(?:\.\d+)?", completion.replace(",", ""))
        if not nums:
            return -1.0
        try:
            return 1.0 if abs(float(nums[-1]) - float(expected_answer)) < 1e-9 else -1.0
        except ValueError:
            return -1.0
    return _r


def group_advantages(rewards: Sequence[float], eps: float = 1e-8) -> List[float]:
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(var)
    if std < eps:  # all-equal rewards carry no signal
        return [0.0] * len(rewards)
    return [(r - mean) / std for r in rewards]


def grpo_loss(policy_logprobs: torch.Tensor, advantages: torch.Tensor,
              ref_logprobs: Optional[torch.Tensor] = None, beta: float = 0.0) -> torch.Tensor:
    """Surrogate loss: -mean(advantage * logprob) + optional KL-to-reference."""
    loss = -(advantages * policy_logprobs).mean()
    if ref_logprobs is not None and beta > 0:
        kl = (ref_logprobs.exp() * (ref_logprobs - policy_logprobs)).sum(dim=-1).mean()
        loss = loss + beta * kl
    return loss


@torch.no_grad()
def sample_group(model, prompt_ids: torch.Tensor, *, group_size: int = 4,
                 max_new_tokens: int = 32, temperature: float = 1.0,
                 seed: Optional[int] = None, eos_token_id: Optional[int] = None,
                 pad_token_id: Optional[int] = None) -> torch.Tensor:
    """Sample ``group_size`` completions for GRPO (batched by repetition)."""
    batched = prompt_ids.repeat(group_size, 1)
    return model.generate(batched, max_new_tokens=max_new_tokens, temperature=temperature,
                          seed=seed, eos_token_id=eos_token_id, pad_token_id=pad_token_id,
                          top_k=None, top_p=1.0) if hasattr(model, "config") and \
        getattr(model.config, "arch_version", "") == "veyra-v2" else \
        model.generate(batched, max_new_tokens=max_new_tokens, temperature=temperature,
                       seed=seed, eos_token_id=eos_token_id, pad_token_id=pad_token_id)


def completion_logprobs(model, full_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    logits = model(full_ids)
    logprobs = F.log_softmax(logits.float(), dim=-1)
    token_lp = torch.gather(logprobs[:, :-1], 2, full_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return token_lp[:, prompt_len - 1:].sum(dim=1)
