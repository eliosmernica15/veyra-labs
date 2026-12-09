#!/usr/bin/env python3
"""Direct Preference Optimization (DPO) for native Veyra models.

Standard DPO loss against a frozen reference model. Preference pairs
must come from *permitted* sources (human ratings or verifiers) — see
``ml/distillation`` for the provenance gate. Works on any model with
``forward(idx) -> logits`` (legacy VeyraPrime and VeyraPrimeV2).
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def sequence_logprob(model, input_ids: torch.Tensor, completion_mask: torch.Tensor) -> torch.Tensor:
    """Sum log p(token) over completion positions (mask=1), per row."""
    logits = model(input_ids)
    logprobs = F.log_softmax(logits.float(), dim=-1)
    # prediction at position t comes from logits at t-1
    token_logprobs = torch.gather(logprobs[:, :-1], 2, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return (token_logprobs * completion_mask[:, 1:]).sum(dim=1)


def dpo_loss(policy, reference, chosen_ids: torch.Tensor, rejected_ids: torch.Tensor,
             chosen_mask: torch.Tensor, rejected_mask: torch.Tensor,
             beta: float = 0.1) -> Dict[str, torch.Tensor]:
    policy_chosen = sequence_logprob(policy, chosen_ids, chosen_mask)
    policy_rejected = sequence_logprob(policy, rejected_ids, rejected_mask)
    with torch.no_grad():
        ref_chosen = sequence_logprob(reference, chosen_ids, chosen_mask)
        ref_rejected = sequence_logprob(reference, rejected_ids, rejected_mask)
    pi_logratio = policy_chosen - policy_rejected
    ref_logratio = ref_chosen - ref_rejected
    logits = beta * (pi_logratio - ref_logratio)
    loss = -F.logsigmoid(logits).mean()
    accuracy = (logits > 0).float().mean()
    return {"loss": loss, "accuracy": accuracy,
            "reward_margin": (beta * pi_logratio).mean().detach(),
            "pi_logratio": pi_logratio.detach(), "ref_logratio": ref_logratio.detach()}
