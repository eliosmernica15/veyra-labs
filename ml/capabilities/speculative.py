"""Speculative decoding: draft model proposes, target verifies."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ml.models.transformer import VeyraPrime


@dataclass
class SpeculativeStats:
    accepted: int
    drafted: int
    target_forwards: int

    @property
    def accept_rate(self) -> float:
        return self.accepted / max(self.drafted, 1)


@torch.no_grad()
def speculative_generate(
    target: VeyraPrime,
    draft: VeyraPrime,
    idx: torch.Tensor,
    *,
    max_new_tokens: int = 32,
    draft_gamma: int = 4,
    temperature: float = 1.0,
    eos_token_id: int | None = None,
) -> tuple[torch.Tensor, SpeculativeStats]:
    """Speculative decoding for batch size 1 (Leviathan et al. style)."""
    if idx.shape[0] != 1:
        raise ValueError("speculative_generate supports batch size 1")
    if draft_gamma <= 0 or max_new_tokens <= 0:
        raise ValueError("draft_gamma and max_new_tokens must be positive")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    accepted_total = 0
    drafted_total = 0
    target_forwards = 0
    start_len = idx.shape[1]

    while (idx.shape[1] - start_len) < max_new_tokens:
        remaining = max_new_tokens - (idx.shape[1] - start_len)
        gamma = min(draft_gamma, remaining)

        draft_tokens: list[int] = []
        draft_probs: list[torch.Tensor] = []
        cur = idx
        for _ in range(gamma):
            cond = cur if cur.shape[1] <= draft.config.context_length else cur[:, -draft.config.context_length :]
            probs = F.softmax(draft(cond)[:, -1, :] / temperature, dim=-1)
            token = torch.multinomial(probs, num_samples=1)
            token_id = int(token.item())
            draft_tokens.append(token_id)
            draft_probs.append(probs[0].clone())
            cur = torch.cat([cur, token], dim=1)
            drafted_total += 1
            if eos_token_id is not None and token_id == eos_token_id:
                break
        if not draft_tokens:
            break

        verify = torch.cat([idx, torch.tensor([draft_tokens], dtype=torch.long, device=idx.device)], dim=1)
        cond = verify if verify.shape[1] <= target.config.context_length else verify[:, -target.config.context_length :]
        target_logits = target(cond)
        target_forwards += 1

        prefix_len = idx.shape[1]
        accepted = 0
        resampled_token: int | None = None
        for i, token_id in enumerate(draft_tokens):
            # logits[t] predicts token at position t+1
            logit_pos = min(prefix_len - 1 + i, target_logits.shape[1] - 1)
            t_probs = F.softmax(target_logits[:, logit_pos, :] / temperature, dim=-1)[0]
            p = float(t_probs[token_id].item())
            q = float(draft_probs[i][token_id].item())
            ratio = 1.0 if q <= 0 else min(1.0, p / q)
            if torch.rand((), device=idx.device).item() <= ratio:
                accepted += 1
                continue
            adjusted = (t_probs - draft_probs[i]).clamp_min(0.0)
            if float(adjusted.sum()) <= 0:
                adjusted = t_probs
            adjusted = adjusted / adjusted.sum().clamp_min(1e-12)
            resampled_token = int(torch.multinomial(adjusted, 1).item())
            break

        if resampled_token is None:
            idx = torch.cat([idx, torch.tensor([draft_tokens], dtype=torch.long, device=idx.device)], dim=1)
            accepted_total += accepted
            if eos_token_id is not None and draft_tokens[-1] == eos_token_id:
                break
            if (idx.shape[1] - start_len) >= max_new_tokens:
                break
            # bonus target sample
            cond = idx if idx.shape[1] <= target.config.context_length else idx[:, -target.config.context_length :]
            probs = F.softmax(target(cond)[:, -1, :] / temperature, dim=-1)
            target_forwards += 1
            token = torch.multinomial(probs, 1)
            idx = torch.cat([idx, token], dim=1)
            accepted_total += 1
            if eos_token_id is not None and int(token.item()) == eos_token_id:
                break
        else:
            new_suffix = draft_tokens[:accepted] + [resampled_token]
            idx = torch.cat([idx, torch.tensor([new_suffix], dtype=torch.long, device=idx.device)], dim=1)
            accepted_total += accepted
            if eos_token_id is not None and resampled_token == eos_token_id:
                break

    return idx, SpeculativeStats(
        accepted=accepted_total,
        drafted=drafted_total,
        target_forwards=target_forwards,
    )
