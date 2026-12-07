#!/usr/bin/env python3
"""Group Relative Policy Optimization (GRPO) & KTO Alignment Pipeline (GENESIS Section 4.4).

Implements verifiable-reward reinforcement learning (DeepSeek-R1 / Shao et al. 2024 style GRPO)
plus Kahneman-Tversky Optimization (KTO; Ethayarajh et al. 2024) on top of Veyra-005 / Veyra-007 / Veyra-008:
1. Samples $G$ completions per prompt from the active policy $\\pi_\\theta$.
2. Scores each completion exclusively with an independent deterministic reward function $r(q, o_i) \\in [0, 1]$
   (exact SymPy/arithmetic verification, AST/unit-test code execution, or JSON tool schema validation —
   NEVER unverified self-reward).
3. Computes group-relative normalized advantages:
   $A_i = \\frac{r_i - \\operatorname{mean}(r)}{\\operatorname{std}(r) + \\varepsilon}$
4. Optimizes the clipped surrogate objective with exact per-token KL divergence penalty against frozen $\\pi_{\\text{ref}}$:
   $\\mathbb{D}_{\\text{KL}}(\\pi_\\theta \\| \\pi_{\\text{ref}}) = \\frac{\\pi_{\\text{ref}}}{\\pi_\\theta} - \\log \\frac{\\pi_{\\text{ref}}}{\\pi_\\theta} - 1$.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
from typing import Any, Callable, Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.optim import AdamW


RewardFn = Callable[[str, str], float]


@dataclass
class GRPOConfig:
    group_size: int = 4
    max_new_tokens: int = 32
    temperature: float = 0.8
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    seed: int = 42


def _extract_logits(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, dict):
        return out["logits"]
    if hasattr(out, "logits"):
        return out.logits
    return out[0]


def _sequence_token_logprobs(model: nn.Module, full_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Return log-probabilities of generated tokens `full_ids[:, prompt_len:]` of shape `[B, T_gen]`."""
    out = model(full_ids[:, :-1])
    logits = _extract_logits(out)
    # Positions predicting `prompt_len .. L-1` correspond to logits indices `prompt_len-1 .. L-2`
    gen_logits = logits[:, prompt_len - 1 :, :]
    target_tokens = full_ids[:, prompt_len:]
    log_probs = F.log_softmax(gen_logits, dim=-1)
    selected = log_probs.gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)
    return selected


@torch.no_grad()
def _sample_group_completions(
    model: nn.Module,
    prompt_ids: List[int],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    eos_id: int,
    pad_id: int,
    context_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Autoregressively sample `group_size` trajectories in batch from `prompt_ids`."""
    was_training = model.training
    model.eval()
    max_steps = min(max_new_tokens, max(1, context_length - len(prompt_ids)))
    seqs = torch.tensor([prompt_ids for _ in range(group_size)], dtype=torch.long, device=device)
    finished = torch.zeros(group_size, dtype=torch.bool, device=device)
    gen_mask_cols: List[torch.Tensor] = []

    for _ in range(max_steps):
        out = model(seqs)
        logits = _extract_logits(out)
        next_logits = logits[:, -1, :] / max(temperature, 1e-4)
        probs = F.softmax(next_logits, dim=-1)
        sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
        next_tok = torch.where(finished, torch.full_like(sampled, pad_id), sampled)
        active_col = (~finished).to(torch.float32)
        gen_mask_cols.append(active_col)
        seqs = torch.cat([seqs, next_tok.unsqueeze(-1)], dim=-1)
        finished = finished | (next_tok == eos_id)
        if bool(finished.all()):
            break

    if was_training:
        model.train()
    mask = torch.stack(gen_mask_cols, dim=-1) if gen_mask_cols else torch.zeros((group_size, 0), device=device)
    return seqs, mask


def run_verifiable_grpo(
    policy_model: nn.Module,
    tokenizer: Tokenizer,
    tasks: Sequence[Dict[str, str]],
    reward_fn: RewardFn,
    config: GRPOConfig = GRPOConfig(),
    epochs: int = 2,
) -> Dict[str, Any]:
    """Train `policy_model` with GRPO using strictly verified deterministic rewards."""
    torch.manual_seed(config.seed)
    device = next(policy_model.parameters()).device
    ref_model = copy.deepcopy(policy_model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    eos_id = tokenizer.token_to_id("<|eos|>") or tokenizer.token_to_id("<EOS>") or 0
    pad_id = tokenizer.token_to_id("<|pad|>") or tokenizer.token_to_id("<PAD>") or 0
    ctx_len = getattr(getattr(policy_model, "config", None), "context_length", 128)

    optimizer = AdamW([p for p in policy_model.parameters() if p.requires_grad], lr=config.learning_rate, weight_decay=config.weight_decay)

    reward_history: List[float] = []
    kl_history: List[float] = []
    loss_history: List[float] = []
    steps_executed = 0

    for _epoch in range(epochs):
        for item in tasks:
            prompt_text = item["prompt"]
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False).ids
            if len(prompt_ids) >= ctx_len - 4:
                prompt_ids = prompt_ids[: ctx_len - 8]
            if not prompt_ids:
                continue

            seqs, gen_mask = _sample_group_completions(
                policy_model,
                prompt_ids,
                group_size=config.group_size,
                max_new_tokens=config.max_new_tokens,
                temperature=config.temperature,
                eos_id=eos_id,
                pad_id=pad_id,
                context_length=ctx_len,
                device=device,
            )
            if seqs.size(1) <= len(prompt_ids):
                continue

            rewards: List[float] = []
            prompt_len = len(prompt_ids)
            for g in range(config.group_size):
                gen_ids = seqs[g, prompt_len:].tolist()
                # Truncate at EOS/PAD
                clean_ids: List[int] = []
                for tid in gen_ids:
                    if tid in (eos_id, pad_id):
                        break
                    clean_ids.append(int(tid))
                completion_text = tokenizer.decode(clean_ids, skip_special_tokens=False)
                r_val = float(reward_fn(prompt_text, completion_text))
                rewards.append(max(0.0, min(1.0, r_val)))

            r_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
            reward_history.append(float(r_tensor.mean().item()))

            r_std = r_tensor.std(unbiased=False)
            if float(r_std.item()) < 1e-6:
                advantages = torch.zeros_like(r_tensor)
            else:
                advantages = (r_tensor - r_tensor.mean()) / (r_std + 1e-6)

            with torch.no_grad():
                old_logps = _sequence_token_logprobs(policy_model, seqs, prompt_len)
                ref_logps = _sequence_token_logprobs(ref_model, seqs, prompt_len)

            policy_model.train()
            optimizer.zero_grad(set_to_none=True)
            new_logps = _sequence_token_logprobs(policy_model, seqs, prompt_len)

            log_ratio = new_logps - old_logps
            ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))
            adv_expanded = advantages.unsqueeze(-1)
            surr1 = ratio * adv_expanded
            surr2 = torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * adv_expanded
            pg_obj = torch.minimum(surr1, surr2)

            # Unbiased nonnegative Schulman KL estimator: exp(ref - new) - (ref - new) - 1
            ref_minus_new = (ref_logps - new_logps).clamp(-10.0, 10.0)
            per_tok_kl = torch.exp(ref_minus_new) - ref_minus_new - 1.0

            denom = gen_mask.sum().clamp(min=1.0)
            loss = -((pg_obj - config.kl_beta * per_tok_kl) * gen_mask).sum() / denom
            if not math.isfinite(float(loss.item())):
                raise RuntimeError("GRPO loss became non-finite")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), config.max_grad_norm)
            optimizer.step()

            steps_executed += 1
            kl_history.append(float(((per_tok_kl * gen_mask).sum() / denom).item()))
            loss_history.append(float(loss.item()))

    return {
        "algorithm": "grpo_verifiable_rl",
        "steps_executed": steps_executed,
        "config": asdict(config),
        "initial_mean_reward": round(reward_history[0], 4) if reward_history else 0.0,
        "final_mean_reward": round(reward_history[-1], 4) if reward_history else 0.0,
        "mean_reward_all_steps": round(sum(reward_history) / max(1, len(reward_history)), 4),
        "mean_kl_divergence": round(sum(kl_history) / max(1, len(kl_history)), 6),
        "reward_curve": [round(r, 4) for r in reward_history],
    }


def compute_kto_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    desirable_weight: float = 1.0,
    undesirable_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Kahneman-Tversky Optimization (KTO) loss for unpaired binary verified/unverified feedback."""
    chosen_kl = (policy_chosen_logps - ref_chosen_logps)
    rejected_kl = (policy_rejected_logps - ref_rejected_logps)
    kl_ref = torch.clamp(0.5 * (chosen_kl.detach().mean() + rejected_kl.detach().mean()), min=0.0)

    chosen_losses = 1.0 - torch.sigmoid(beta * (chosen_kl - kl_ref))
    rejected_losses = 1.0 - torch.sigmoid(beta * (kl_ref - rejected_kl))
    loss = desirable_weight * chosen_losses.mean() + undesirable_weight * rejected_losses.mean()
    return {
        "loss": loss,
        "chosen_reward": (beta * chosen_kl.detach()).mean(),
        "rejected_reward": (beta * rejected_kl.detach()).mean(),
    }


__all__ = ["GRPOConfig", "compute_kto_loss", "run_verifiable_grpo"]
