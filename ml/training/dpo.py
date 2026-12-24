#!/usr/bin/env python3
"""Direct Preference Optimization (DPO) for Veyra-006 post-training.

Implements the standard DPO loss over response-masked preference pairs:
  L = -log σ(β * (log πθ(yw|x) - log πθ(yl|x) - (log πref(yw|x) - log πref(yl|x))))

Expects preference samples as dicts with tensors:
  prompt_ids, chosen_ids, chosen_labels, rejected_ids, rejected_labels
where labels use -1 for ignored (prompt) positions.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import pickle
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.optim import AdamW

from ml.models.transformer import Config, VeyraPrime

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("veyra.dpo")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sequence_logprobs(
    model: VeyraPrime,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Sum of log-probs over non-ignored label positions. input_ids/labels: (B, T)."""
    logits = model(input_ids)
    log_probs = F.log_softmax(logits, dim=-1)
    # Gather next-token logprob at each position where label != -1
    safe_labels = labels.clone()
    safe_labels[safe_labels < 0] = 0
    token_logprobs = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    mask = labels != -1
    return (token_logprobs * mask).sum(dim=-1)


def _dpo_loss_from_logprobs(
    pi_chosen: torch.Tensor,
    pi_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Shared DPO math for every input API: L = -log σ(β * (π_diff - ref_diff))."""
    pi_diff = pi_chosen - pi_rejected
    ref_diff = ref_chosen - ref_rejected
    logits = beta * (pi_diff - ref_diff)
    loss = -F.logsigmoid(logits).mean()
    with torch.no_grad():
        reward_margin = (pi_diff - ref_diff).mean().item()
        accuracy = (logits > 0).float().mean().item()
    return loss, {
        "reward_margin": float(reward_margin),
        "preference_accuracy": float(accuracy),
        "mean_logits": float(logits.mean().item()),
    }


def _masked_sequence_logprobs(
    model: VeyraPrime,
    input_ids: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Sum of next-token log-probs for a legacy (B, T) token/mask pair.

    ``logits[:, t]`` predicts ``input_ids[:, t + 1]``, matching
    ``VeyraPrime.compute_loss``; ``mask[:, t + 1]`` selects supervised targets.
    """
    if input_ids.ndim != 2 or mask.shape != input_ids.shape:
        raise ValueError("chosen/rejected and their masks must be matching 2D tensors")
    logits = model(input_ids)
    shift_logits = logits[:, :-1, :]
    targets = input_ids[:, 1:]
    shift_mask = mask[:, 1:].to(dtype=shift_logits.dtype)
    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    token_logprobs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (token_logprobs * shift_mask).sum(dim=-1)


def dpo_loss(
    policy: VeyraPrime,
    reference: VeyraPrime,
    batch: dict[str, torch.Tensor] | torch.Tensor,
    rejected: torch.Tensor | None = None,
    chosen_mask: torch.Tensor | None = None,
    rejected_mask: torch.Tensor | None = None,
    beta: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]] | dict[str, Any]:
    """Compute DPO loss under both the current batch API and the legacy 6-arg API.

    Current API (used by ``train_dpo``):
        ``dpo_loss(policy, reference, batch, *, beta=0.1)`` -> ``(loss, metrics)``,
        with ``batch`` keys ``chosen_ids``, ``chosen_labels``, ``rejected_ids``,
        ``rejected_labels`` (-1 marks ignored positions).

    Legacy API (ASCEND-5 V2 tests/callers):
        ``dpo_loss(policy, reference, chosen, rejected, chosen_mask,
        rejected_mask, beta=0.1)`` -> ``{"loss": ..., "accuracy": ...}``,
        where ``chosen``/``rejected`` are (B, T) token IDs and the masks select
        the supervised next-token positions.
    """
    if isinstance(batch, dict):
        if rejected is not None or chosen_mask is not None or rejected_mask is not None:
            raise TypeError("dpo_loss batch form does not accept extra positional tensors")
        chosen_logp = sequence_logprobs(policy, batch["chosen_ids"], batch["chosen_labels"])
        rejected_logp = sequence_logprobs(policy, batch["rejected_ids"], batch["rejected_labels"])
        with torch.no_grad():
            ref_chosen = sequence_logprobs(reference, batch["chosen_ids"], batch["chosen_labels"])
            ref_rejected = sequence_logprobs(reference, batch["rejected_ids"], batch["rejected_labels"])
        return _dpo_loss_from_logprobs(chosen_logp, rejected_logp, ref_chosen, ref_rejected, beta)

    chosen = batch
    if rejected is None or chosen_mask is None or rejected_mask is None:
        raise TypeError(
            "legacy dpo_loss requires (policy, reference, chosen, rejected, "
            "chosen_mask, rejected_mask, beta=0.1)"
        )
    pi_chosen = _masked_sequence_logprobs(policy, chosen, chosen_mask)
    pi_rejected = _masked_sequence_logprobs(policy, rejected, rejected_mask)
    with torch.no_grad():
        ref_chosen = _masked_sequence_logprobs(reference, chosen, chosen_mask)
        ref_rejected = _masked_sequence_logprobs(reference, rejected, rejected_mask)
    loss, metrics = _dpo_loss_from_logprobs(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta)
    return {"loss": loss, "accuracy": metrics["preference_accuracy"], **metrics}


def _load_preference_dataset(path: Path, *, vocab_size: int, context_length: int) -> dict[str, Any]:
    with path.open("rb") as handle:
        dataset = pickle.load(handle)
    if dataset.get("format") != "dpo_preference_v1":
        raise ValueError(f"{path} must declare format=dpo_preference_v1")
    if dataset.get("vocab_size") != vocab_size:
        raise ValueError("Preference dataset vocab_size does not match checkpoint")
    if dataset.get("context_length") != context_length:
        raise ValueError("Preference dataset context_length does not match checkpoint")
    samples = dataset.get("samples")
    if not samples:
        raise ValueError(f"{path} has no preference samples")
    required = ("chosen_ids", "chosen_labels", "rejected_ids", "rejected_labels")
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"sample {index} must be a dict")
        for key in required:
            tensor = sample.get(key)
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 1:
                raise ValueError(f"sample {index} {key} must be a 1D tensor")
            if tensor.numel() != context_length:
                raise ValueError(f"sample {index} {key} must have length {context_length}")
        if not torch.any(sample["chosen_labels"] != -1) or not torch.any(sample["rejected_labels"] != -1):
            raise ValueError(f"sample {index} must supervise both chosen and rejected responses")
    return dataset


def train_dpo(
    policy_checkpoint: Path,
    preference_data: Path,
    output_dir: Path,
    *,
    steps: int = 50,
    batch_size: int = 1,
    lr: float = 5e-6,
    beta: float = 0.1,
    seed: int = 42,
    checkpoint_interval: int = 25,
) -> Path:
    if steps <= 0 or batch_size <= 0:
        raise ValueError("steps and batch_size must be positive")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {output_dir}")

    torch.manual_seed(seed)
    state = torch.load(str(policy_checkpoint), weights_only=False, map_location="cpu")
    config = Config.from_dict({**state.get("config", {}), "architecture": state.get("config", {}).get("architecture", "legacy")})
    dataset = _load_preference_dataset(
        preference_data, vocab_size=config.vocab_size, context_length=config.context_length
    )
    samples = dataset["samples"]

    policy = VeyraPrime(config)
    policy.load_state_dict(state["model_state_dict"], strict=True)
    reference = VeyraPrime(config)
    reference.load_state_dict(state["model_state_dict"], strict=True)
    for param in reference.parameters():
        param.requires_grad_(False)
    reference.eval()

    policy.to(DEVICE)
    reference.to(DEVICE)
    optimizer = AdamW((p for p in policy.parameters() if p.requires_grad), lr=lr)
    output_dir.mkdir(parents=True, exist_ok=True)

    losses: list[float] = []
    metrics_history: list[dict[str, float]] = []
    start = time.time()
    policy.train()

    for step in range(steps):
        indices = torch.randint(0, len(samples), (batch_size,)).tolist()
        batch = {
            "chosen_ids": torch.stack([samples[i]["chosen_ids"] for i in indices]).to(DEVICE),
            "chosen_labels": torch.stack([samples[i]["chosen_labels"] for i in indices]).to(DEVICE),
            "rejected_ids": torch.stack([samples[i]["rejected_ids"] for i in indices]).to(DEVICE),
            "rejected_labels": torch.stack([samples[i]["rejected_labels"] for i in indices]).to(DEVICE),
        }
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = dpo_loss(policy, reference, batch, beta=beta)
        if not math.isfinite(float(loss.item())):
            raise RuntimeError(f"Non-finite DPO loss at step {step + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))
        metrics_history.append({"step": step + 1, **metrics})
        logger.info(
            "DPO step %s/%s loss=%.6f margin=%.4f acc=%.3f",
            step + 1,
            steps,
            losses[-1],
            metrics["reward_margin"],
            metrics["preference_accuracy"],
        )
        if (step + 1) % checkpoint_interval == 0:
            _save(output_dir / f"dpo_step_{step + 1}.pt", policy, optimizer, config, step + 1,
                  policy_checkpoint, losses, metrics_history, start, seed, beta)

    final_path = output_dir / "dpo_final.pt"
    _save(final_path, policy, optimizer, config, steps, policy_checkpoint, losses, metrics_history, start, seed, beta)
    (output_dir / "dpo_metrics.json").write_text(
        json.dumps({"losses": losses, "metrics": metrics_history}, indent=2) + "\n",
        encoding="utf-8",
    )
    return final_path


def _save(path, model, optimizer, config, step, parent, losses, metrics, start, seed, beta):
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "config": config.to_dict(),
        "model_id": "Veyra-006-DPO",
        "parent_checkpoint": str(parent),
        "losses": losses,
        "metrics": metrics,
        "seed": seed,
        "beta": beta,
        "wall_time_s": time.time() - start,
    }
    with path.open("xb") as handle:
        torch.save(state, handle)


def build_synthetic_preference_pair(
    tokenizer,
    *,
    prompt: str,
    chosen: str,
    rejected: str,
    context_length: int,
) -> dict[str, torch.Tensor]:
    """Helper to encode one preference pair with response-only labels."""
    eos = tokenizer.token_to_id("</s>")
    pad = tokenizer.token_to_id("<pad>")
    if eos is None or pad is None:
        raise ValueError("Tokenizer must define </s> and <pad>")

    def encode(response: str) -> tuple[torch.Tensor, torch.Tensor]:
        prefix = f"Instruction: {prompt}\nResponse:"
        full = f"{prefix} {response}"
        encoding = tokenizer.encode(full, add_special_tokens=False)
        ids = list(encoding.ids) + [eos]
        labels = [-1] * len(encoding.ids)
        # Supervise response tokens + EOS using character offsets
        response_start = len(prefix) + 1
        for index, (_, end) in enumerate(encoding.offsets):
            if end > response_start:
                labels[index] = encoding.ids[index]
        labels.append(eos)
        x = ids[:-1]
        y = labels[1:]
        if len(x) > context_length:
            raise ValueError("Encoded preference pair exceeds context_length")
        pad_n = context_length - len(x)
        x.extend([pad] * pad_n)
        y.extend([-1] * pad_n)
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

    chosen_x, chosen_y = encode(chosen)
    rejected_x, rejected_y = encode(rejected)
    return {
        "chosen_ids": chosen_x,
        "chosen_labels": chosen_y,
        "rejected_ids": rejected_x,
        "rejected_labels": rejected_y,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/veyra006_dpo"))
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    args = parser.parse_args()
    path = train_dpo(
        args.policy_checkpoint,
        args.data,
        args.output_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        beta=args.beta,
    )
    print(path)
