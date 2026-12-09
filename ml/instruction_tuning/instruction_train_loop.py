#!/usr/bin/env python3
"""Local instruction fine-tuning using response-masked next-token targets.

Includes EOS-collapse monitors: abort if mean P(EOS) on held-out prompts exceeds
the chat SFT gate (historical failure mode P(EOS)≈0.9999).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import time
from pathlib import Path

import torch
from torch.optim import AdamW

from ml.evaluation.coherence import evaluate_coherence_suite, measure_eos_probability, pass_coherence_gate
from ml.models.transformer import Config, VeyraPrime
from ml.path_utils import resolve_portable_path
from ml.tokenizer.train_tokenizer import load_tokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("veyra.instruction")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_dataset(path: Path, *, expected_split: str, vocab_size: int, context_length: int):
    with path.open("rb") as data_file:
        dataset = pickle.load(data_file)
    if dataset.get("split") != expected_split:
        raise ValueError(f"{path} must declare split={expected_split!r}")
    if dataset.get("label_ignore_index") != -1:
        raise ValueError(f"{path} must use -1 for ignored target labels")
    if dataset.get("tokenizer_vocab_size") != vocab_size:
        raise ValueError(f"{path} tokenizer vocabulary does not match checkpoint ({vocab_size})")
    if dataset.get("context_length") != context_length:
        raise ValueError(f"{path} context length does not match checkpoint ({context_length})")
    eos_token_id = dataset.get("eos_token_id")
    if not isinstance(eos_token_id, int) or not 0 <= eos_token_id < vocab_size:
        raise ValueError(f"{path} has an invalid EOS token ID")
    samples = dataset.get("samples")
    if not samples:
        raise ValueError(f"{path} contains no samples")
    for index, sample in enumerate(samples):
        if not isinstance(sample, (tuple, list)) or len(sample) != 2:
            raise ValueError(f"{path} sample {index} must be an (input, target) pair")
        x, y = sample
        if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
            raise ValueError(f"{path} sample {index} must contain tensors")
        if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape or x.numel() != context_length:
            raise ValueError(f"{path} sample {index} must have matching 1D tensors of length {context_length}")
        if not torch.any((y != -1) & (y != eos_token_id)):
            raise ValueError(f"{path} sample {index} has no supervised non-EOS response targets")
        if torch.any((x < 0) | (x >= vocab_size)) or torch.any((y != -1) & ((y < 0) | (y >= vocab_size))):
            raise ValueError(f"{path} sample {index} contains token IDs outside the checkpoint vocabulary")
    return dataset


def _mean_prompt_eos_probability(model: VeyraPrime, tokenizer, prompts: list[str], eos_token_id: int) -> float:
    was_training = model.training
    model.eval()
    probs: list[float] = []
    try:
        with torch.no_grad():
            for prompt in prompts:
                encoding = tokenizer.encode(prompt, add_special_tokens=False)
                if not encoding.ids:
                    continue
                input_ids = torch.tensor([encoding.ids[-model.config.context_length:]], dtype=torch.long,
                                         device=next(model.parameters()).device)
                probs.append(measure_eos_probability(model, input_ids, eos_token_id))
    finally:
        model.train(was_training)
    if not probs:
        raise ValueError("No prompts produced tokens for EOS probability monitoring")
    return sum(probs) / len(probs)


def train_instruct(
    checkpoint_path: Path = Path("checkpoints/veyra005_pretrain/checkpoint_best.pt"),
    data_path: Path = Path("datasets/processed/chat_sft_train.pkl"),
    val_path: Path = Path("datasets/processed/chat_sft_val.pkl"),
    output_dir: Path = Path("checkpoints/veyra005_chat_sft"),
    steps: int = 100,
    batch_size: int = 2,
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    checkpoint_interval: int = 20,
    seed: int = 42,
    max_eos_probability: float = 0.5,
    eos_monitor_interval: int = 5,
    abort_on_eos_collapse: bool = True,
    rights_reviewed_source_sha256: str | None = None,
    allow_unverified_smoke: bool = False,
):
    if steps <= 0 or batch_size <= 0 or checkpoint_interval <= 0 or eos_monitor_interval <= 0:
        raise ValueError("steps, batch_size, checkpoint_interval, and eos_monitor_interval must be positive")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing instruction candidate files in {output_dir}")
    if grad_clip <= 0:
        raise ValueError("grad_clip must be positive")
    if not 0.0 < max_eos_probability <= 1.0:
        raise ValueError("max_eos_probability must be in (0, 1]")

    torch.manual_seed(seed)
    state = torch.load(str(checkpoint_path), weights_only=True, map_location="cpu")
    config_data = state.get("config")
    if not isinstance(config_data, dict):
        raise ValueError(f"Checkpoint {checkpoint_path} has no model configuration")
    config_data = dict(config_data)
    config_data.setdefault("architecture", "legacy")
    config = Config.from_dict(config_data)
    train_data = _load_dataset(
        data_path,
        expected_split="train",
        vocab_size=config.vocab_size,
        context_length=config.context_length,
    )
    val_data = _load_dataset(
        val_path,
        expected_split="val",
        vocab_size=config.vocab_size,
        context_length=config.context_length,
    )
    if train_data["tokenizer_path"] != val_data["tokenizer_path"]:
        raise ValueError("Training and validation datasets must use the same tokenizer")
    checkpoint_tokenizer = state.get("tokenizer_path")
    if not checkpoint_tokenizer or (
        resolve_portable_path(checkpoint_tokenizer).resolve()
        != resolve_portable_path(train_data["tokenizer_path"]).resolve()
    ):
        raise ValueError("Instruction datasets must use the checkpoint's exact tokenizer")
    tokenizer_sha256 = hashlib.sha256(Path(train_data["tokenizer_path"]).read_bytes()).hexdigest()
    if train_data.get("tokenizer_sha256") != tokenizer_sha256 or val_data.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError("Instruction dataset tokenizer hash does not match the current tokenizer file")
    checkpoint_hash = state.get("tokenizer_sha256")
    if checkpoint_hash and checkpoint_hash != tokenizer_sha256:
        raise ValueError("Checkpoint tokenizer hash does not match the current tokenizer file")
    if train_data["input_sha256"] != val_data["input_sha256"]:
        raise ValueError("Training and validation datasets must come from the same source file")
    # A boolean embedded in the dataset is a claim, not independent rights review.
    # The caller must explicitly attest review of the exact source hash; known
    # placeholder URLs are only allowed in explicitly labelled smoke tests.
    source_claims = train_data.get("sources", []) + val_data.get("sources", [])
    has_placeholder = any("example.org/" in source or "example.com/" in source for source in source_claims)
    if not allow_unverified_smoke and (
            has_placeholder or rights_reviewed_source_sha256 != train_data["input_sha256"]):
        raise ValueError("dataset rights require explicit source-hash review and non-placeholder provenance; unverified fixtures are smoke-only")
    if set(train_data["instruction_group_hashes"]) & set(val_data["instruction_group_hashes"]):
        raise ValueError("Training and validation splits contain the same instruction prompt")

    tokenizer = load_tokenizer(Path(train_data["tokenizer_path"]))
    eos_token_id = train_data["eos_token_id"]
    monitor_prompts = [
        "Instruction: Say hello in one short sentence.\nResponse:",
        "Instruction: What is two plus two?\nResponse:",
        "Instruction: Name the capital of France.\nResponse:",
        "Hello",
        "The quick brown fox",
    ]

    model = VeyraPrime(config)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.to(DEVICE)
    del state
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_samples = train_data["samples"]
    val_samples = val_data["samples"]
    output_dir.mkdir(parents=True, exist_ok=True)
    losses: list[float] = []
    val_losses: list[float] = []
    eos_prob_history: list[dict[str, float | int]] = []
    supervised_tokens_seen = 0
    start_time = time.time()
    model.train()

    baseline_eos = _mean_prompt_eos_probability(model, tokenizer, monitor_prompts, eos_token_id)
    logger.info("Baseline mean P(EOS) on monitor prompts: %.6f", baseline_eos)
    if abort_on_eos_collapse and baseline_eos > max_eos_probability:
        raise RuntimeError(
            f"Refusing to start IT: baseline mean P(EOS)={baseline_eos:.6f} exceeds "
            f"max_eos_probability={max_eos_probability}. Parent checkpoint is already EOS-collapsed."
        )

    for step in range(steps):
        indices = torch.randint(len(train_samples), (batch_size,)).tolist()
        x_batch = torch.stack([train_samples[index][0] for index in indices]).to(DEVICE)
        y_batch = torch.stack([train_samples[index][1] for index in indices]).to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        loss = model.compute_loss((x_batch, y_batch))
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite training loss; refusing optimizer step")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.item()))
        supervised_tokens_seen += int((y_batch != -1).sum().item())
        logger.info(
            "IT step %s/%s — loss %.6f — supervised tokens %s",
            step + 1,
            steps,
            losses[-1],
            supervised_tokens_seen,
        )

        if (step + 1) % eos_monitor_interval == 0 or (step + 1) == steps:
            mean_eos = _mean_prompt_eos_probability(model, tokenizer, monitor_prompts, eos_token_id)
            eos_prob_history.append({"step": step + 1, "mean_eos_probability": mean_eos})
            logger.info("EOS monitor step %s — mean P(EOS) %.6f", step + 1, mean_eos)
            if abort_on_eos_collapse and mean_eos > max_eos_probability:
                collapse_path = output_dir / f"instruction_eos_collapse_step_{step + 1}.pt"
                _save_candidate(
                    collapse_path,
                    model,
                    optimizer,
                    config,
                    step + 1,
                    train_data,
                    losses,
                    val_losses,
                    supervised_tokens_seen,
                    start_time,
                    seed,
                    eos_prob_history=eos_prob_history,
                    parent_checkpoint=str(checkpoint_path),
                )
                raise RuntimeError(
                    f"EOS collapse detected at step {step + 1}: mean P(EOS)={mean_eos:.6f} > "
                    f"{max_eos_probability}. Saved diagnostic checkpoint to {collapse_path}"
                )

        if (step + 1) % 5 == 0 or (step + 1) == steps:
            model.eval()
            with torch.no_grad():
                val_losses.append(
                    float(
                        torch.stack(
                            [
                                model.compute_loss((sample[0].unsqueeze(0).to(DEVICE), sample[1].unsqueeze(0).to(DEVICE)))
                                for sample in val_samples
                            ]
                        )
                        .mean()
                        .item()
                    )
                )
            model.train()
            logger.info("Validation step %s — loss %.6f", step + 1, val_losses[-1])

        if (step + 1) % checkpoint_interval == 0:
            _save_candidate(
                output_dir / f"instruction_step_{step + 1}.pt",
                model,
                optimizer,
                config,
                step + 1,
                train_data,
                losses,
                val_losses,
                supervised_tokens_seen,
                start_time,
                seed,
                eos_prob_history=eos_prob_history,
                parent_checkpoint=str(checkpoint_path),
            )

    final_path = output_dir / "instruction_final.pt"
    _save_candidate(
        final_path,
        model,
        optimizer,
        config,
        steps,
        train_data,
        losses,
        val_losses,
        supervised_tokens_seen,
        start_time,
        seed,
        eos_prob_history=eos_prob_history,
        parent_checkpoint=str(checkpoint_path),
    )

    # Chat promotion gate after SFT
    coherence = evaluate_coherence_suite(model, tokenizer, max_new_tokens=32, seed=seed)
    chat_gate_pass, chat_failures = pass_coherence_gate(
        coherence,
        min_readable_fraction=0.55,
        max_eos_spam_fraction=0.35,
        max_mean_repetition=0.55,
        min_mean_length=4.0,
        max_mean_eos_probability=max_eos_probability,
    )
    final_eos = eos_prob_history[-1]["mean_eos_probability"] if eos_prob_history else baseline_eos
    promotion = {
        "chat_gate_pass": False,
        "heuristic_gate_pass": chat_gate_pass and float(final_eos) <= max_eos_probability,
        "promotion_blocker": "heuristics do not establish instruction-following quality; independent held-out evaluation is required",
        "unverified_smoke": allow_unverified_smoke,
        "chat_gate_failures": chat_failures,
        "final_mean_eos_probability": final_eos,
        "max_eos_probability": max_eos_probability,
        "coherence_readable_fraction": coherence["readable_fraction"],
        "suite_version": coherence["suite_version"],
    }
    (output_dir / "chat_promotion.json").write_text(json.dumps(promotion, indent=2) + "\n", encoding="utf-8")
    logger.info("Chat promotion: %s", promotion)
    return final_path, model, losses, val_losses, promotion


def _save_candidate(
    path,
    model,
    optimizer,
    config,
    step,
    train_data,
    losses,
    val_losses,
    supervised_tokens_seen,
    start_time,
    seed,
    *,
    eos_prob_history=None,
    parent_checkpoint="veyra005_pretrain",
):
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "optimizer_steps": step,
        "supervised_tokens_seen": supervised_tokens_seen,
        "config": config.to_dict(),
        "tokenizer_path": train_data["tokenizer_path"],
        "dataset_version": train_data["dataset_version"],
        "dataset_input_sha256": train_data["input_sha256"],
        "seed": seed,
        "model_id": "Veyra-005-chat-SFT",
        "parent_checkpoint": parent_checkpoint,
        "training_config": {
            "optimizer": "AdamW",
            "lr": optimizer.param_groups[0]["lr"],
            "device": str(DEVICE),
            "loss_mask": "response_tokens_and_eos_only",
        },
        "losses": losses,
        "val_losses": val_losses,
        "eos_prob_history": eos_prob_history or [],
        "wall_time_s": time.time() - start_time,
    }
    with path.open("xb") as output_file:
        torch.save(state, output_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/veyra005_pretrain/checkpoint_best.pt"))
    parser.add_argument("--data", type=Path, default=Path("datasets/processed/chat_sft_train.pkl"))
    parser.add_argument("--val", type=Path, default=Path("datasets/processed/chat_sft_val.pkl"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/veyra005_chat_sft"))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--checkpoint-interval", type=int, default=20)
    parser.add_argument("--max-eos-probability", type=float, default=0.5)
    parser.add_argument("--eos-monitor-interval", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rights-reviewed-source-sha256", default=None,
                        help="Explicit human review of the exact input source SHA-256")
    parser.add_argument("--allow-unverified-smoke", action="store_true",
                        help="Only for non-promotable smoke tests; not a rights approval")
    args = parser.parse_args()
    train_instruct(
        checkpoint_path=args.checkpoint,
        data_path=args.data,
        val_path=args.val,
        output_dir=args.output_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_interval=args.checkpoint_interval,
        max_eos_probability=args.max_eos_probability,
        eos_monitor_interval=args.eos_monitor_interval,
        seed=args.seed,
        rights_reviewed_source_sha256=args.rights_reviewed_source_sha256,
        allow_unverified_smoke=args.allow_unverified_smoke,
    )
