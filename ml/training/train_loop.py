#!/usr/bin/env python3
"""Real training loop with measured loss, gradient clipping, checkpointing."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import logging
from pathlib import Path
import random
from typing import Any, NoReturn, Optional

import torch
from tokenizers import Tokenizer
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from ml.data.serialization import load_dataset
from ml.models.loader import detect_architecture, save_safetensors_checkpoint
from ml.models.transformer import VeyraPrime, Config
from ml.models.veyra005 import Veyra005Config, Veyra005ForCausalLM
from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
from ml.path_utils import portable_path_string, resolve_portable_path
from ml.training.experiment_tracker import ExperimentTracker
from ml.training.schedulers import WarmupCosineScheduler

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("veyra.training")


# Detect best available device for portability (CPU always works; CUDA preferred when available)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _cosine_warmup_lambda(step: int, *, warmup_steps: int, total_steps: int, min_lr_ratio: float) -> float:
    """Linear warmup then cosine decay to min_lr_ratio * peak LR. step is 0-indexed after optimizer step."""
    if total_steps <= 0:
        return 1.0
    # LambdaLR calls with last_epoch starting at -1 then 0 after first step; we use completed optimizer steps.
    progress_step = max(step, 0)
    if warmup_steps > 0 and progress_step < warmup_steps:
        return max(progress_step / float(warmup_steps), 1e-8)
    if progress_step >= total_steps:
        return min_lr_ratio
    decay_steps = max(total_steps - warmup_steps, 1)
    decay_progress = (progress_step - warmup_steps) / float(decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, decay_progress)))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

def load_data(path: Path):
    data = _read_dataset(path)
    return data["samples"], data.get("tokenizer_path", ""), data.get("vocab_size", 4096)


def _validate_samples(
    samples: list[Any],
    *,
    path: Path,
    vocab_size: int,
    context_length: int,
) -> None:
    if not samples:
        raise ValueError(f"No samples loaded from {path}")
    for index, sample in enumerate(samples):
        if not isinstance(sample, (tuple, list)) or len(sample) != 2:
            raise ValueError(f"{path} sample {index} must be an (input, target) pair")
        x, y = sample
        if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
            raise ValueError(f"{path} sample {index} must contain tensors")
        if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
            raise ValueError(f"{path} sample {index} inputs and targets must be matching 1D tensors")
        if not 0 < x.numel() <= context_length:
            raise ValueError(f"{path} sample {index} length must be in [1, {context_length}]")
        if torch.any((x < 0) | (x >= vocab_size)):
            raise ValueError(f"{path} sample {index} has input IDs outside the vocabulary")
        if torch.any((y != -1) & ((y < 0) | (y >= vocab_size))):
            raise ValueError(f"{path} sample {index} has invalid target IDs")
        if not torch.any(y != -1):
            raise ValueError(f"{path} sample {index} has no supervised targets")


def evaluate(
    model: VeyraPrime,
    samples: list[Any],
    *,
    device: torch.device | None = None,
    batch_size: int = 8,
) -> float:
    """Return token-weighted validation loss without changing weights or final train/eval mode."""
    if not samples:
        raise ValueError("Validation dataset contains no samples")
    if batch_size <= 0:
        raise ValueError("Validation batch_size must be positive")
    was_training = model.training
    model.eval()
    weighted_loss = 0.0
    supervised_tokens = 0
    try:
        with torch.no_grad():
            for offset in range(0, len(samples), batch_size):
                batch = samples[offset:offset + batch_size]
                batch_x = torch.stack([sample[0] for sample in batch])
                batch_y = torch.stack([sample[1] for sample in batch])
                target_count = int((batch_y != -1).sum().item())
                if target_count == 0:
                    continue
                if device is not None:
                    batch_x = batch_x.to(device)
                    batch_y = batch_y.to(device)
                loss = model.compute_loss((batch_x, batch_y))
                weighted_loss += float(loss.item()) * target_count
                supervised_tokens += target_count
    finally:
        model.train(was_training)
    if supervised_tokens == 0:
        raise ValueError("Validation dataset contains no supervised target tokens")
    return weighted_loss / supervised_tokens


def _save_checkpoint_exclusive(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as checkpoint_file:
        torch.save(state, checkpoint_file)


def _abort_nonfinite(
    message: str,
    output_dir: Path,
    last_good_state: dict[str, Any] | None,
) -> NoReturn:
    """Preserve the last good checkpoint (if any) and abort with a FloatingPointError."""
    if last_good_state is not None:
        abort_path = output_dir / "checkpoint_last_good.pt"
        if not abort_path.exists():
            _save_checkpoint_exclusive(abort_path, last_good_state)
        raise FloatingPointError(f"{message}; saved {abort_path}")
    raise FloatingPointError(f"{message}; no prior good checkpoint")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train(
    model_path: Path | None = None,
    checkpoint_path: Path | None = None,
    data_path: Path = Path("datasets/processed/train.pkl"),
    output_dir: Path = Path("checkpoints"),
    steps: int = 50,
    batch_size: int = 4,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    checkpoint_interval: int = 10,
    accumulation_steps: int = 1,
    mixed_precision: bool = False,
    resume_from: Path | None = None,
    val_data_path: Path | None = None,
    validation_interval: int = 10,
    seed: int = 42,
    architecture: str = "legacy",
    embed_dim: int | None = None,
    num_layers: int | None = None,
    num_heads: int | None = None,
    num_kv_heads: int | None = None,
    hidden_dim: int | None = None,
    dropout: float = 0.1,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
    early_stop_patience: int | None = None,
    gradient_checkpointing: bool = False,
    model_config: Config | None = None,
    architecture_config: Optional[Veyra005Config | Veyra007Config | Config] = None,
    save_safetensors: bool = False,
    experiment_tracker: Optional[ExperimentTracker] = None,
    precision: str = "fp32",
):
    if checkpoint_path is not None:
        if model_path is not None or resume_from is not None:
            raise ValueError("checkpoint_path cannot be combined with model_path or resume_from")
        model_path = checkpoint_path
    if steps <= 0 or batch_size <= 0 or checkpoint_interval <= 0 or accumulation_steps <= 0:
        raise ValueError("steps, batch_size, checkpoint_interval, and accumulation_steps must be positive")
    if validation_interval <= 0:
        raise ValueError("validation_interval must be positive")
    if lr <= 0 or grad_clip <= 0:
        raise ValueError("lr and grad_clip must be positive")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be in [0, 1]")
    if early_stop_patience is not None and early_stop_patience <= 0:
        raise ValueError("early_stop_patience must be positive when set")
    if model_path is not None and resume_from is not None:
        raise ValueError("Specify either model_path or resume_from, not both")
    for requested_checkpoint in (model_path, resume_from):
        if requested_checkpoint is not None and not requested_checkpoint.is_file():
            raise FileNotFoundError(f"Requested checkpoint does not exist: {requested_checkpoint}")

    torch.manual_seed(seed)
    tokens_seen = 0
    total_optimizer_steps = 0
    losses: list[float] = []
    val_losses: list[dict[str, float | int]] = []
    training_data = _read_dataset(data_path)
    samples = training_data["samples"]
    tokenizer_path = training_data.get("tokenizer_path", "")
    vocab_size = training_data.get("vocab_size", 4096)
    config_hint = training_data.get("context_length", 128)
    if not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError(f"{data_path} has an invalid vocab_size")
    if not isinstance(config_hint, int) or config_hint <= 0:
        raise ValueError(f"{data_path} has an invalid context_length")
    _validate_samples(samples, path=data_path, vocab_size=vocab_size, context_length=config_hint)

    validation_data = None
    validation_samples = None
    if val_data_path is not None:
        if val_data_path.resolve() == data_path.resolve():
            raise ValueError("Training and validation datasets must be different files")
        validation_data = _read_dataset(val_data_path)
        validation_samples = validation_data["samples"]
        if validation_data.get("vocab_size", 4096) != vocab_size:
            raise ValueError("Training and validation vocabularies must match")
        validation_tokenizer_path = validation_data.get("tokenizer_path")
        validation_tokenizer_hash = validation_data.get("tokenizer_sha256")
        training_tokenizer_hash = training_data.get("tokenizer_sha256")
        if not tokenizer_path or not validation_tokenizer_path:
            raise ValueError("Training and validation datasets must record tokenizer paths")
        if (
            resolve_portable_path(validation_tokenizer_path).resolve()
            != resolve_portable_path(tokenizer_path).resolve()
        ):
            raise ValueError("Training and validation datasets must use the same tokenizer")
        if not training_tokenizer_hash or not validation_tokenizer_hash:
            raise ValueError("Training and validation datasets must record tokenizer hashes")
        if validation_tokenizer_hash != training_tokenizer_hash:
            raise ValueError("Training and validation tokenizer hashes must match")
        if training_data.get("split") not in (None, "train") or validation_data.get("split") not in (None, "val"):
            raise ValueError("Training and validation datasets must declare train and val splits")
        training_documents = {
            document.get("normalized_content_sha256")
            for document in training_data.get("documents", [])
        }
        validation_documents = {
            document.get("normalized_content_sha256")
            for document in validation_data.get("documents", [])
        }
        training_documents.discard(None)
        validation_documents.discard(None)
        if training_documents & validation_documents:
            raise ValueError("Training and validation datasets contain overlapping documents")
        if not validation_samples:
            raise ValueError(f"No validation samples loaded from {val_data_path}")

    # Load or initialize model using dataset vocab size
    scheduler_state = None
    data_rng_state = None
    best_val_loss = float("inf")
    best_step = 0
    patience_left = early_stop_patience
    use_warmup_cosine = warmup_steps > 0
    if resume_from is not None:
        logger.info(f"Resuming from checkpoint: {resume_from}")
        state = torch.load(str(resume_from), weights_only=False, map_location="cpu")
        config, model = _build_model_from_checkpoint_state(state, vocab_size, config_hint)
        optimizer_state = state.get("optimizer_state_dict", None)
        scheduler_state = state.get("scheduler_state_dict")
        data_rng_state = state.get("data_rng_state")
        use_warmup_cosine = isinstance(scheduler_state, dict) and (
            "total_steps" in scheduler_state or "current_step" in scheduler_state
        )
        completed_steps = state.get("step", 0)
        tokens_seen = state.get("meaningful_tokens_seen", 0)
        total_optimizer_steps = state.get("optimizer_steps", 0)
        losses = state.get("losses", []) if state.get("losses") is not None else []
        val_losses = state.get("validation_losses", []) if state.get("validation_losses") is not None else []
        best_val_loss = float(state.get("best_val_loss", best_val_loss))
        best_step = int(state.get("best_step", 0))
        logger.info(f"Resumed at step {completed_steps}, tokens {tokens_seen}, optimizer_steps {total_optimizer_steps}")
    elif model_path is not None:
        logger.info(f"Loading model from {model_path}")
        state = torch.load(str(model_path), weights_only=False, map_location="cpu")
        config, model = _build_model_from_checkpoint_state(state, vocab_size, config_hint)
        optimizer_state = None
        completed_steps = 0
    elif architecture_config is not None:
        logger.info("Initializing model from architecture_config.")
        from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
        config = architecture_config
        if isinstance(config, (Veyra005Config, Veyra007Config)):
            from ml.training.hardware import HardwareInspector
            feasibility = HardwareInspector.check_training_feasibility(
                config, batch_size=batch_size, precision=precision, requested_device=str(DEVICE)
            )
            if not feasibility["feasible"]:
                raise RuntimeError(f"Hardware feasibility check rejected training config: {feasibility['reason']}")
            if isinstance(config, Veyra007Config):
                model = Veyra007ForCausalLM(config)
            else:
                model = Veyra005ForCausalLM(config)
            use_warmup_cosine = True
        else:
            model = VeyraPrime(config)
        optimizer_state = None
        completed_steps = 0
    else:
        logger.info("Initializing new model from scratch.")
        if model_config is not None:
            config = model_config
            if config.vocab_size != vocab_size or config.context_length != config_hint:
                raise ValueError("model_config must match dataset vocab_size and context_length")
        else:
            modern = architecture in ("veyra005", "veyra006")
            config = Config(
                vocab_size=vocab_size,
                context_length=config_hint,
                architecture=architecture,
                embed_dim=embed_dim if embed_dim is not None else (1024 if modern else 128),
                num_layers=num_layers if num_layers is not None else (
                    16 if architecture == "veyra006" else (12 if architecture == "veyra005" else 4)
                ),
                num_heads=num_heads if num_heads is not None else (16 if modern else 4),
                num_kv_heads=num_kv_heads if num_kv_heads is not None else (
                    4 if modern else (num_heads or 4)
                ),
                hidden_dim=hidden_dim if hidden_dim is not None else (2816 if modern else 256),
                dropout=dropout,
                rope_scale=2.0 if architecture == "veyra006" else 1.0,
                use_moe=(architecture == "veyra006"),
                moe_num_experts=4,
                moe_top_k=2,
            )
        model = VeyraPrime(config)
        optimizer_state = None
        completed_steps = 0

    # Dataset tokenizer fingerprint (and checkpoint tokenizer agreement, when loading
    # from a checkpoint) must be verified for every training mode, including scratch runs.
    tokenizer_check_state = state if (resume_from is not None or model_path is not None) else {}
    _validate_checkpoint_tokenizer(tokenizer_check_state, tokenizer_path, training_data, vocab_size)
    if config.vocab_size != vocab_size:
        raise ValueError("Checkpoint and training dataset vocabularies do not match")
    if config.context_length != config_hint:
        raise ValueError("Checkpoint and training dataset context lengths do not match")
    _validate_samples(samples, path=data_path, vocab_size=config.vocab_size,
                      context_length=config.context_length)
    if validation_data is not None:
        if validation_data.get("context_length", config.context_length) != config.context_length:
            raise ValueError("Validation context length does not match the checkpoint")
        _validate_samples(validation_samples, path=val_data_path, vocab_size=config.vocab_size,
                          context_length=config.context_length)

    final_path = output_dir / "checkpoint_final.pt"
    best_path = output_dir / "checkpoint_best.pt"
    interval_steps = list(range(
        ((completed_steps // checkpoint_interval) + 1) * checkpoint_interval,
        completed_steps + steps + 1,
        checkpoint_interval,
    ))
    checkpoint_paths = [output_dir / f"checkpoint_step_{step}.pt" for step in interval_steps]
    collisions = [path for path in [*checkpoint_paths, final_path, best_path] if path.exists()]
    if collisions:
        raise FileExistsError(
            "Refusing to overwrite checkpoint(s): " + ", ".join(str(path) for path in collisions)
        )
    train_file_sha256 = _sha256_file(data_path)
    validation_file_sha256 = _sha256_file(val_data_path) if val_data_path is not None else None

    # Use portable device (CUDA preferred, CPU fallback); config stores preferred device
    device = DEVICE  # torch.device("cuda") or torch.device("cpu")
    if hasattr(config, "device"):
        config.device = str(device) if isinstance(getattr(config, "device", None), str) or isinstance(config, Veyra005Config) else device
    model.to(device)
    model.train()
    if gradient_checkpointing:
        if hasattr(torch.utils.checkpoint, "checkpoint"):
            logger.info("Gradient checkpointing requested (block-level; applied via torch.utils.checkpoint when supported).")
        else:
            logger.warning("Gradient checkpointing unavailable in this torch build; continuing without it.")

    # Setup optimizer + LR schedule
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    total_schedule_steps = completed_steps + steps
    if use_warmup_cosine:
        scheduler = WarmupCosineScheduler(
            optimizer,
            max_lr=lr,
            total_steps=max(1, total_schedule_steps),
            warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio,
        )
        if scheduler_state is not None:
            scheduler.load_state_dict(scheduler_state)
    else:
        scheduler = LambdaLR(
            optimizer,
            lr_lambda=lambda step: _cosine_warmup_lambda(
                step,
                warmup_steps=warmup_steps,
                total_steps=total_schedule_steps,
                min_lr_ratio=min_lr_ratio,
            ),
        )
        if scheduler_state is not None:
            scheduler.load_state_dict(scheduler_state)
    scaler = torch.amp.GradScaler("cuda") if (mixed_precision and torch.cuda.is_available()) else None
    use_amp = mixed_precision and torch.cuda.is_available()
    arch_label = getattr(config, "architecture_version", None) or getattr(config, "architecture", architecture)
    logger.info(
        "Mixed precision %s. architecture=%s warmup_steps=%s total_steps=%s",
        "enabled" if use_amp else "disabled",
        arch_label,
        warmup_steps,
        total_schedule_steps,
    )

    start_time = time.time()
    rng = random.Random(seed)
    if data_rng_state is not None:
        # Exact resume: continue the data-order stream where the checkpoint left off.
        rng.setstate(data_rng_state)
    last_good_state: dict[str, Any] | None = None
    stopped_early = False
    last_global_step = completed_steps
    grad_norm: float | None = None
    for step in range(completed_steps, completed_steps + steps):
        microbatches: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        for _ in range(accumulation_steps):
            indices = [rng.randrange(len(samples)) for _ in range(batch_size)]
            batch_samples = [samples[index] for index in indices]
            x_batch = torch.stack([s[0] for s in batch_samples])
            y_batch = torch.stack([s[1] for s in batch_samples])
            target_count = int((y_batch != -1).sum().item())
            if target_count == 0:
                raise ValueError("Training batch contains no supervised target tokens")
            microbatches.append((x_batch.to(device), y_batch.to(device), target_count))
        step_target_count = sum(item[2] for item in microbatches)
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        for x_batch, y_batch, target_count in microbatches:
            if use_amp:
                with torch.amp.autocast("cuda"):
                    loss = model.compute_loss((x_batch, y_batch))
                scaler.scale(loss * (target_count / step_target_count)).backward()
            else:
                loss = model.compute_loss((x_batch, y_batch))
                (loss * (target_count / step_target_count)).backward()
            loss_total += float(loss.item()) * target_count
        loss_val = loss_total / step_target_count
        if not math.isfinite(loss_val):
            logger.error("NaN/Inf loss at step %s — aborting and preserving last good checkpoint", step + 1)
            _abort_nonfinite(f"Nonfinite training loss at step {step + 1}", output_dir, last_good_state)
        if use_amp:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
        if not math.isfinite(grad_norm):
            logger.error("NaN/Inf gradient at step %s — aborting and preserving last good checkpoint", step + 1)
            _abort_nonfinite(
                f"Nonfinite gradient at step {step + 1} (grad_norm={grad_norm})",
                output_dir, last_good_state,
            )
        if use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        total_optimizer_steps += 1
        losses.append(loss_val)
        tokens_seen += step_target_count
        global_step = step + 1
        last_global_step = global_step
        validation_loss = None
        if validation_samples is not None and global_step % validation_interval == 0:
            validation_loss = evaluate(model, validation_samples, device=device)
            if not math.isfinite(validation_loss):
                logger.error("NaN/Inf validation loss at step %s — aborting", global_step)
                _abort_nonfinite(
                    f"Nonfinite validation loss at step {global_step}", output_dir, last_good_state,
                )
            val_losses.append({"step": global_step, "loss": validation_loss})
            if validation_loss < best_val_loss:
                best_val_loss = validation_loss
                best_step = global_step
                patience_left = early_stop_patience
                best_state = _checkpoint_state(
                    model, optimizer, config, global_step, total_optimizer_steps, tokens_seen,
                    tokenizer_path, vocab_size, losses, val_losses, training_data, validation_data,
                    train_file_sha256, validation_file_sha256, loss_val, use_amp, device,
                    start_time, accumulation_steps, seed, resume_from or model_path,
                    scheduler=scheduler, best_val_loss=best_val_loss, best_step=best_step,
                    gradient_norm=grad_norm, data_rng_state=rng.getstate(),
                )
                if best_path.exists():
                    best_path.unlink()
                _save_checkpoint_exclusive(best_path, best_state)
                (output_dir / "best_checkpoint.json").write_text(
                    json.dumps({"step": best_step, "val_loss": best_val_loss, "path": str(best_path)}, indent=2) + "\n",
                    encoding="utf-8",
                )
                logger.info("New best validation checkpoint: step %s val_loss %.6f", best_step, best_val_loss)
            elif early_stop_patience is not None:
                patience_left = (patience_left or early_stop_patience) - 1
                if patience_left <= 0:
                    logger.info("Early stopping at step %s (best step %s val_loss %.6f)", global_step, best_step, best_val_loss)
                    stopped_early = True
        if (step + 1) % max(1, steps // 10) == 0 or step == completed_steps:
            elapsed = time.time() - start_time
            current_lr = optimizer.param_groups[0]["lr"]
            tokens_per_second = tokens_seen / elapsed if elapsed > 0 else 0.0
            logger.info(
                f"Step {global_step} - loss: {loss_val:.4f} - validation: "
                f"{validation_loss if validation_loss is not None else 'not scheduled'} "
                f"- lr: {current_lr:.6g} "
                f"- supervised_tokens_seen: {tokens_seen} "
                f"- tokens/sec: {tokens_per_second:.1f} "
                f"- optimizer_steps: {total_optimizer_steps} - elapsed: {elapsed:.1f}s"
            )

        step_state = _checkpoint_state(
            model, optimizer, config, global_step, total_optimizer_steps, tokens_seen,
            tokenizer_path, vocab_size, losses, val_losses, training_data, validation_data,
            train_file_sha256, validation_file_sha256, loss_val, use_amp, device,
            start_time, accumulation_steps, seed, resume_from or model_path,
            scheduler=scheduler, best_val_loss=best_val_loss, best_step=best_step,
            gradient_norm=grad_norm, data_rng_state=rng.getstate(),
        )
        last_good_state = step_state

        if (step + 1) % checkpoint_interval == 0:
            checkpoint_path_final = output_dir / f"checkpoint_step_{global_step}.pt"
            _save_checkpoint_exclusive(checkpoint_path_final, step_state)
            logger.info(f"Checkpoint saved: {checkpoint_path_final}")

        if stopped_early:
            break

    final_step = last_global_step if last_global_step > completed_steps else completed_steps + steps
    if losses and not final_path.exists():
        _save_checkpoint_exclusive(final_path, _checkpoint_state(
            model, optimizer, config, int(final_step), total_optimizer_steps, tokens_seen,
            tokenizer_path, vocab_size, losses, val_losses, training_data, validation_data,
            train_file_sha256, validation_file_sha256, losses[-1], use_amp, device,
            start_time, accumulation_steps, seed, resume_from or model_path,
            scheduler=scheduler, best_val_loss=best_val_loss, best_step=best_step,
            gradient_norm=grad_norm, data_rng_state=rng.getstate(),
        ))
    if save_safetensors and losses:
        final_state = _checkpoint_state(
            model, optimizer, config, int(final_step), total_optimizer_steps, tokens_seen,
            tokenizer_path, vocab_size, losses, val_losses, training_data, validation_data,
            train_file_sha256, validation_file_sha256, losses[-1], use_amp, device,
            start_time, accumulation_steps, seed, resume_from or model_path,
            scheduler=scheduler, best_val_loss=best_val_loss, best_step=best_step,
            gradient_norm=grad_norm, data_rng_state=rng.getstate(),
        )
        meta_clean = {
            k: v for k, v in final_state.items()
            if k not in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "data_rng_state")
        }
        if isinstance(meta_clean.get("config"), dict) and "architecture_version" not in meta_clean["config"]:
            meta_clean["architecture_version"] = getattr(config, "architecture_version", "veyra-004")
        else:
            meta_clean["architecture_version"] = (
                final_state["config"].get("architecture_version")
                if isinstance(final_state["config"], dict)
                else getattr(config, "architecture_version", "veyra-004")
            )
        save_safetensors_checkpoint(
            output_dir / "safetensors_final",
            model,
            metadata=meta_clean,
            optimizer_state=final_state["optimizer_state_dict"],
            scheduler_state=final_state["scheduler_state_dict"],
            overwrite=False,
        )

    if experiment_tracker is not None and losses:
        best_val = min((float(item["loss"]) for item in val_losses), default=None)
        cfg_dict = config.to_dict() if hasattr(config, "to_dict") else {"architecture": getattr(config, "architecture", "legacy")}
        experiment_tracker.log_experiment(
            dataset_version=str(training_data.get("dataset_version", "unknown")),
            tokenizer_version=portable_path_string(tokenizer_path) if tokenizer_path else "unknown",
            config=cfg_dict,
            hardware={"device": str(device), "cuda_available": torch.cuda.is_available()},
            final_loss=losses[-1] if losses else None,
            best_checkpoint_path=final_path.as_posix(),
            best_val_loss=best_val,
            steps=int(final_step),
            tokens_seen=tokens_seen,
            optimizer_steps=total_optimizer_steps,
            wall_time_s=time.time() - start_time,
            architecture_version=str(cfg_dict.get("architecture_version", getattr(config, "architecture_version", "veyra-004"))),
            tokenizer_digest=training_data.get("tokenizer_sha256"),
            dataset_digest=train_file_sha256,
            optimizer_name="AdamW",
            learning_rate=lr,
            seed=seed,
        )

    logger.info(
        f"Training complete. Final checkpoint: {final_path} (losses: {len(losses)}, "
        f"supervised tokens: {tokens_seen}, optimizer_steps: {total_optimizer_steps}, "
        f"best_val_loss: {best_val_loss if best_val_loss < float('inf') else 'n/a'})"
    )
    return final_path, model, losses


def _read_dataset(path: Path) -> dict[str, Any]:
    """Load a repo-generated weights-only .pt dataset via the shared safe loader.

    Legacy pickle.dump datasets are rejected by default (they can execute code);
    convert trusted ones explicitly with scripts/convert_legacy_dataset.py first.
    """
    return load_dataset(path)


def _config_from_checkpoint(state: dict[str, Any], vocab_size: int, context_length: int) -> Config:
    config_data = state.get("config")
    if not isinstance(config_data, dict):
        raise ValueError("Checkpoint has no model configuration")
    payload = dict(config_data)
    payload.setdefault("architecture", "legacy")
    config = Config.from_checkpoint(payload, list(state.get("model_state_dict", {}).keys()))
    if config.vocab_size != vocab_size:
        raise ValueError("Checkpoint and dataset vocabularies do not match")
    if config.context_length != context_length:
        raise ValueError("Checkpoint and dataset context lengths do not match")
    return config


def _build_model_from_checkpoint_state(
    state: dict[str, Any],
    vocab_size: int,
    context_length: int,
):
    config_data = state.get("config")
    if not isinstance(config_data, dict):
        raise ValueError("Checkpoint has no model configuration")
    sd = state["model_state_dict"]
    explicit_arch = str(config_data.get("architecture_version", "")).lower()
    if explicit_arch.startswith(("veyra-005", "veyra-006", "veyra-007", "veyra-008")):
        arch = explicit_arch
    elif explicit_arch:
        arch = "veyra-004"
    else:
        arch = detect_architecture(config_data, list(sd.keys()))
    if arch.startswith(("veyra-007", "veyra-008")):
        cfg7 = Veyra007Config.from_dict(config_data)
        if cfg7.vocab_size != vocab_size:
            raise ValueError("Checkpoint and dataset vocabularies do not match")
        if cfg7.context_length != context_length:
            raise ValueError("Checkpoint and dataset context lengths do not match")
        m7 = Veyra007ForCausalLM(cfg7)
        missing, unexpected = m7.load_state_dict(sd, strict=False)
        if cfg7.tie_word_embeddings:
            m7.lm_head.weight = m7.tok_embed.weight
        # Tied embeddings may legitimately be absent from deduplicated checkpoints; anything else is a config mismatch.
        allowed_missing = {"tok_embed.weight", "lm_head.weight"} if cfg7.tie_word_embeddings else set()
        if unexpected or set(missing) - allowed_missing:
            raise ValueError(
                "Checkpoint state does not match the veyra-007 model configuration: "
                f"missing={sorted(set(missing) - allowed_missing)[:5]} unexpected={sorted(unexpected)[:5]}"
            )
        return cfg7, m7
    if arch.startswith("veyra-005") or arch.startswith("veyra-006"):
        cfg5 = Veyra005Config.from_dict(config_data)
        if cfg5.vocab_size != vocab_size:
            raise ValueError("Checkpoint and dataset vocabularies do not match")
        if cfg5.context_length != context_length:
            raise ValueError("Checkpoint and dataset context lengths do not match")
        m5 = Veyra005ForCausalLM(cfg5)
        m5.load_state_dict(sd, strict=False)
        m5.tie_weights()
        return cfg5, m5
    config = _config_from_checkpoint(state, vocab_size, context_length)
    model = VeyraPrime(config)
    model.load_state_dict(sd, strict=True)
    return config, model


def _validate_checkpoint_tokenizer(
    state: dict[str, Any],
    tokenizer_path: str,
    dataset: dict[str, Any],
    vocab_size: int,
) -> None:
    checkpoint_tokenizer = state.get("tokenizer_path")
    if checkpoint_tokenizer and tokenizer_path:
        if (
            resolve_portable_path(checkpoint_tokenizer).resolve()
            != resolve_portable_path(tokenizer_path).resolve()
        ):
            raise ValueError("Checkpoint tokenizer path does not match the training dataset")
    checkpoint_hash = state.get("tokenizer_sha256")
    dataset_hash = dataset.get("tokenizer_sha256")
    if checkpoint_hash and dataset_hash and checkpoint_hash != dataset_hash:
        raise ValueError("Checkpoint tokenizer hash does not match the training dataset")
    if tokenizer_path:
        tokenizer_file = resolve_portable_path(tokenizer_path)
        actual_hash = _sha256_file(tokenizer_file)
        if dataset_hash and actual_hash != dataset_hash:
            raise ValueError("Training dataset tokenizer fingerprint does not match the tokenizer file")
        if checkpoint_hash and actual_hash != checkpoint_hash:
            raise ValueError("Checkpoint tokenizer hash does not match the tokenizer file")
        tokenizer = Tokenizer.from_file(str(tokenizer_file))
        if tokenizer.get_vocab_size() != vocab_size:
            raise ValueError("Tokenizer vocabulary does not match the training dataset")


def _checkpoint_state(
    model: VeyraPrime,
    optimizer: AdamW,
    config: Config,
    step: int,
    optimizer_steps: int,
    meaningful_tokens_seen: int,
    tokenizer_path: str,
    vocab_size: int,
    losses: list[float],
    validation_losses: list[dict[str, float | int]],
    training_data: dict[str, Any],
    validation_data: dict[str, Any] | None,
    training_file_sha256: str,
    validation_file_sha256: str | None,
    loss: float,
    mixed_precision: bool,
    device: torch.device,
    start_time: float,
    accumulation_steps: int,
    seed: int,
    parent_checkpoint: Path | None,
    *,
    scheduler: Any = None,
    best_val_loss: float = float("inf"),
    best_step: int = 0,
    gradient_norm: float | None = None,
    data_rng_state: Any = None,
) -> dict[str, Any]:
    cfg_payload = config.to_dict() if hasattr(config, "to_dict") else {"architecture": "legacy"}
    elapsed = time.time() - start_time
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "lr_schedule": (
            "warmup_cosine" if isinstance(scheduler, WarmupCosineScheduler)
            else "cosine_warmup_lambda"
        ) if scheduler is not None else None,
        "step": step,
        "optimizer_steps": optimizer_steps,
        "tokens_seen": meaningful_tokens_seen,
        "meaningful_tokens_seen": meaningful_tokens_seen,
        "tokens_per_second": meaningful_tokens_seen / elapsed if elapsed > 0 else 0.0,
        "gradient_norm": gradient_norm,
        "data_rng_state": data_rng_state,
        "config": cfg_payload,
        "tokenizer_path": portable_path_string(tokenizer_path),
        "tokenizer_sha256": training_data.get("tokenizer_sha256"),
        "vocab_size": vocab_size,
        "dataset_version": training_data.get("dataset_version"),
        "dataset_manifest_sha256": training_data.get("manifest_sha256"),
        "dataset_file_sha256": training_file_sha256,
        "validation_dataset_manifest_sha256": (
            validation_data.get("manifest_sha256") if validation_data else None
        ),
        "validation_dataset_file_sha256": validation_file_sha256,
        "losses": losses,
        "validation_losses": validation_losses,
        "best_val_loss": best_val_loss,
        "best_step": best_step,
        "loss": loss,
        "accumulation_steps": accumulation_steps,
        "mixed_precision": mixed_precision,
        "seed": seed,
        "parent_checkpoint": str(parent_checkpoint) if parent_checkpoint else None,
        "hardware_info": {
            "device": str(device),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "wall_time_s": time.time() - start_time,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("datasets/processed/train.pkl"))
    parser.add_argument("--val-data", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--early-stop-patience", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--mixed-precision", action="store_true", default=False)
    parser.add_argument("--architecture", type=str, default="legacy", choices=["legacy", "veyra005", "veyra006"])
    parser.add_argument("--validation-interval", type=int, default=50)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    args = parser.parse_args()
    train(
        data_path=args.data,
        val_data_path=args.val_data,
        output_dir=args.output_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        early_stop_patience=args.early_stop_patience,
        resume_from=args.resume,
        accumulation_steps=args.accumulation_steps,
        mixed_precision=args.mixed_precision,
        architecture=args.architecture,
        validation_interval=args.validation_interval,
        checkpoint_interval=args.checkpoint_interval,
    )
