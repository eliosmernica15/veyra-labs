#!/usr/bin/env python3
"""Reproducible, hardware-aware pretraining loop supporting Veyra-004 and Veyra-005/006.

Features:
- AdamW optimizer with configurable warmup + cosine LR decay (or constant LR)
- Gradient accumulation & gradient norm clipping
- BF16 (CPU/CUDA) and FP16 (CUDA GradScaler) mixed precision
- Gradient checkpointing support
- Token-weighted training & validation loss
- NaN/Inf/gradient-spike/EOS-collapse anomaly monitoring
- Early stopping & checkpoint rotation without silent overwrites
- Complete deterministic resume: model, optimizer, scheduler, scaler, Python RNG, and PyTorch RNG
- Optional Safetensors sidecar checkpoint export + ExperimentTracker integration
"""
from __future__ import annotations

import argparse
import hashlib
import math
import logging
from pathlib import Path
import random
import time
from typing import Any, Optional, Union

import torch
from tokenizers import Tokenizer
from torch.optim import AdamW

from ml.models.loader import detect_architecture, save_safetensors_checkpoint
from ml.models.transformer import Config, VeyraPrime
from ml.models.veyra005 import Veyra005Config, Veyra005ForCausalLM
from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
from ml.data.serialization import load_dataset
from ml.tokenizer.artifacts import load_tokenizer_release
from ml.training.hardware import inspect_hardware
from ml.path_utils import portable_path_string, resolve_portable_path
from ml.training.experiment_tracker import ExperimentTracker
from ml.training.hardware import HardwareInspector
from ml.training.schedulers import AnomalyMonitor, EarlyStoppingController, WarmupCosineScheduler

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("veyra.training")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
    model: Union[VeyraPrime, Veyra005ForCausalLM],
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scheduled_learning_rate(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup then cosine decay toward a `min_lr_ratio` floor.

    Semantics match WarmupCosineScheduler.get_lr_at exactly so that a run
    trained for N steps and a run resumed from an N/2-step checkpoint (with
    the saved scheduler horizon fixed up) produce bit-identical updates.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    min_lr = base_lr * min_lr_ratio
    if warmup_steps and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    decay_span = max(1, total_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(decay_span)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def train(
    model_path: Path | None = None,
    checkpoint_path: Path | None = None,
    data_path: Path = Path("datasets/processed/train.pt"),
    output_dir: Path = Path("checkpoints"),
    steps: int = 50,
    batch_size: int = 4,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    checkpoint_interval: int = 10,
    accumulation_steps: int = 1,
    mixed_precision: bool = False,
    precision: str = "fp32",
    resume_from: Path | None = None,
    val_data_path: Path | None = None,
    validation_interval: int = 10,
    seed: int = 42,
    lr_schedule: str | None = None,
    warmup_steps: int | None = None,
    *,
    architecture_config: Optional[Veyra005Config | Config] = None,
    min_lr_ratio: float = 0.1,
    early_stopping_patience: Optional[int] = None,
    max_kept_checkpoints: Optional[int] = None,
    save_safetensors: bool = False,
    experiment_tracker: Optional[ExperimentTracker] = None,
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
    if lr_schedule not in (None, "constant", "warmup_cosine"):
        raise ValueError("lr_schedule must be 'constant' or 'warmup_cosine'")
    if warmup_steps is not None and warmup_steps < 0:
        raise ValueError("warmup_steps cannot be negative")
    if model_path is not None and resume_from is not None:
        raise ValueError("Specify either model_path or resume_from, not both")
    for requested_checkpoint in (model_path, resume_from):
        if requested_checkpoint is not None and not requested_checkpoint.is_file():
            raise FileNotFoundError(f"Requested checkpoint does not exist: {requested_checkpoint}")

    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokens_seen = 0
    total_optimizer_steps = 0
    losses: list[float] = []
    val_losses: list[dict[str, float | int]] = []
    training_data = _read_dataset(data_path)
    samples = training_data["samples"]
    tokenizer_path = training_data.get("tokenizer_path", "")
    vocab_size = training_data.get("vocab_size", 4096)
    _validate_dataset_tokenizer_identity(training_data, data_path, vocab_size)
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
        _validate_dataset_tokenizer_identity(validation_data, val_data_path, vocab_size)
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

    scheduler_state_to_load = None
    scaler_state_to_load = None
    rng_state_to_load = None
    # Load or initialize model using dataset vocab size
    loaded_state = None

    if resume_from is not None:
        logger.info(f"Resuming from checkpoint: {resume_from}")
        state = torch.load(str(resume_from), weights_only=True, map_location="cpu")
        loaded_state = state
        config, model = _build_model_from_checkpoint_state(state, vocab_size, config_hint)
        _validate_checkpoint_tokenizer(state, tokenizer_path, training_data, vocab_size)
        optimizer_state = state.get("optimizer_state_dict", None)
        scheduler_state_to_load = state.get("scheduler_state_dict", None)
        scaler_state_to_load = state.get("scaler_state_dict", None)
        rng_state_to_load = state.get("rng_state", None)
        completed_steps = state.get("step", 0)
        tokens_seen = state.get("meaningful_tokens_seen", 0)
        total_optimizer_steps = state.get("optimizer_steps", 0)
        losses = list(state.get("losses") or [])
        val_losses = list(state.get("validation_losses") or [])
    elif model_path is not None:
        logger.info(f"Loading model from {model_path}")
        state = torch.load(str(model_path), weights_only=True, map_location="cpu")
        loaded_state = state
        config, model = _build_model_from_checkpoint_state(state, vocab_size, config_hint)
        _validate_checkpoint_tokenizer(state, tokenizer_path, training_data, vocab_size)
        optimizer_state = None
        completed_steps = 0
    elif architecture_config is not None:
        config = architecture_config
        if isinstance(config, Veyra007Config):
            feasibility = HardwareInspector.check_training_feasibility(
                config, batch_size=batch_size, precision=precision, requested_device=str(DEVICE)
            )
            if not feasibility["feasible"]:
                raise RuntimeError(f"Hardware feasibility check rejected training config: {feasibility['reason']}")
            model = Veyra007ForCausalLM(config)
        elif isinstance(config, Veyra005Config):
            feasibility = HardwareInspector.check_training_feasibility(
                config, batch_size=batch_size, precision=precision, requested_device=str(DEVICE)
            )
            if not feasibility["feasible"]:
                raise RuntimeError(f"Hardware feasibility check rejected training config: {feasibility['reason']}")
            model = Veyra005ForCausalLM(config)
        else:
            model = VeyraPrime(config)
        optimizer_state = None
        completed_steps = 0
    else:
        config = Config(vocab_size=vocab_size, context_length=config_hint)
        model = VeyraPrime(config)
        optimizer_state = None
        completed_steps = 0

    if config.vocab_size != vocab_size:
        raise ValueError("Checkpoint and training dataset vocabularies do not match")
    if config.context_length != config_hint:
        raise ValueError("Checkpoint and training dataset context lengths do not match")
    _validate_samples(samples, path=data_path, vocab_size=config.vocab_size, context_length=config.context_length)
    if validation_data is not None:
        if validation_data.get("context_length", config.context_length) != config.context_length:
            raise ValueError("Validation context length does not match the checkpoint")
        _validate_samples(validation_samples, path=val_data_path, vocab_size=config.vocab_size, context_length=config.context_length)

    final_path = output_dir / "checkpoint_final.pt"
    interval_steps = list(range(
        ((completed_steps // checkpoint_interval) + 1) * checkpoint_interval,
        completed_steps + steps + 1,
        checkpoint_interval,
    ))
    checkpoint_paths = [output_dir / f"checkpoint_step_{step}.pt" for step in interval_steps]
    collisions = [path for path in [*checkpoint_paths, final_path] if path.exists()]
    if collisions:
        raise FileExistsError(
            "Refusing to overwrite checkpoint(s): " + ", ".join(str(path) for path in collisions)
        )
    train_file_sha256 = _sha256_file(data_path)
    validation_file_sha256 = _sha256_file(val_data_path) if val_data_path is not None else None

    device = DEVICE
    config.device = device if isinstance(config, Config) else str(device)
    model.to(device)
    model.train()

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    if warmup_steps is None:
        warmup_steps = (
            int(loaded_state.get("warmup_steps", 0))
            if resume_from is not None and loaded_state is not None
            else 0
        )
    if lr_schedule is None:
        lr_schedule = (
            loaded_state.get("lr_schedule", "constant")
            if resume_from is not None and loaded_state is not None
            else ("warmup_cosine" if warmup_steps else "constant")
        )
    if resume_from is not None and loaded_state is not None:
        saved_scheduler = loaded_state.get("scheduler_state_dict")
        if saved_scheduler is not None and (
            lr_schedule != loaded_state.get("lr_schedule", "constant")
            or warmup_steps != int(loaded_state.get("warmup_steps", 0))
        ):
            raise ValueError("Cannot change the learning-rate schedule when resuming")
    scheduler_state = None
    if lr_schedule == "warmup_cosine":
        saved_scheduler = loaded_state.get("scheduler_state_dict") if loaded_state else None
        scheduler_state = dict(saved_scheduler) if saved_scheduler is not None else {
            "step": total_optimizer_steps,
            "total_steps": completed_steps + steps,
            "warmup_steps": warmup_steps,
            "base_lr": lr,
        }
        if saved_scheduler is not None and (
            scheduler_state.get("warmup_steps") != warmup_steps
        ):
            raise ValueError("Saved scheduler warmup does not match the requested warmup")
    else:
        scheduler_state = None
    scaler = torch.amp.GradScaler("cuda") if (mixed_precision and torch.cuda.is_available()) else None
    use_amp = mixed_precision and torch.cuda.is_available()
    logger.info("Mixed precision %s.", "enabled" if use_amp else "disabled")

    scheduler: Optional[WarmupCosineScheduler] = None
    if lr_schedule == "cosine":
        scheduler = WarmupCosineScheduler(
            optimizer,
            max_lr=lr,
            total_steps=completed_steps + steps,
            warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio,
        )
        if scheduler_state_to_load is not None:
            scheduler.load_state_dict(scheduler_state_to_load)

    use_cuda_fp16 = (mixed_precision or precision == "fp16") and torch.cuda.is_available()
    use_bf16 = (precision == "bf16")
    scaler = torch.amp.GradScaler("cuda") if use_cuda_fp16 else None
    if scaler is not None and scaler_state_to_load is not None:
        scaler.load_state_dict(scaler_state_to_load)

    # Restore exact RNG states when resuming
    if rng_state_to_load is not None:
        if "python_rng" in rng_state_to_load:
            rng.setstate(rng_state_to_load["python_rng"])
        if "torch_rng" in rng_state_to_load:
            torch.set_rng_state(rng_state_to_load["torch_rng"])

    anomaly_monitor = AnomalyMonitor()
    early_stopper = EarlyStoppingController(patience=early_stopping_patience) if early_stopping_patience else None
    saved_interval_files: list[Path] = []
    start_time = time.time()
    run_tokens_seen = 0
    last_gradient_norm = 0.0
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
        if scheduler_state is not None:
            current_lr = _scheduled_learning_rate(
                scheduler_state["step"],
                scheduler_state["total_steps"],
                scheduler_state["warmup_steps"],
                scheduler_state["base_lr"],
                min_lr_ratio=min_lr_ratio,
            )
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = current_lr
        for x_batch, y_batch, target_count in microbatches:
            if use_cuda_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = model.compute_loss((x_batch, y_batch))
                if not torch.isfinite(loss).all().item():
                    raise FloatingPointError(f"Nonfinite training loss at step {step + 1}")
                scaler.scale(loss * (target_count / step_target_count)).backward()
            elif use_bf16:
                amp_dev = "cuda" if device.type == "cuda" else "cpu"
                with torch.amp.autocast(amp_dev, dtype=torch.bfloat16):
                    loss = model.compute_loss((x_batch, y_batch))
                (loss * (target_count / step_target_count)).backward()
            else:
                loss = model.compute_loss((x_batch, y_batch))
                if not torch.isfinite(loss).all().item():
                    raise FloatingPointError(f"Nonfinite training loss at step {step + 1}")
                (loss * (target_count / step_target_count)).backward()
            loss_total += float(loss.item()) * target_count
        if not math.isfinite(loss_total):
            raise FloatingPointError(f"Nonfinite accumulated training loss at step {step + 1}")
        if use_cuda_fp16:
            scaler.unscale_(optimizer)
        for parameter in model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all().item():
                raise FloatingPointError(f"Nonfinite gradient at step {step + 1}")
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
            model.parameters(), grad_clip, error_if_nonfinite=True,
        )
        grad_norm = float(grad_norm_tensor.item()) if isinstance(grad_norm_tensor, torch.Tensor) else float(grad_norm_tensor)
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"Nonfinite gradient norm at step {step + 1}")
        last_gradient_norm = grad_norm

        loss_val = loss_total / step_target_count
        anomaly_monitor.check_step(step + 1, loss_val, grad_norm)

        if use_cuda_fp16:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if scheduler_state is not None:
            scheduler_state["step"] += 1
        total_optimizer_steps += 1
        losses.append(loss_val)
        tokens_seen += step_target_count
        run_tokens_seen += step_target_count
        global_step = step + 1
        validation_loss = None
        stop_triggered = False

        if validation_samples is not None and global_step % validation_interval == 0:
            validation_loss = evaluate(model, validation_samples, device=device)
            val_losses.append({"step": global_step, "loss": validation_loss})
            if early_stopper is not None:
                es = early_stopper.update(global_step, validation_loss)
                stop_triggered = es["should_stop"]

        if (step + 1) % max(1, steps // 10) == 0 or step == completed_steps:
            elapsed = time.time() - start_time
            cur_lr = optimizer.param_groups[0]["lr"]
            logger.info(
                f"Step {global_step} - loss: {loss_val:.4f} - lr: {cur_lr:.6f} - grad_norm: {grad_norm:.4f} "
                f"- val: {validation_loss if validation_loss is not None else 'not scheduled'} "
                f"- tokens: {tokens_seen} - elapsed: {elapsed:.1f}s"
            )

        if (step + 1) % checkpoint_interval == 0:
            checkpoint_path_step = output_dir / f"checkpoint_step_{global_step}.pt"
            _save_checkpoint_exclusive(
                checkpoint_path_step,
                _checkpoint_state(
                    model, optimizer, scheduler, scaler, rng, config, global_step, total_optimizer_steps,
                    tokens_seen, tokenizer_path, vocab_size, losses, val_losses, training_data,
                    validation_data, train_file_sha256, validation_file_sha256, loss_val,
                    use_cuda_fp16 or use_bf16, device, start_time, accumulation_steps, seed,
                    resume_from or model_path, anomaly_monitor.summary(),
                    grad_norm, run_tokens_seen, lr_schedule, warmup_steps, scheduler_state,
                ),
            )
            saved_interval_files.append(checkpoint_path_step)
            if max_kept_checkpoints is not None and max_kept_checkpoints > 0:
                while len(saved_interval_files) > max_kept_checkpoints:
                    oldest = saved_interval_files.pop(0)
                    oldest.unlink(missing_ok=True)

        if stop_triggered:
            logger.info(f"Early stopping triggered at step {global_step}")
            break

    final_step = completed_steps + len(losses) - (len(state.get("losses") or []) if resume_from is not None else 0)
    final_state = _checkpoint_state(
        model, optimizer, scheduler, scaler, rng, config, final_step, total_optimizer_steps,
        tokens_seen, tokenizer_path, vocab_size, losses, val_losses, training_data,
        validation_data, train_file_sha256, validation_file_sha256, losses[-1],
        use_cuda_fp16 or use_bf16, device, start_time, accumulation_steps, seed,
        resume_from or model_path, anomaly_monitor.summary(),
        grad_norm, run_tokens_seen, lr_schedule, warmup_steps, scheduler_state,
    )
    _save_checkpoint_exclusive(final_path, final_state)

    if save_safetensors:
        meta_clean = {
            k: v for k, v in final_state.items()
            if k not in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict", "rng_state")
        }
        save_safetensors_checkpoint(
            output_dir / "safetensors_final",
            model,
            metadata=meta_clean,
            optimizer_state=final_state["optimizer_state_dict"],
            scheduler_state=final_state["scheduler_state_dict"],
            overwrite=False,
        )

    if experiment_tracker is not None:
        best_val = min((float(item["loss"]) for item in val_losses), default=None)
        experiment_tracker.log_experiment(
            dataset_version=str(training_data.get("dataset_version", "unknown")),
            tokenizer_version=portable_path_string(tokenizer_path) if tokenizer_path else "unknown",
            config=final_state["config"],
            hardware=final_state["hardware_info"],
            final_loss=losses[-1] if losses else None,
            best_checkpoint_path=final_path.as_posix(),
            best_val_loss=best_val,
            steps=final_step,
            tokens_seen=tokens_seen,
            optimizer_steps=total_optimizer_steps,
            wall_time_s=final_state["wall_time_s"],
            architecture_version=str(final_state["config"].get("architecture_version", "veyra-004")),
            tokenizer_digest=training_data.get("tokenizer_sha256"),
            dataset_digest=train_file_sha256,
            optimizer_name="AdamW",
            learning_rate=lr,
            scheduler_name=lr_schedule,
            gradient_statistics=anomaly_monitor.summary(),
            checkpoint_digest=_sha256_file(final_path),
            parent_checkpoint=str(resume_from or model_path) if (resume_from or model_path) else None,
            seed=seed,
        )

    logger.info(f"Training complete. Final checkpoint: {final_path} (losses: {len(losses)}, supervised tokens: {tokens_seen}, optimizer_steps: {total_optimizer_steps})")
    return final_path, model, losses


def _read_dataset(path: Path) -> dict[str, Any]:
    return load_dataset(path)


def _build_model_from_checkpoint_state(
    state: dict[str, Any],
    vocab_size: int,
    context_length: int,
) -> tuple[Config | Veyra005Config, VeyraPrime | Veyra005ForCausalLM]:
    config_data = state.get("config")
    if not isinstance(config_data, dict):
        raise ValueError("Checkpoint has no model configuration")
    sd = state["model_state_dict"]
    explicit_arch = str(config_data.get("architecture_version", "")).lower()
    if explicit_arch.startswith(("veyra-005", "veyra-006", "veyra-007", "veyra-008")):
        arch = explicit_arch
    elif explicit_arch:
        # An explicit non-005 identity (veyra-004 / veyra-prime) must win over
        # config-key heuristics that would misclassify GQA/SwiGLU VeyraPrime states.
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
        m7.load_state_dict(sd, strict=False)
        if cfg7.tie_word_embeddings:
            m7.lm_head.weight = m7.tok_embed.weight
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

    config_values = {
        key: config_data[key]
        for key in ("vocab_size", "context_length", "embed_dim", "num_layers", "num_heads", "hidden_dim")
        if key in config_data
    }
    config_values.update({
        key: config_data[key]
        for key in ("dropout", "architecture_version")
        if key in config_data
    })
    config_values.update({
        "positional_encoding": config_data.get("positional_encoding", "learned"),
        "normalization": config_data.get("normalization", "layernorm"),
        "feed_forward_type": config_data.get("feed_forward_type", "gelu"),
        "num_kv_heads": config_data.get("num_kv_heads", config_values.get("num_heads", 4)),
    })
    config = Config(**config_values)
    if config.vocab_size != vocab_size:
        raise ValueError("Checkpoint and dataset vocabularies do not match")
    if config.context_length != context_length:
        raise ValueError("Checkpoint and dataset context lengths do not match")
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
    checkpoint_manifest_hash = state.get("tokenizer_manifest_sha256")
    dataset_manifest_hash = dataset.get("tokenizer_manifest_sha256")
    if (
        checkpoint_manifest_hash
        and dataset_manifest_hash
        and checkpoint_manifest_hash != dataset_manifest_hash
    ):
        raise ValueError("Checkpoint tokenizer manifest does not match the training dataset")
    if tokenizer_path:
        tokenizer_file = resolve_portable_path(tokenizer_path)
        actual_hash = _sha256_file(tokenizer_file)
        if dataset_hash and actual_hash != dataset_hash:
            raise ValueError("Training dataset tokenizer hash does not match the tokenizer file")
        if checkpoint_hash and actual_hash != checkpoint_hash:
            raise ValueError("Checkpoint tokenizer hash does not match the tokenizer file")
        if checkpoint_manifest_hash or dataset_manifest_hash:
            manifest_path = tokenizer_file.parent / "manifest.json"
            if not manifest_path.is_file():
                raise ValueError("Tokenizer release manifest is missing")
            actual_manifest_hash = _sha256_file(manifest_path)
            if dataset_manifest_hash and actual_manifest_hash != dataset_manifest_hash:
                raise ValueError("Training dataset tokenizer manifest does not match the manifest file")
            if checkpoint_manifest_hash and actual_manifest_hash != checkpoint_manifest_hash:
                raise ValueError("Checkpoint tokenizer manifest does not match the manifest file")
        tokenizer = Tokenizer.from_file(str(tokenizer_file))
        if tokenizer.get_vocab_size() != vocab_size:
            raise ValueError("Tokenizer vocabulary does not match the training dataset")


def _validate_dataset_tokenizer_identity(
    dataset: dict[str, Any],
    dataset_path: Path,
    vocab_size: int,
) -> None:
    tokenizer_hash = dataset.get("tokenizer_sha256")
    manifest_hash = dataset.get("tokenizer_manifest_sha256")
    if not tokenizer_hash and not manifest_hash:
        return
    tokenizer_path = dataset.get("tokenizer_path")
    if not isinstance(tokenizer_path, (str, Path)) or not tokenizer_path:
        raise ValueError(f"{dataset_path} records tokenizer fingerprints without a tokenizer path")
    tokenizer_file = resolve_portable_path(tokenizer_path)
    if not tokenizer_file.is_file():
        raise FileNotFoundError(f"Dataset tokenizer does not exist: {tokenizer_file}")
    if tokenizer_hash and _sha256_file(tokenizer_file) != tokenizer_hash:
        raise ValueError(f"{dataset_path} tokenizer fingerprint does not match the tokenizer file")

    manifest_path = tokenizer_file.parent / "manifest.json"
    if manifest_hash:
        if not manifest_path.is_file():
            raise ValueError(f"{dataset_path} tokenizer release manifest is missing")
        if _sha256_file(manifest_path) != manifest_hash:
            raise ValueError(f"{dataset_path} tokenizer manifest fingerprint does not match")
        tokenizer, manifest = load_tokenizer_release(
            tokenizer_file.parent,
            expected_fingerprint=tokenizer_hash,
        )
        if dataset.get("tokenizer_release_version") != manifest["tokenizer_version"]:
            raise ValueError(f"{dataset_path} tokenizer release version does not match")
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_file))
    if tokenizer.get_vocab_size() != vocab_size:
        raise ValueError(f"{dataset_path} tokenizer vocabulary does not match the dataset")


def _checkpoint_state(
    model: Union[VeyraPrime, Veyra005ForCausalLM],
    optimizer: AdamW,
    scheduler: Optional[WarmupCosineScheduler],
    scaler: Any,
    rng: random.Random,
    config: Union[Config, Veyra005Config],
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
    gradient_statistics: dict[str, Any],
    gradient_norm: float,
    run_tokens_seen: int,
    lr_schedule: str,
    warmup_steps: int,
    scheduler_state: dict[str, Any] | None,
) -> dict[str, Any]:
    elapsed = max(time.time() - start_time, 1e-12)
    if isinstance(config, (Veyra005Config, Veyra007Config)):
        cfg_dict = config.to_dict()
    else:
        cfg_dict = {
            "vocab_size": config.vocab_size,
            "vocab_size": config.vocab_size,
            "context_length": config.context_length,
            "embed_dim": config.embed_dim,
            "num_layers": config.num_layers,
            "num_heads": config.num_heads,
            "hidden_dim": config.hidden_dim,
            "dropout": getattr(config, "dropout", 0.1),
            "positional_encoding": getattr(config, "positional_encoding", "learned"),
            "normalization": getattr(config, "normalization", "layernorm"),
            "feed_forward_type": getattr(config, "feed_forward_type", "gelu"),
            "num_kv_heads": getattr(config, "num_kv_heads", config.num_heads),
            **(
                {"architecture_version": config.architecture_version}
                if hasattr(config, "architecture_version")
                else {}
            ),
        }
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "rng_state": {
            "python_rng": rng.getstate(),
            "torch_rng": torch.get_rng_state(),
        },
        "step": step,
        "optimizer_steps": optimizer_steps,
        "tokens_seen": meaningful_tokens_seen,
        "meaningful_tokens_seen": meaningful_tokens_seen,
        "config": cfg_dict,
        "tokenizer_path": portable_path_string(tokenizer_path) if tokenizer_path else "",
        "tokenizer_sha256": training_data.get("tokenizer_sha256"),
        "tokenizer_manifest_sha256": training_data.get("tokenizer_manifest_sha256"),
        "tokenizer_release_version": training_data.get("tokenizer_release_version"),
        "tokenizer_identity_status": (
            "fingerprint_recorded"
            if training_data.get("tokenizer_sha256")
            else "unverified"
        ),
        "vocab_size": vocab_size,
        "dataset_version": training_data.get("dataset_version"),
        "dataset_manifest_sha256": training_data.get("manifest_sha256"),
        "dataset_file_sha256": training_file_sha256,
        "training_document_hashes": sorted(
            document["normalized_content_sha256"]
            for document in training_data.get("documents", [])
            if isinstance(document, dict)
            and isinstance(document.get("normalized_content_sha256"), str)
        ),
        "validation_dataset_manifest_sha256": (
            validation_data.get("manifest_sha256") if validation_data else None
        ),
        "validation_dataset_file_sha256": validation_file_sha256,
        "losses": losses,
        "validation_losses": validation_losses,
        "loss": loss,
        "gradient_statistics": gradient_statistics,
        "gradient_norm": gradient_norm,
        "tokens_per_second": run_tokens_seen / elapsed,
        "lr_schedule": lr_schedule,
        "warmup_steps": warmup_steps,
        "scheduler_state_dict": scheduler_state,
        "accumulation_steps": accumulation_steps,
        "mixed_precision": mixed_precision,
        "seed": seed,
        "parent_checkpoint": str(parent_checkpoint) if parent_checkpoint else None,
        "hardware_info": inspect_hardware(device),
        "wall_time_s": elapsed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("datasets/processed/train.pt"))
    parser.add_argument("--val-data", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--validation-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--mixed-precision", action="store_true", default=False)
    parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--lr-schedule", choices=("constant", "warmup_cosine"), default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    args = parser.parse_args()
    train(
        data_path=args.data, steps=args.steps, batch_size=args.batch_size,
        output_dir=args.output_dir, val_data_path=args.val_data,
        validation_interval=args.validation_interval, seed=args.seed,
        lr=args.lr, resume_from=args.resume,
        accumulation_steps=args.accumulation_steps,
        mixed_precision=args.mixed_precision,
        precision=args.precision,
        lr_schedule=args.lr_schedule, warmup_steps=args.warmup_steps,
    )
