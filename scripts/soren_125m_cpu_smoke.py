#!/usr/bin/env python3
"""Full-size Soren-125M CPU training smoke test with an honest throughput report.

Builds the real 124,278,528-parameter Soren-125M model and runs a handful of
optimizer steps on deterministic synthetic token batches through the training
primitives of :mod:`ml.training.train_loop` (``compute_loss``, backward,
gradient clipping, AdamW). It measures wall time, supervised tokens/sec and
peak RSS, writes a checkpoint, reloads it through :mod:`ml.models.loader` and
verifies the parameter count and the loss value against the in-memory model.

What this is: **CPU synthetic smoke - not pretraining, not a quality claim**.
There is no real dataset and no GPU here, so the number says nothing about
model quality and is not a GPU throughput measurement. Any GPU figure derived
from it would be a rough scaling assumption, not a measurement.

Usage::

    python scripts/soren_125m_cpu_smoke.py --steps 2 --batch-size 1 --seq-len 64 \
        --output-dir checkpoints/soren-125m-cpu-smoke

    # Resolve the 125M plan and the memory estimate without building weights:
    python scripts/soren_125m_cpu_smoke.py --dry-run

The script refuses to run when free RAM is below the estimated training need
(weights + gradients + AdamW moments + activations + runtime overhead); it
never silently shrinks the model.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import psutil
import torch

from ml.models.loader import load_any_checkpoint
from ml.models.scaling import estimate_memory_profile
from ml.models.soren import build_soren_125m, soren_125m_config
from ml.models.veyra007_008 import Veyra007Config

SMOKE_LABEL = "CPU synthetic smoke - not pretraining, not a quality claim"

MB = 1024 * 1024
DEFAULT_SEED = 1234
DEFAULT_LR = 1e-4
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_GRAD_CLIP = 1.0
CHECKPOINT_FILENAME = "soren_125m_cpu_smoke.pt"
EVAL_LOSS_ATOL = 1e-5
# Process overhead measured on top of tensor memory: torch runtime, allocator
# arenas, Python objects and checkpoint buffers. Observed ~430 MB at seq_len 16
# on the smoke machine, so 384 MiB is a floor, not an optimistic guess.
RUNTIME_OVERHEAD_MB = 384.0


class InsufficientMemoryError(RuntimeError):
    """Raised when the machine does not have enough free RAM for the requested run."""


@dataclass(frozen=True)
class SmokePlan:
    """Everything that defines one smoke run; serialized into the JSON summary."""

    steps: int = 2
    batch_size: int = 1
    seq_len: int = 64
    seed: int = DEFAULT_SEED
    lr: float = DEFAULT_LR
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    grad_clip: float = DEFAULT_GRAD_CLIP

    def validate(self) -> None:
        if self.steps <= 0 or self.batch_size <= 0 or self.seq_len < 2:
            raise ValueError("steps and batch_size must be positive and seq_len must be >= 2")
        if self.lr <= 0 or self.grad_clip <= 0:
            raise ValueError("lr and grad_clip must be positive")

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.seq_len

    @property
    def total_tokens(self) -> int:
        return self.steps * self.tokens_per_step

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["tokens_per_step"] = self.tokens_per_step
        payload["total_tokens"] = self.total_tokens
        return payload


# ---------------------------------------------------------------------------
# Environment and memory preflight
# ---------------------------------------------------------------------------


def collect_environment() -> dict:
    """Describe the machine honestly: CPU, RAM, torch version and thread settings."""
    vm = psutil.virtual_memory()
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": platform.processor() or "unknown",
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_threads": psutil.cpu_count(logical=True) or os.cpu_count(),
        "ram_total_mb": round(vm.total / MB, 1),
        "ram_available_mb": round(vm.available / MB, 1),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "torch_threads": torch.get_num_threads(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "cuda_available": torch.cuda.is_available(),
    }


def estimate_training_memory_mb(
    config: Veyra007Config,
    *,
    batch_size: int,
    seq_len: int,
    precision: str = "fp32",
) -> float:
    """Estimated peak training RAM (MB): tensors from the scaling model + runtime overhead."""
    profile = estimate_memory_profile(config, batch_size=batch_size, seq_len=seq_len, precision=precision)
    return profile.total_training_bytes / MB + RUNTIME_OVERHEAD_MB


def preflight_report(*, required_mb: float, available_mb: float) -> dict:
    """Non-raising view of the memory gate, used by ``--dry-run`` and the summary."""
    return {
        "estimated_need_mb": round(required_mb, 1),
        "available_mb": round(available_mb, 1),
        "would_refuse": available_mb < required_mb,
    }


def check_memory_preflight(*, required_mb: float, available_mb: float) -> dict:
    """Refuse to run when free RAM is below the estimated need; never shrink silently."""
    report = preflight_report(required_mb=required_mb, available_mb=available_mb)
    if report["would_refuse"]:
        raise InsufficientMemoryError(
            f"Refusing to run: estimated need {required_mb:.0f} MB > available RAM "
            f"{available_mb:.0f} MB. Close other processes or lower --batch-size/--seq-len; "
            "the 125M architecture itself is never shrunk."
        )
    report["refused"] = False
    return report


# ---------------------------------------------------------------------------
# Deterministic synthetic data
# ---------------------------------------------------------------------------


def make_synthetic_batch(
    config: Veyra007Config,
    *,
    batch_size: int,
    seq_len: int,
    seed: int,
    step: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic next-token batch: ``y`` is ``x`` shifted by one (last target wraps).

    Same ``(batch_size, seq_len, seed, step, vocab_size)`` always yields the same
    tensors, so a loss value can be reproduced after a checkpoint reload.
    """
    if batch_size <= 0 or seq_len < 2:
        raise ValueError("batch_size must be positive and seq_len must be >= 2")
    generator = torch.Generator().manual_seed(seed + step)
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len), generator=generator)
    target_ids = torch.roll(input_ids, shifts=-1, dims=1)
    target_ids[:, -1] = input_ids[:, 0]
    return input_ids, target_ids


# ---------------------------------------------------------------------------
# Training (train_loop primitives)
# ---------------------------------------------------------------------------


def train_smoke_steps(model: torch.nn.Module, config: Veyra007Config, plan: SmokePlan) -> dict:
    """Run ``plan.steps`` real optimizer steps and measure time, tokens/sec and peak RSS."""
    process = psutil.Process()
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=plan.lr,
        weight_decay=plan.weight_decay,
        foreach=False,  # avoid the extra foreach temporaries: peak RAM matters here
    )
    losses: list[float] = []
    grad_norms: list[float] = []
    step_seconds: list[float] = []
    rss_samples_mb: list[float] = [process.memory_info().rss / MB]

    for step in range(plan.steps):
        input_ids, target_ids = make_synthetic_batch(
            config,
            batch_size=plan.batch_size,
            seq_len=plan.seq_len,
            seed=plan.seed,
            step=step,
        )
        optimizer.zero_grad(set_to_none=True)
        started = time.perf_counter()
        loss = model.compute_loss((input_ids, target_ids))
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), plan.grad_clip))
        optimizer.step()
        step_seconds.append(time.perf_counter() - started)
        losses.append(float(loss.detach()))
        grad_norms.append(grad_norm)
        rss_samples_mb.append(process.memory_info().rss / MB)

    train_time_s = sum(step_seconds)
    tokens = plan.total_tokens
    tokens_per_second = tokens / train_time_s if train_time_s > 0 else 0.0
    peak_mb, peak_source = peak_rss_mb(process)
    return {
        "losses": losses,
        "grad_norms": grad_norms,
        "step_time_s": [round(value, 4) for value in step_seconds],
        "train_wall_time_s": round(train_time_s, 4),
        "tokens": tokens,
        "tokens_per_second": round(tokens_per_second, 2),
        "sampled_rss_max_mb": round(max(rss_samples_mb), 1),
        "peak_rss_mb": peak_mb,
        "peak_rss_source": peak_source,
    }


def peak_rss_mb(process: psutil.Process | None = None) -> tuple[float, str]:
    """Peak resident set size of this process in MB, with the source that produced it."""
    process = process or psutil.Process()
    info = process.memory_info()
    peak = getattr(info, "peak_wset", None)  # Windows: true high-water mark
    if peak is not None:
        return round(peak / MB, 1), "psutil peak_wset"
    if sys.platform.startswith("linux"):
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1), "getrusage ru_maxrss"
    return round(info.rss / MB, 1), "psutil rss"


# ---------------------------------------------------------------------------
# Checkpoint save / reload verification
# ---------------------------------------------------------------------------


def save_smoke_checkpoint(
    path: Path,
    model: torch.nn.Module,
    config: Veyra007Config,
    *,
    losses: list[float],
    eval_loss: float,
    steps: int,
    batch_size: int,
    seq_len: int,
    tokens_seen: int,
) -> Path:
    """Write a loader-compatible weights-only checkpoint plus the loss being verified."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.to_dict(),
            "architecture_version": config.architecture_version,
            "step": steps,
            "optimizer_steps": steps,
            "tokens_seen": tokens_seen,
            "loss": losses[-1],
            "losses": losses,
            "eval_loss": eval_loss,
            "smoke": {
                "label": SMOKE_LABEL,
                "batch_size": batch_size,
                "seq_len": seq_len,
                "optimizer_state_saved": False,
            },
        },
        path,
    )
    return path


@torch.no_grad()
def compute_eval_loss(model: torch.nn.Module, eval_batch: tuple[torch.Tensor, torch.Tensor]) -> float:
    """Loss on a fixed batch, with the model in eval mode (no weights are changed)."""
    was_training = model.training
    model.eval()
    try:
        return float(model.compute_loss(eval_batch))
    finally:
        model.train(was_training)


def verify_checkpoint_reload(
    path: Path,
    *,
    expected_parameter_count: int,
    expected_eval_loss: float,
    eval_batch: tuple[torch.Tensor, torch.Tensor],
    tolerance: float = EVAL_LOSS_ATOL,
) -> dict:
    """Reload through ``ml.models.loader`` and verify parameter count and loss value."""
    model, _state, config = load_any_checkpoint(path, device="cpu")
    parameter_count = model.num_parameters()
    config_parameter_count = config.param_estimate()
    reloaded_eval_loss = compute_eval_loss(model, eval_batch)
    delta = abs(reloaded_eval_loss - expected_eval_loss)
    verified = (
        parameter_count == expected_parameter_count
        and config_parameter_count == expected_parameter_count
        and delta <= tolerance
    )
    return {
        "verified": verified,
        "parameter_count": parameter_count,
        "config_parameter_count": config_parameter_count,
        "expected_parameter_count": expected_parameter_count,
        "eval_loss_expected": round(expected_eval_loss, 6),
        "eval_loss_reloaded": round(reloaded_eval_loss, 6),
        "eval_loss_delta": round(delta, 8),
        "tolerance": tolerance,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Full-size Soren-125M CPU training smoke: measures honest CPU throughput on "
            "synthetic data, verifies checkpoint reload, and makes no quality claim."
        ),
    )
    parser.add_argument("--steps", type=int, default=2, help="Optimizer steps (default: 2)")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (default: 1)")
    parser.add_argument("--seq-len", type=int, default=64, help="Sequence length (default: 64)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Seed (default: {DEFAULT_SEED})")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help=f"Learning rate (default: {DEFAULT_LR})")
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP, help="Gradient clip norm")
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Override torch CPU threads (default: torch/OMP_NUM_THREADS)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "soren-125m-cpu-smoke",
        help="Checkpoint output directory",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve the 125M plan, parameter count and memory estimate without building or training",
    )
    return parser


def _plan_from_args(args: argparse.Namespace) -> SmokePlan:
    return SmokePlan(
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        seed=args.seed,
        lr=args.lr,
        grad_clip=args.grad_clip,
    )


def _summary_header(config: Veyra007Config, plan: SmokePlan, environment: dict) -> dict:
    return {
        "label": SMOKE_LABEL,
        "model": {
            "name": "Soren-125M",
            "architecture_version": config.architecture_version,
            "parameter_count": config.param_estimate(),
            "active_parameters_per_token": config.active_params_per_token(),
        },
        "plan": plan.to_dict(),
        "environment": environment,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.threads is not None:
        if args.threads <= 0:
            print(json.dumps({"label": SMOKE_LABEL, "error": "--threads must be positive"}))
            return 2
        torch.set_num_threads(args.threads)

    try:
        plan = _plan_from_args(args)
        plan.validate()
    except ValueError as exc:
        print(json.dumps({"label": SMOKE_LABEL, "error": str(exc)}))
        return 2

    config = soren_125m_config()
    environment = collect_environment()
    required_mb = estimate_training_memory_mb(config, batch_size=plan.batch_size, seq_len=plan.seq_len)
    preflight = preflight_report(required_mb=required_mb, available_mb=environment["ram_available_mb"])

    if args.dry_run:
        summary = _summary_header(config, plan, environment)
        summary.update(
            {
                "mode": "dry-run",
                "memory_preflight": preflight,
                "training": None,
                "checkpoint": None,
                "notes": [
                    SMOKE_LABEL,
                    "Dry run: the 125M plan was resolved from the architecture config; no weights were allocated and nothing was trained.",
                ],
            }
        )
        print(json.dumps(summary, indent=2))
        return 0

    try:
        memory_report = check_memory_preflight(
            required_mb=required_mb,
            available_mb=environment["ram_available_mb"],
        )
    except InsufficientMemoryError as exc:
        summary = _summary_header(config, plan, environment)
        summary.update(
            {
                "mode": "run",
                "memory_preflight": {**preflight, "refused": True},
                "error": str(exc),
                "training": None,
                "checkpoint": None,
            }
        )
        print(json.dumps(summary, indent=2))
        return 2

    checkpoint_path = args.output_dir / CHECKPOINT_FILENAME
    if checkpoint_path.exists():
        print(
            json.dumps(
                {
                    "label": SMOKE_LABEL,
                    "error": f"Refusing to overwrite existing checkpoint: {checkpoint_path}",
                }
            )
        )
        return 2

    started = time.perf_counter()
    model, model_config = build_soren_125m()
    parameter_count = model.num_parameters()
    training = train_smoke_steps(model, model_config, plan)

    eval_batch = make_synthetic_batch(
        model_config,
        batch_size=plan.batch_size,
        seq_len=plan.seq_len,
        seed=plan.seed + 1,
    )
    eval_loss = compute_eval_loss(model, eval_batch)

    save_smoke_checkpoint(
        checkpoint_path,
        model,
        model_config,
        losses=training["losses"],
        eval_loss=eval_loss,
        steps=plan.steps,
        batch_size=plan.batch_size,
        seq_len=plan.seq_len,
        tokens_seen=training["tokens"],
    )
    reload_report = verify_checkpoint_reload(
        checkpoint_path,
        expected_parameter_count=parameter_count,
        expected_eval_loss=eval_loss,
        eval_batch=eval_batch,
    )
    total_wall_time_s = time.perf_counter() - started
    peak_mb, peak_source = peak_rss_mb()

    summary = _summary_header(model_config, plan, environment)
    summary.update(
        {
            "mode": "run",
            "memory_preflight": memory_report,
            "training": training,
            "checkpoint": {
                "path": str(checkpoint_path),
                "size_mb": round(checkpoint_path.stat().st_size / MB, 1),
                "reload_verification": reload_report,
            },
            "timing": {
                "total_wall_time_s": round(total_wall_time_s, 2),
                "train_wall_time_s": training["train_wall_time_s"],
                "checkpoint_and_reload_excluded_from_tokens_per_second": True,
            },
            "peak_rss_mb": peak_mb,
            "peak_rss_source": peak_source,
            "notes": [
                SMOKE_LABEL,
                "Synthetic random tokens only: losses are pipeline evidence, not learning or quality evidence.",
                "The checkpoint stores model weights (not optimizer state) to fit the smoke machine's disk budget.",
            ],
        }
    )
    print(json.dumps(summary, indent=2))
    return 0 if reload_report["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
