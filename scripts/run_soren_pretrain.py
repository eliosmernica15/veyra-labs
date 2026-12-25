#!/usr/bin/env python3
"""Plan (default) or run a Soren-125M pretraining job.

This is the training entry point used by the remote job image
(``Dockerfile.train``). It resolves the Soren-125M architecture from
``ml.models.soren.build_soren_125m``, verifies the dataset manifest, checks the
budget policy and prints the resolved plan. ``--execute`` additionally requires
an approved budget and a CUDA GPU; the CPU smoke path lives in the test suite
(``tests/unit/test_soren_remote_orchestrator.py``), not here.

Usage::

    python scripts/run_soren_pretrain.py \\
        --config configs/training/soren_125m_pretrain.yaml \\
        --data-manifest datasets/soren/dataset_manifest.json \\
        --output-dir checkpoints/soren-125m

    # Only after the owner approves a budget and a GPU worker is available:
    python scripts/run_soren_pretrain.py ... --execute

    # Print the exact `hf jobs run` argv, CLI capabilities and budget verdict
    # without executing or submitting anything:
    python scripts/run_soren_pretrain.py ... --preflight

The ``--config`` YAML is flat and may contain ``data_path`` (required),
``val_data_path``, ``steps``, ``batch_size``, ``lr``, ``weight_decay``,
``grad_clip``, ``checkpoint_interval``, ``accumulation_steps``,
``warmup_steps``, ``min_lr_ratio``, ``precision`` (fp32/fp16/bf16),
``validation_interval``, ``seed``, ``gradient_checkpointing`` and
``early_stop_patience``.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from ml.models.scaling import estimate_memory_profile
from ml.models.soren import build_soren_125m
from ml.models.veyra007_008 import Veyra007Config
from ml.training.job_launcher import (
    DEFAULT_BUDGET_PATH,
    DEFAULT_JOB_CONFIG_PATH,
    BudgetExceededError,
    BudgetPolicy,
    JobLauncherError,
    RemoteJobConfig,
    budget_report,
    file_sha256,
    load_budget,
    load_job_config,
    load_yaml_mapping,
    require_budget,
)
from ml.training.train_loop import train

DATASET_MANIFEST_SCHEMA = "soren.dataset_manifest.v1"
MEMORY_SAFETY_MARGIN = 1.25

_REQUIRED_DATASET_FIELDS = (
    "schema",
    "dataset_id",
    "revision",
    "sources",
    "splits",
    "dedup_report_sha256",
    "contamination_report_sha256",
    "token_count_by_domain",
    "license_matrix_sha256",
)
_DATASET_SHA_FIELDS = (
    "dedup_report_sha256",
    "contamination_report_sha256",
    "license_matrix_sha256",
)

REQUIRED_TRAINING_KEYS = ("data_path",)
TRAINING_DEFAULTS: dict[str, object] = {
    "steps": 2000,
    "batch_size": 4,
    "lr": 3e-4,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "checkpoint_interval": 100,
    "accumulation_steps": 1,
    "warmup_steps": 100,
    "min_lr_ratio": 0.1,
    "precision": "bf16",
    "validation_interval": 100,
    "seed": 42,
    "gradient_checkpointing": False,
}
OPTIONAL_TRAINING_KEYS = ("val_data_path", "early_stop_patience")
ALLOWED_TRAINING_KEYS = (
    set(REQUIRED_TRAINING_KEYS) | set(TRAINING_DEFAULTS) | set(OPTIONAL_TRAINING_KEYS)
)
PRECISIONS = ("fp32", "fp16", "bf16")

_PLACEHOLDER = re.compile(r"^<.*>$|^(unknown|tbd|todo)$", re.IGNORECASE)
_SHA256_HEX = re.compile(r"[a-f0-9]{64}")


class DatasetManifestError(RuntimeError):
    """Raised when the dataset manifest is missing or fails verification."""


class TrainingConfigError(RuntimeError):
    """Raised when the training config is invalid."""


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def _is_placeholder(value: object) -> bool:
    return isinstance(value, str) and bool(_PLACEHOLDER.match(value.strip()))


def load_dataset_manifest(path: str | Path) -> tuple[dict, str]:
    """Verify a dataset manifest and return ``(payload, file_sha256)``."""
    source = Path(path)
    if not source.is_file():
        raise DatasetManifestError(f"Dataset manifest not found: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetManifestError(f"Dataset manifest {source} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise DatasetManifestError(f"Dataset manifest {source} must be a JSON object")

    problems: list[str] = []
    missing = [name for name in _REQUIRED_DATASET_FIELDS if name not in payload]
    if missing:
        problems.append("missing fields: " + ", ".join(missing))
    if payload.get("schema") != DATASET_MANIFEST_SCHEMA:
        problems.append(
            f"schema must be {DATASET_MANIFEST_SCHEMA!r}, got {payload.get('schema')!r}"
        )
    for name in ("dataset_id", "revision"):
        value = payload.get(name)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{name} must be a non-empty string")
        elif _is_placeholder(value):
            problems.append(f"{name} is still a placeholder ({value!r})")
    sources = payload.get("sources")
    if not isinstance(sources, list) or not sources:
        problems.append("sources must be a non-empty list")
    else:
        for index, item in enumerate(sources):
            if not isinstance(item, dict) or not str(item.get("uri") or "").strip():
                problems.append(f"sources[{index}] must be an object with a uri")
    splits = payload.get("splits")
    if not isinstance(splits, dict) or not splits:
        problems.append("splits must be a non-empty object")
    else:
        for name, count in splits.items():
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                problems.append(f"splits.{name} must be a non-negative integer")
        train_count = splits.get("train")
        if isinstance(train_count, int) and not isinstance(train_count, bool) and train_count <= 0:
            problems.append("splits.train must be positive for a pretraining run")
    for name in _DATASET_SHA_FIELDS:
        value = payload.get(name)
        if not isinstance(value, str) or not _SHA256_HEX.fullmatch(value):
            problems.append(f"{name} must be a lowercase hex SHA-256")
    if not isinstance(payload.get("token_count_by_domain"), dict):
        problems.append("token_count_by_domain must be an object")

    if problems:
        raise DatasetManifestError(
            f"Dataset manifest failed verification ({source}): " + "; ".join(problems)
        )
    return payload, file_sha256(source)


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise TrainingConfigError(f"{name} must be a positive integer, got {value!r}")
    return value


def load_training_config(path: str | Path) -> dict[str, object]:
    """Load and validate the Soren pretraining config (flat YAML)."""
    source = Path(path)
    data = load_yaml_mapping(source)
    unknown = sorted(set(data) - ALLOWED_TRAINING_KEYS)
    if unknown:
        raise TrainingConfigError(
            f"{source}: unknown keys: {', '.join(unknown)}. "
            f"Allowed keys: {', '.join(sorted(ALLOWED_TRAINING_KEYS))}."
        )
    missing = [name for name in REQUIRED_TRAINING_KEYS if not str(data.get(name) or "").strip()]
    if missing:
        raise TrainingConfigError(f"{source}: missing required keys: {', '.join(missing)}")

    resolved: dict[str, object] = {}
    for name, default in TRAINING_DEFAULTS.items():
        resolved[name] = data.get(name, default)
    for name in OPTIONAL_TRAINING_KEYS:
        if name in data:
            resolved[name] = data[name]
    resolved["data_path"] = str(data["data_path"])

    for name in ("steps", "batch_size", "checkpoint_interval", "accumulation_steps", "validation_interval"):
        resolved[name] = _positive_int(resolved[name], name)
    warmup = resolved["warmup_steps"]
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise TrainingConfigError(f"warmup_steps must be a non-negative integer, got {warmup!r}")
    seed = resolved["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TrainingConfigError(f"seed must be an integer, got {seed!r}")
    for name in ("lr", "grad_clip"):
        value = resolved[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise TrainingConfigError(f"{name} must be positive, got {value!r}")
    for name in ("weight_decay", "min_lr_ratio"):
        value = resolved[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise TrainingConfigError(f"{name} must be non-negative, got {value!r}")
    if float(resolved["min_lr_ratio"]) > 1:
        raise TrainingConfigError("min_lr_ratio must be in [0, 1]")
    if resolved["precision"] not in PRECISIONS:
        raise TrainingConfigError(
            f"precision must be one of {', '.join(PRECISIONS)}, got {resolved['precision']!r}"
        )
    if not isinstance(resolved["gradient_checkpointing"], bool):
        raise TrainingConfigError("gradient_checkpointing must be true or false")
    patience = resolved.get("early_stop_patience")
    if patience is not None:
        resolved["early_stop_patience"] = _positive_int(patience, "early_stop_patience")
    validation = resolved.get("val_data_path")
    if validation is not None and not str(validation).strip():
        raise TrainingConfigError("val_data_path must be a non-empty path when set")
    return resolved


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


@dataclass
class TrainingPlan:
    dry_run: bool
    config_path: Path
    config_sha256: str
    dataset_manifest_path: Path
    dataset_manifest_sha256: str
    dataset_id: str
    dataset_revision: str
    output_dir: Path
    checkpoint_prefix: str
    parameter_count: int
    soren_config: Veyra007Config
    training: dict[str, object]
    job: RemoteJobConfig
    budget_policy: BudgetPolicy
    budget: dict[str, object]
    estimated_cost_usd: float
    estimated_training_mb: float
    required_gpu_memory_gb: float

    def to_dict(self) -> dict[str, object]:
        return {
            "dry_run": self.dry_run,
            "model": {"name": "Soren-125M", "parameter_count": self.parameter_count},
            "config": {"path": str(self.config_path), "sha256": self.config_sha256},
            "dataset_manifest": {
                "path": str(self.dataset_manifest_path),
                "sha256": self.dataset_manifest_sha256,
                "dataset_id": self.dataset_id,
                "revision": self.dataset_revision,
            },
            "output_dir": str(self.output_dir),
            "checkpoint_prefix": self.checkpoint_prefix,
            "hardware": {
                "requires_cuda": True,
                "flavor": self.job.hardware_flavor,
                "gpu_count": self.job.gpu_count,
                "precision": self.training["precision"],
                "estimated_training_mb": round(self.estimated_training_mb, 2),
                "required_gpu_memory_gb_with_margin": round(self.required_gpu_memory_gb, 2),
            },
            "budget": self.budget,
            "estimated_cost_usd": self.estimated_cost_usd,
            "training": {
                key: self.training[key]
                for key in (
                    "steps",
                    "batch_size",
                    "accumulation_steps",
                    "lr",
                    "precision",
                    "checkpoint_interval",
                    "warmup_steps",
                    "min_lr_ratio",
                    "seed",
                )
            },
        }


def build_plan(args: argparse.Namespace) -> TrainingPlan:
    """Resolve model, data manifest, hardware estimate and budget check."""
    training = load_training_config(args.config)
    manifest, manifest_sha256 = load_dataset_manifest(args.data_manifest)
    job = load_job_config(args.job_config)
    budget_policy = load_budget(args.budget)

    model, soren_config = build_soren_125m()
    parameter_count = soren_config.param_estimate()
    del model  # only the architecture config is needed for the plan

    precision = str(training["precision"])
    profile = estimate_memory_profile(
        soren_config,
        batch_size=int(training["batch_size"]),
        seq_len=soren_config.context_length,
        precision=precision,
    )
    estimated_mb = profile.total_training_bytes / (1024 * 1024)
    required_gpu_memory_gb = (
        profile.total_training_bytes * MEMORY_SAFETY_MARGIN / (1024 ** 3)
    )
    estimated_cost = job.estimated_cost_usd

    return TrainingPlan(
        dry_run=not args.execute,
        config_path=Path(args.config),
        config_sha256=file_sha256(args.config),
        dataset_manifest_path=Path(args.data_manifest),
        dataset_manifest_sha256=manifest_sha256,
        dataset_id=str(manifest.get("dataset_id", "")),
        dataset_revision=str(manifest.get("revision", "")),
        output_dir=Path(args.output_dir),
        checkpoint_prefix=job.checkpoint_prefix or "(not configured)",
        parameter_count=parameter_count,
        soren_config=soren_config,
        training=training,
        job=job,
        budget_policy=budget_policy,
        budget=budget_report(budget_policy, estimated_cost),
        estimated_cost_usd=estimated_cost,
        estimated_training_mb=estimated_mb,
        required_gpu_memory_gb=required_gpu_memory_gb,
    )


def format_plan(plan: TrainingPlan) -> str:
    budget = plan.budget
    if budget["ok"]:
        budget_line = (
            f"PASS (estimated ${plan.estimated_cost_usd:,.2f} of "
            f"${budget['per_job_cap_usd']:,.2f} per-job cap, "
            f"${budget['approved_cap_usd']:,.2f} approved)"
        )
    else:
        budget_line = "REFUSED - " + str(budget["reason"])
    lines = [
        f"Soren-125M pretrain plan ({'execute' if not plan.dry_run else 'dry-run'})",
        f"  model:             Soren-125M ({plan.parameter_count:,} parameters)",
        f"  config:            {plan.config_path} (sha256 {plan.config_sha256})",
        f"  dataset manifest:  {plan.dataset_manifest_path} (sha256 {plan.dataset_manifest_sha256})",
        f"    dataset:         {plan.dataset_id} @ {plan.dataset_revision}",
        f"  output dir:        {plan.output_dir}",
        f"  checkpoint prefix: {plan.checkpoint_prefix}",
        "  hardware requirements:",
        f"    CUDA GPU required: yes ({plan.job.gpu_count}x {plan.job.hardware_flavor or 'unconfigured flavor'})",
        f"    precision:         {plan.training['precision']}",
        (f"    estimated memory:  {plan.estimated_training_mb:,.0f} MB training; "
         f"reserve >= {plan.required_gpu_memory_gb:,.1f} GiB "
         f"({int((MEMORY_SAFETY_MARGIN - 1) * 100)}% safety margin)"),
        f"  budget check:      {budget_line}",
        f"  training:          {plan.training['steps']} steps x batch {plan.training['batch_size']}"
        f" x {plan.training['accumulation_steps']} accumulation"
        f" (lr {plan.training['lr']}, warmup {plan.training['warmup_steps']})",
    ]
    if plan.dry_run:
        lines.append("  Dry run: nothing was trained or submitted. Re-run with --execute on an approved GPU worker.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


CPU_REFUSAL = (
    "--execute requires a CUDA GPU; no CUDA device is available on this machine. "
    "The CPU smoke path lives in the test suite "
    "(tests/unit/test_soren_remote_orchestrator.py), not in this entry point. "
    "Use --dry-run to inspect the plan."
)


def run_training(plan: TrainingPlan) -> Path:
    """Run the training loop on the current (GPU) machine and return the final checkpoint."""
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    training = plan.training
    precision = str(training["precision"])
    validation_path = training.get("val_data_path")
    final_path, _model, _losses = train(
        data_path=Path(str(training["data_path"])),
        val_data_path=Path(str(validation_path)) if validation_path else None,
        output_dir=plan.output_dir,
        steps=int(training["steps"]),
        batch_size=int(training["batch_size"]),
        lr=float(training["lr"]),
        weight_decay=float(training["weight_decay"]),
        grad_clip=float(training["grad_clip"]),
        checkpoint_interval=int(training["checkpoint_interval"]),
        accumulation_steps=int(training["accumulation_steps"]),
        warmup_steps=int(training["warmup_steps"]),
        min_lr_ratio=float(training["min_lr_ratio"]),
        validation_interval=int(training["validation_interval"]),
        seed=int(training["seed"]),
        gradient_checkpointing=bool(training["gradient_checkpointing"]),
        early_stop_patience=training.get("early_stop_patience"),  # type: ignore[arg-type]
        mixed_precision=precision != "fp32",
        precision=precision,
        architecture_config=plan.soren_config,
    )
    return Path(final_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan (default) or run a Soren-125M pretraining job.",
    )
    parser.add_argument("--config", type=Path, required=True, help="Soren training config (flat YAML)")
    parser.add_argument(
        "--data-manifest",
        type=Path,
        required=True,
        help="Verified dataset manifest JSON (schema soren.dataset_manifest.v1)",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Checkpoint output directory")
    parser.add_argument(
        "--job-config",
        type=Path,
        default=DEFAULT_JOB_CONFIG_PATH,
        help=f"Remote job config (default: {DEFAULT_JOB_CONFIG_PATH})",
    )
    parser.add_argument(
        "--budget",
        type=Path,
        default=DEFAULT_BUDGET_PATH,
        help=f"Budget policy (default: {DEFAULT_BUDGET_PATH})",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually train on this machine (requires an approved budget and a CUDA GPU)",
    )
    parser.add_argument("--json", action="store_true", help="Print the plan as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        plan = build_plan(args)
    except (DatasetManifestError, TrainingConfigError, JobLauncherError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(plan.to_dict(), indent=2, sort_keys=True))
    else:
        print(format_plan(plan))

    if not args.execute:
        return 0

    if not torch.cuda.is_available():
        print(f"error: {CPU_REFUSAL}", file=sys.stderr)
        return 2
    try:
        require_budget(plan.budget_policy, plan.estimated_cost_usd)
    except BudgetExceededError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    data_path = Path(str(plan.training["data_path"]))
    if not data_path.is_file():
        print(f"error: training data not found: {data_path}", file=sys.stderr)
        return 2

    final_path = run_training(plan)
    print(f"Training finished. Final checkpoint: {final_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
