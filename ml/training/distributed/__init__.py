#!/usr/bin/env python3
"""Distributed training scaffold for Soren (WP25).

Public surface:

- :func:`build_torchrun_command` - torchrun argv list for single-node runs.
- :class:`DistributedContext` - process group lifecycle (gloo on CPU, nccl on CUDA).
- :func:`wrap_model` / :func:`shard_optimizer_state` - DDP (always) and FSDP2
  (only with ``fully_shard`` exposed and CUDA available).
- :func:`configure_rank_logging` / :func:`close_rank_logging`.
- :func:`save_distributed_checkpoint` / :func:`load_distributed_checkpoint`.
"""
from ml.training.distributed.launcher import (
    CHECKPOINT_FILENAME,
    MAIN_LOG_FILENAME,
    SUPPORTED_BACKENDS,
    DistributedContext,
    DistributedError,
    FSDP2UnavailableError,
    TopologyMismatchError,
    build_torchrun_command,
    close_rank_logging,
    configure_rank_logging,
    fsdp2_availability,
    fsdp2_exposed,
    load_distributed_checkpoint,
    require_fsdp2,
    resolve_backend,
    save_distributed_checkpoint,
    shard_optimizer_state,
    wrap_model,
)

__all__ = [
    "CHECKPOINT_FILENAME",
    "MAIN_LOG_FILENAME",
    "SUPPORTED_BACKENDS",
    "DistributedContext",
    "DistributedError",
    "FSDP2UnavailableError",
    "TopologyMismatchError",
    "build_torchrun_command",
    "close_rank_logging",
    "configure_rank_logging",
    "fsdp2_availability",
    "fsdp2_exposed",
    "load_distributed_checkpoint",
    "require_fsdp2",
    "resolve_backend",
    "save_distributed_checkpoint",
    "shard_optimizer_state",
    "wrap_model",
]
