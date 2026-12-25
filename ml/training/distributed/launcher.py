#!/usr/bin/env python3
"""Distributed training scaffold for Soren (WP25).

This module is the single place that knows how a Soren training run is spread
over several processes:

- :func:`build_torchrun_command` builds the ``torchrun`` argv list (always a
  list, never a shell string) for a single-node N-process run.
- :class:`DistributedContext` initializes/destroys the process group
  (``gloo`` on CPU, ``nccl`` on CUDA), exposes rank/world size and barriers.
- :func:`wrap_model` wraps a model in DDP (always available) or FSDP2 (only
  when the installed torch exposes ``torch.distributed.fsdp.fully_shard`` AND
  a CUDA device is available - it never silently falls back to DDP while
  claiming FSDP).
- :func:`configure_rank_logging` writes the rank-0 main log and one log per
  rank.
- :func:`save_distributed_checkpoint` / :func:`load_distributed_checkpoint`
  handle multi-rank checkpoints: rank 0 writes the consolidated state in the
  existing ``train_loop`` format plus ``world_size``/topology metadata and a
  ``checkpoint_hub`` COMPLETED marker; loading refuses a topology mismatch
  unless explicitly allowed.

Nothing here performs network access by itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
import logging
import os
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from ml.training.checkpoint_hub import (
    compute_manifest,
    verify_checkpoint,
    write_completed_marker,
)

CHECKPOINT_FILENAME = "checkpoint.pt"
MAIN_LOG_FILENAME = "main.log"
SUPPORTED_BACKENDS = ("gloo", "nccl")

_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_MODULE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
_TOKEN_LIKE = re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class DistributedError(RuntimeError):
    """Base error for distributed training setup problems."""


class FSDP2UnavailableError(DistributedError):
    """Raised when FSDP2 is requested but the environment cannot provide it."""


class TopologyMismatchError(DistributedError):
    """Raised when a checkpoint was written for a different distributed topology."""


# ---------------------------------------------------------------------------
# torchrun command (argv list only)
# ---------------------------------------------------------------------------


def _non_empty_text(value: object, name: str) -> str:
    text = str(value) if value is not None else ""
    if not text.strip():
        raise DistributedError(f"{name} must be a non-empty string")
    if text.startswith("-"):
        raise DistributedError(f"{name} must not start with '-' (it would be parsed as a flag): {text!r}")
    return text


def _assert_token_safe(command: Sequence[str]) -> None:
    environment_token = os.environ.get("HF_TOKEN", "")
    for part in command:
        text = str(part)
        if len(environment_token) >= 8 and environment_token in text:
            raise DistributedError(
                "Refusing to build a command containing HF_TOKEN. The token belongs in the "
                "environment of the worker, never on a command line."
            )
        if _TOKEN_LIKE.search(text) or text == "--token" or text.startswith("--token="):
            raise DistributedError(
                "Refusing to build a command containing a token-like value or --token."
            )


def build_torchrun_command(
    *,
    nproc_per_node: int,
    config_path: str | Path,
    checkpoint_dir: str | Path,
    run_id: str,
    training_module: str = "ml.training.train_loop",
    nnodes: int = 1,
    node_rank: int = 0,
    master_addr: str = "127.0.0.1",
    master_port: int = 29500,
    rdzv_backend: str = "static",
    extra_args: Sequence[str] = (),
    torchrun_executable: str = "torchrun",
) -> list[str]:
    """Build the ``torchrun`` argv list for a single-node N-process run.

    The training module receives ``--config <path> --checkpoint-dir <dir>
    --run-id <id>`` followed by ``extra_args``. The result is always a list of
    strings: paths with spaces or shell metacharacters stay single arguments
    and are never interpreted by a shell. No token is ever added.
    """
    if isinstance(nproc_per_node, bool) or not isinstance(nproc_per_node, int) or nproc_per_node < 1:
        raise DistributedError(f"nproc_per_node must be a positive integer, got {nproc_per_node!r}")
    if isinstance(nnodes, bool) or not isinstance(nnodes, int) or nnodes < 1:
        raise DistributedError(f"nnodes must be a positive integer, got {nnodes!r}")
    if isinstance(node_rank, bool) or not isinstance(node_rank, int) or not 0 <= node_rank < nnodes:
        raise DistributedError(f"node_rank must be in [0, {nnodes}), got {node_rank!r}")
    if isinstance(master_port, bool) or not isinstance(master_port, int) or not 1 <= master_port <= 65535:
        raise DistributedError(f"master_port must be in [1, 65535], got {master_port!r}")
    address = str(master_addr or "").strip()
    if not address or any(character.isspace() for character in address):
        raise DistributedError(f"master_addr must be a non-empty host without spaces, got {master_addr!r}")
    backend = _non_empty_text(rdzv_backend, "rdzv_backend")
    executable = _non_empty_text(torchrun_executable, "torchrun_executable")
    module = _non_empty_text(training_module, "training_module")
    if not _MODULE_NAME.fullmatch(module):
        raise DistributedError(f"training_module must be a dotted Python module name, got {module!r}")
    run = _non_empty_text(run_id, "run_id")
    if not _RUN_ID.fullmatch(run):
        raise DistributedError(
            "run_id must contain only letters, digits, '.', '_' or '-' "
            f"(no spaces or shell metacharacters), got {run_id!r}"
        )
    config = _non_empty_text(config_path, "config_path")
    checkpoints = _non_empty_text(checkpoint_dir, "checkpoint_dir")
    extras = [str(part) for part in extra_args]

    command: list[str] = [
        executable,
        f"--nnodes={nnodes}",
        f"--node-rank={node_rank}",
        f"--nproc-per-node={nproc_per_node}",
        f"--rdzv-backend={backend}",
        f"--rdzv-endpoint={address}:{master_port}",
        f"--rdzv-id={run}",
        "-m",
        module,
        "--config",
        config,
        "--checkpoint-dir",
        checkpoints,
        "--run-id",
        run,
        *extras,
    ]
    _assert_token_safe(command)
    return command


# ---------------------------------------------------------------------------
# Process group
# ---------------------------------------------------------------------------


def resolve_backend(backend: str | None = None) -> str:
    """Return the requested backend, or ``nccl`` on CUDA and ``gloo`` on CPU."""
    if backend is None:
        return "nccl" if torch.cuda.is_available() else "gloo"
    value = str(backend).strip().lower()
    if value not in SUPPORTED_BACKENDS:
        raise DistributedError(
            f"Unsupported backend {backend!r}; supported: {', '.join(SUPPORTED_BACKENDS)}"
        )
    return value


def _require_backend_available(backend: str) -> None:
    if backend == "gloo" and not dist.is_gloo_available():
        raise DistributedError("The gloo backend is not available in this torch build.")
    if backend == "nccl":
        if not dist.is_nccl_available():
            raise DistributedError("The nccl backend is not available in this torch build.")
        if not torch.cuda.is_available():
            raise DistributedError(
                "The nccl backend requires a CUDA device, but torch.cuda.is_available() is False. "
                "Use backend='gloo' for CPU runs."
            )


@dataclass
class DistributedContext:
    """Rank identity and process-group lifecycle for one training process."""

    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    backend: str = "gloo"
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    master_addr: str = "127.0.0.1"
    master_port: int = 29500
    init_method: str | None = None
    initialized: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 0:
            raise DistributedError(f"rank must be a non-negative integer, got {self.rank!r}")
        if isinstance(self.world_size, bool) or not isinstance(self.world_size, int) or self.world_size < 1:
            raise DistributedError(f"world_size must be a positive integer, got {self.world_size!r}")
        if self.rank >= self.world_size:
            raise DistributedError(f"rank ({self.rank}) must be smaller than world_size ({self.world_size})")
        if isinstance(self.local_rank, bool) or not isinstance(self.local_rank, int) or self.local_rank < 0:
            raise DistributedError(f"local_rank must be a non-negative integer, got {self.local_rank!r}")
        self.backend = resolve_backend(self.backend)
        self.device = torch.device(self.device)
        if isinstance(self.master_port, bool) or not isinstance(self.master_port, int) or not 1 <= self.master_port <= 65535:
            raise DistributedError(f"master_port must be in [1, 65535], got {self.master_port!r}")

    @property
    def is_main(self) -> bool:
        """True on the rank that owns the main log and consolidated checkpoint."""
        return self.rank == 0

    @classmethod
    def from_env(
        cls,
        *,
        backend: str | None = None,
        device: torch.device | str | None = None,
        init_method: str | None = None,
    ) -> "DistributedContext":
        """Read the torchrun environment (``RANK``, ``WORLD_SIZE``, ``LOCAL_RANK``, ...)."""
        resolved_backend = resolve_backend(backend)
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if device is not None:
            resolved_device = torch.device(device)
        elif torch.cuda.is_available():
            resolved_device = torch.device(f"cuda:{local_rank}")
        else:
            resolved_device = torch.device("cpu")
        return cls(
            rank=int(os.environ.get("RANK", "0")),
            world_size=int(os.environ.get("WORLD_SIZE", "1")),
            local_rank=local_rank,
            backend=resolved_backend,
            device=resolved_device,
            master_addr=os.environ.get("MASTER_ADDR", "127.0.0.1"),
            master_port=int(os.environ.get("MASTER_PORT", "29500")),
            init_method=init_method,
        )

    def init_process_group(self, *, timeout: timedelta | None = None) -> "DistributedContext":
        """Initialize the process group if it is not already initialized."""
        if dist.is_initialized():
            self.initialized = True
            return self
        _require_backend_available(self.backend)
        init = self.init_method or f"tcp://{self.master_addr}:{self.master_port}"
        dist.init_process_group(
            backend=self.backend,
            init_method=init,
            rank=self.rank,
            world_size=self.world_size,
            timeout=timeout,
        )
        if self.device.type == "cuda":
            torch.cuda.set_device(self.local_rank)
        self.initialized = True
        return self

    def barrier(self) -> None:
        """Synchronize all ranks; a no-op when no process group is initialized."""
        if dist.is_initialized():
            dist.barrier()

    def destroy(self) -> None:
        """Destroy the process group and reset ``initialized``."""
        if dist.is_initialized():
            dist.destroy_process_group()
        self.initialized = False


# ---------------------------------------------------------------------------
# DDP / FSDP2
# ---------------------------------------------------------------------------


def fsdp2_exposed() -> bool:
    """True when the installed torch exposes FSDP2's ``fully_shard``."""
    fsdp = getattr(torch.distributed, "fsdp", None)
    return fsdp is not None and hasattr(fsdp, "fully_shard")


def fsdp2_availability() -> tuple[bool, str]:
    """Return ``(available, reason)``; FSDP2 needs ``fully_shard`` *and* CUDA."""
    if not fsdp2_exposed():
        return False, (
            "the installed torch does not expose torch.distributed.fsdp.fully_shard (FSDP2)"
        )
    if not torch.cuda.is_available():
        return False, (
            "FSDP2 requires a CUDA device, but torch.cuda.is_available() is False; "
            "CPU/gloo runs must use DDP"
        )
    return True, ""


def require_fsdp2() -> None:
    """Raise :class:`FSDP2UnavailableError` naming the missing requirement."""
    available, reason = fsdp2_availability()
    if not available:
        raise FSDP2UnavailableError(
            f"FSDP2 is unavailable: {reason}. Use strategy='ddp' instead; FSDP2 is "
            "never enabled by silently falling back to DDP."
        )


def wrap_model(
    model: torch.nn.Module,
    *,
    strategy: str = "ddp",
    device: torch.device | str | None = None,
    process_group: dist.ProcessGroup | None = None,
    fsdp2_kwargs: Mapping[str, Any] | None = None,
) -> torch.nn.Module:
    """Wrap ``model`` for data-parallel training.

    ``strategy="ddp"`` always works once a process group is initialized.
    ``strategy="fsdp2"`` requires the installed torch to expose
    ``torch.distributed.fsdp.fully_shard`` *and* CUDA; otherwise it raises
    :class:`FSDP2UnavailableError` naming the missing requirement.
    """
    strategy_value = str(strategy).strip().lower()
    if strategy_value == "ddp":
        if not dist.is_initialized():
            raise DistributedError(
                "wrap_model(strategy='ddp') requires an initialized process group; "
                "call DistributedContext.init_process_group() first."
            )
        if device is not None:
            model.to(torch.device(device))
        device_ids = [torch.cuda.current_device()] if torch.cuda.is_available() else None
        return DistributedDataParallel(
            model,
            process_group=process_group,
            device_ids=device_ids,
            output_device=device_ids[0] if device_ids else None,
        )
    if strategy_value == "fsdp2":
        require_fsdp2()
        if device is not None:
            model.to(torch.device(device))
        kwargs = dict(fsdp2_kwargs or {})
        torch.distributed.fsdp.fully_shard(model, **kwargs)  # type: ignore[attr-defined]
        return model
    raise DistributedError(
        f"Unknown parallel strategy {strategy!r}; expected 'ddp' or 'fsdp2'."
    )


def shard_optimizer_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    strategy: str = "ddp",
    full_state_dict: bool = False,
) -> dict[str, Any]:
    """Return the optimizer state this rank should checkpoint.

    DDP keeps a full replica on every rank, so the complete
    ``optimizer.state_dict()`` is returned (only rank 0 saves it). FSDP2 shards
    parameters and optimizer state across ranks: the local shard is returned
    through ``torch.distributed.checkpoint`` (pass ``full_state_dict=True`` to
    gather the consolidated state on rank 0).
    """
    strategy_value = str(strategy).strip().lower()
    if strategy_value == "ddp":
        return optimizer.state_dict()
    if strategy_value == "fsdp2":
        require_fsdp2()
        from torch.distributed.checkpoint.state_dict import (  # noqa: PLC0415 - FSDP2-only import
            StateDictOptions,
            get_optimizer_state_dict,
        )

        return get_optimizer_state_dict(
            model,
            optimizer,
            options=StateDictOptions(full_state_dict=full_state_dict, cpu_offload=True),
        )
    raise DistributedError(
        f"Unknown parallel strategy {strategy!r}; expected 'ddp' or 'fsdp2'."
    )


# ---------------------------------------------------------------------------
# Rank-aware logging
# ---------------------------------------------------------------------------


def configure_rank_logging(
    log_dir: str | Path,
    *,
    rank: int,
    world_size: int,
    run_id: str = "",
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure per-rank logging.

    Every rank writes ``rank_<rank>.log``. Only rank 0 additionally writes the
    main log (``main.log``) and the console. Use :func:`close_rank_logging`
    when the run is over.
    """
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
        raise DistributedError(f"rank must be a non-negative integer, got {rank!r}")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        raise DistributedError(f"world_size must be a positive integer, got {world_size!r}")
    if rank >= world_size:
        raise DistributedError(f"rank ({rank}) must be smaller than world_size ({world_size})")

    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"veyra.distributed.{run_id or 'run'}.rank{rank}")
    close_rank_logging(logger)
    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter(
        f"%(asctime)s rank={rank}/{world_size} [%(levelname)s] %(message)s"
    )

    rank_handler = logging.FileHandler(directory / f"rank_{rank:03d}.log", encoding="utf-8")
    rank_handler.setFormatter(formatter)
    logger.addHandler(rank_handler)

    if rank == 0:
        main_handler = logging.FileHandler(directory / MAIN_LOG_FILENAME, encoding="utf-8")
        main_handler.setFormatter(formatter)
        logger.addHandler(main_handler)
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        logger.addHandler(console)
    return logger


def close_rank_logging(logger: logging.Logger) -> None:
    """Flush and detach every handler of a logger created by rank logging."""
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)


# ---------------------------------------------------------------------------
# Distributed checkpoints
# ---------------------------------------------------------------------------


def save_distributed_checkpoint(
    checkpoint_dir: str | Path,
    state: Mapping[str, Any],
    *,
    rank: int,
    world_size: int,
    backend: str | None = None,
    barrier: Callable[[], None] | None = None,
    filename: str = CHECKPOINT_FILENAME,
) -> Path | None:
    """Save a multi-rank checkpoint: rank 0 writes, every other rank returns None.

    Rank 0 writes ``checkpoint_dir/<filename>`` containing the existing
    ``train_loop`` checkpoint fields plus ``world_size`` and
    ``distributed_topology``, then writes the ``checkpoint_hub`` COMPLETED
    marker for the directory. Non-zero ranks never touch the filesystem.
    """
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
        raise DistributedError(f"rank must be a non-negative integer, got {rank!r}")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        raise DistributedError(f"world_size must be a positive integer, got {world_size!r}")
    if rank >= world_size:
        raise DistributedError(f"rank ({rank}) must be smaller than world_size ({world_size})")
    if not isinstance(state, Mapping):
        raise DistributedError("state must be a mapping in the train_loop checkpoint format")

    if barrier is not None:
        barrier()
    target: Path | None = None
    if rank == 0:
        directory = Path(checkpoint_dir)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / filename
        payload = dict(state)
        payload["world_size"] = int(world_size)
        payload["distributed_topology"] = {
            "world_size": int(world_size),
            "backend": str(backend) if backend else None,
            "saved_by_rank": 0,
        }
        with target.open("xb") as checkpoint_file:
            torch.save(payload, checkpoint_file)
        write_completed_marker(directory, compute_manifest(directory))
    if barrier is not None:
        barrier()
    return target


def load_distributed_checkpoint(
    path: str | Path,
    *,
    world_size: int | None = None,
    backend: str | None = None,
    allow_topology_mismatch: bool = False,
    map_location: str | torch.device = "cpu",
    filename: str = CHECKPOINT_FILENAME,
    verify: bool = True,
) -> dict[str, Any]:
    """Load a checkpoint and refuse a world-size/backend mismatch by default.

    A directory is verified against its ``checkpoint_hub`` COMPLETED marker
    before loading. Pass ``allow_topology_mismatch=True`` to resume across a
    deliberate topology change.
    """
    source = Path(path)
    if source.is_dir():
        if verify:
            ready, problems = verify_checkpoint(source)
            if not ready:
                raise DistributedError(
                    "Refusing to load a checkpoint directory without a valid COMPLETED "
                    f"marker ({source}): " + "; ".join(problems)
                )
        source = source / filename
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {source}")

    state = torch.load(str(source), weights_only=False, map_location=map_location)
    if not isinstance(state, dict):
        raise DistributedError(f"Checkpoint {source} does not contain a state dictionary")

    saved_world_size = int(state.get("world_size", 1))
    topology = state.get("distributed_topology")
    saved_backend = topology.get("backend") if isinstance(topology, Mapping) else None
    topo_problems: list[str] = []
    if world_size is not None and saved_world_size != int(world_size):
        topo_problems.append(
            f"world_size mismatch: checkpoint was written with world_size={saved_world_size}, "
            f"the current run has world_size={world_size}"
        )
    if backend and saved_backend and str(backend) != str(saved_backend):
        topo_problems.append(
            f"backend mismatch: checkpoint was written with backend={saved_backend!r}, "
            f"the current run uses backend={backend!r}"
        )
    if topo_problems and not allow_topology_mismatch:
        raise TopologyMismatchError(
            "Refusing to resume across a distributed topology change: "
            + "; ".join(topo_problems)
            + ". Pass allow_topology_mismatch=True only if this is intentional."
        )
    return state
