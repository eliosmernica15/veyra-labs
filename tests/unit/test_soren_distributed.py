#!/usr/bin/env python3
"""CPU tests for the Soren distributed training scaffold (WP25).

The two-process gloo test is a real distributed run through
``torch.multiprocessing.spawn``: it compares DDP all-reduced gradients against
a single-process run on the doubled batch. FSDP2 paths are only tested for
their refusal on CPU - enabling FSDP2 needs CUDA hardware.
"""
from __future__ import annotations

from datetime import timedelta
import os
from pathlib import Path
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ml.models.transformer import Config, VeyraPrime
from ml.training import distributed as distributed_pkg
from ml.training.checkpoint_hub import COMPLETED_MARKER, verify_checkpoint
from ml.training.distributed import launcher
from ml.training.distributed.launcher import (
    DistributedContext,
    DistributedError,
    FSDP2UnavailableError,
    TopologyMismatchError,
    build_torchrun_command,
    close_rank_logging,
    configure_rank_logging,
    fsdp2_availability,
    load_distributed_checkpoint,
    require_fsdp2,
    save_distributed_checkpoint,
    shard_optimizer_state,
    wrap_model,
)

VOCAB_SIZE = 32
CONTEXT_LENGTH = 8


def _tiny_model() -> VeyraPrime:
    return VeyraPrime(
        Config(
            vocab_size=VOCAB_SIZE,
            context_length=CONTEXT_LENGTH,
            embed_dim=16,
            num_layers=1,
            num_heads=2,
            num_kv_heads=2,
            hidden_dim=32,
            dropout=0.0,
            architecture="legacy",
        )
    )


def _grads(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# ---------------------------------------------------------------------------
# torchrun argv building
# ---------------------------------------------------------------------------


def test_build_torchrun_command_produces_argv_list() -> None:
    command = build_torchrun_command(
        nproc_per_node=2,
        config_path=Path("configs/training/soren_125m_pretrain.yaml"),
        checkpoint_dir=Path("checkpoints/soren-125m"),
        run_id="soren-run-001",
        master_port=29601,
    )
    assert isinstance(command, list)
    assert all(isinstance(part, str) for part in command)
    assert command[0] == "torchrun"
    for expected in (
        "--nnodes=1",
        "--node-rank=0",
        "--nproc-per-node=2",
        "--rdzv-backend=static",
        "--rdzv-endpoint=127.0.0.1:29601",
        "--rdzv-id=soren-run-001",
        "-m",
        "ml.training.train_loop",
    ):
        assert expected in command
    config_index = command.index("--config")
    assert command[config_index + 1] == str(Path("configs/training/soren_125m_pretrain.yaml"))
    checkpoint_index = command.index("--checkpoint-dir")
    assert command[checkpoint_index + 1] == str(Path("checkpoints/soren-125m"))
    run_index = command.index("--run-id")
    assert command[run_index + 1] == "soren-run-001"
    # An argv list, never a shell string.
    assert not any("torchrun " in part for part in command)


def test_build_torchrun_command_keeps_paths_as_single_arguments() -> None:
    config = Path("configs/my config; rm -rf.yaml")
    checkpoints = Path("checkpoints/run 1 & done")
    command = build_torchrun_command(
        nproc_per_node=1,
        config_path=config,
        checkpoint_dir=checkpoints,
        run_id="run-1",
    )
    assert str(config) in command
    assert str(checkpoints) in command
    assert not any("; rm -rf" in part and part != str(config) for part in command)
    assert not any(" '" in part or "' " in part for part in command)


def test_build_torchrun_command_never_includes_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    token = "hf_" + "a1b2c3d4e5f6g7h8"
    monkeypatch.setenv("HF_TOKEN", token)
    command = build_torchrun_command(
        nproc_per_node=2,
        config_path="configs/training/soren_125m_pretrain.yaml",
        checkpoint_dir="checkpoints/soren-125m",
        run_id="run-no-token",
    )
    assert not any(token in part for part in command)
    assert "--token" not in command
    assert not any(part.startswith("--token=") for part in command)

    with pytest.raises(DistributedError, match="token"):
        build_torchrun_command(
            nproc_per_node=1,
            config_path="config.yaml",
            checkpoint_dir="checkpoints",
            run_id="run-1",
            extra_args=["--token", "secret"],
        )
    with pytest.raises(DistributedError, match="token"):
        build_torchrun_command(
            nproc_per_node=1,
            config_path="config.yaml",
            checkpoint_dir="checkpoints",
            run_id="hf_0123456789abcdefghij",
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"nproc_per_node": 0},
        {"nproc_per_node": True},
        {"master_port": 0},
        {"master_port": 70000},
        {"run_id": "run id with spaces"},
        {"run_id": "-leading-dash"},
        {"training_module": "not a module"},
        {"config_path": ""},
        {"nnodes": 2, "node_rank": 2},
        {"master_addr": "127.0.0.1 8000"},
    ],
)
def test_build_torchrun_command_rejects_invalid_inputs(overrides: dict) -> None:
    kwargs: dict = dict(
        nproc_per_node=1,
        config_path="config.yaml",
        checkpoint_dir="checkpoints",
        run_id="run-1",
    )
    kwargs.update(overrides)
    with pytest.raises(DistributedError):
        build_torchrun_command(**kwargs)


# ---------------------------------------------------------------------------
# FSDP2 gating
# ---------------------------------------------------------------------------


def test_fsdp2_refused_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # Force the "torch exposes fully_shard" branch so the refusal is about CUDA.
    monkeypatch.setattr(launcher, "fsdp2_exposed", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(FSDP2UnavailableError, match="CUDA"):
        wrap_model(_tiny_model(), strategy="fsdp2")


def test_fsdp2_refused_when_torch_does_not_expose_fully_shard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(launcher, "fsdp2_exposed", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    available, reason = fsdp2_availability()
    assert available is False
    assert "fully_shard" in reason
    with pytest.raises(FSDP2UnavailableError, match="fully_shard"):
        require_fsdp2()


def test_unknown_strategy_rejected() -> None:
    with pytest.raises(DistributedError, match="strategy"):
        wrap_model(_tiny_model(), strategy="magic")


# ---------------------------------------------------------------------------
# DDP on CPU (gloo), single process
# ---------------------------------------------------------------------------


def test_ddp_wrap_works_on_cpu_gloo(tmp_path: Path) -> None:
    torch.manual_seed(3)
    plain = _tiny_model()
    reference_model = _tiny_model()
    reference_model.load_state_dict(plain.state_dict())
    x = torch.randint(0, VOCAB_SIZE, (2, CONTEXT_LENGTH))
    y = torch.randint(0, VOCAB_SIZE, (2, CONTEXT_LENGTH))
    reference_model.compute_loss((x, y)).backward()
    expected = _grads(reference_model)

    context = DistributedContext(
        rank=0,
        world_size=1,
        backend="gloo",
        master_port=_free_port(),
    )
    context.init_process_group(timeout=timedelta(seconds=60))
    try:
        wrapped = wrap_model(plain, strategy="ddp")
        assert isinstance(wrapped, torch.nn.parallel.DistributedDataParallel)
        logits = wrapped(x)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), y.reshape(-1)
        )
        loss.backward()
        actual = _grads(wrapped.module)
    finally:
        context.destroy()

    assert set(actual) == set(expected)
    for name, tensor in expected.items():
        assert torch.allclose(actual[name], tensor, atol=1e-6, rtol=1e-5), name


# ---------------------------------------------------------------------------
# Real two-process gloo equivalence: DDP gradients == doubled-batch gradients
# ---------------------------------------------------------------------------


def _ddp_equivalence_worker(
    rank: int,
    world_size: int,
    payload_path: str,
    result_dir: str,
    port: int,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    result_path = Path(result_dir) / f"rank_{rank}.pt"
    try:
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=30),
        )
    except Exception as exc:  # gloo cannot initialize on this platform
        torch.save(
            {"rank": rank, "gloo_error": f"{type(exc).__name__}: {exc}"},
            result_path,
        )
        return
    try:
        payload = torch.load(payload_path, weights_only=False, map_location="cpu")
        model = _tiny_model()
        model.load_state_dict(payload["model_state"])
        wrapped = wrap_model(model, strategy="ddp")
        x, y = payload["x"], payload["y"]
        per_rank = x.shape[0] // world_size
        local_x = x[rank * per_rank:(rank + 1) * per_rank]
        local_y = y[rank * per_rank:(rank + 1) * per_rank]
        logits = wrapped(local_x)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), local_y.reshape(-1)
        )
        loss.backward()
        torch.save(
            {"rank": rank, "loss": float(loss.item()), "grads": _grads(wrapped.module)},
            result_path,
        )
    finally:
        # Ranks must reach destroy together, otherwise the last one can hang.
        if dist.is_initialized():
            dist.barrier()
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_gloo_available(),
    reason="gloo is not available in this torch build, so CPU multi-process runs cannot initialize",
)
def test_two_rank_gloo_gradients_match_doubled_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    torch.manual_seed(11)
    model = _tiny_model()
    generator = torch.Generator().manual_seed(5)
    x = torch.randint(0, VOCAB_SIZE, (8, CONTEXT_LENGTH), generator=generator)
    y = torch.randint(0, VOCAB_SIZE, (8, CONTEXT_LENGTH), generator=generator)
    payload_path = tmp_path / "payload.pt"
    torch.save({"model_state": model.state_dict(), "x": x, "y": y}, payload_path)
    result_dir = tmp_path / "results"
    result_dir.mkdir()

    context = mp.spawn(
        _ddp_equivalence_worker,
        args=(2, str(payload_path), str(result_dir), _free_port()),
        nprocs=2,
        join=False,
    )
    joined = False
    try:
        # ProcessContext.join(timeout) returns after the first process finishes,
        # so keep joining until every process is done or the deadline passes.
        deadline = time.monotonic() + 90
        while not joined:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            joined = context.join(timeout=remaining)
    finally:
        if not joined:
            for process in context.processes:
                if process.is_alive():
                    process.terminate()
    if not joined:
        pytest.fail("the two-process gloo run did not finish within 90 seconds")

    results = [
        torch.load(result_dir / f"rank_{rank}.pt", weights_only=False)
        for rank in range(2)
    ]
    gloo_errors = [item["gloo_error"] for item in results if "gloo_error" in item]
    if gloo_errors:
        pytest.skip("gloo could not initialize on this platform: " + "; ".join(gloo_errors))

    reference_model = _tiny_model()
    reference_model.load_state_dict(model.state_dict())
    reference_loss = float(reference_model.compute_loss((x, y)).item())
    reference_model.zero_grad(set_to_none=True)
    reference_model.compute_loss((x, y)).backward()
    expected = _grads(reference_model)

    # Equal-size per-rank halves: DDP averages the two per-rank mean losses,
    # which is exactly the mean loss of the doubled batch.
    assert sum(item["loss"] for item in results) / len(results) == pytest.approx(
        reference_loss, rel=1e-5, abs=1e-6
    )
    for item in results:
        assert set(item["grads"]) == set(expected)
        for name, tensor in expected.items():
            assert torch.allclose(item["grads"][name], tensor, atol=1e-6, rtol=1e-5), (
                f"rank {item['rank']} gradient mismatch for {name}"
            )


# ---------------------------------------------------------------------------
# Distributed checkpoints
# ---------------------------------------------------------------------------


def _checkpoint_state(step: int = 3) -> dict:
    return {
        "model_state_dict": {"tok_embed.weight": torch.arange(6, dtype=torch.float32)},
        "optimizer_state_dict": {"state": {}, "param_groups": []},
        "config": {"architecture": "legacy"},
        "step": step,
        "losses": [1.0, 0.5],
    }


def test_checkpoint_roundtrip_and_world_size_mismatch_refusal(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "run"
    path = save_distributed_checkpoint(
        checkpoint_dir,
        _checkpoint_state(),
        rank=0,
        world_size=2,
        backend="gloo",
    )
    assert path == checkpoint_dir / "checkpoint.pt"
    assert (checkpoint_dir / COMPLETED_MARKER).is_file()
    ready, problems = verify_checkpoint(checkpoint_dir)
    assert ready, problems

    loaded = load_distributed_checkpoint(checkpoint_dir, world_size=2, backend="gloo")
    assert loaded["world_size"] == 2
    assert loaded["step"] == 3
    assert loaded["distributed_topology"]["backend"] == "gloo"
    assert torch.equal(
        loaded["model_state_dict"]["tok_embed.weight"],
        _checkpoint_state()["model_state_dict"]["tok_embed.weight"],
    )

    with pytest.raises(TopologyMismatchError, match="world_size"):
        load_distributed_checkpoint(checkpoint_dir, world_size=4)
    with pytest.raises(TopologyMismatchError, match="backend"):
        load_distributed_checkpoint(checkpoint_dir, world_size=2, backend="nccl")
    overridden = load_distributed_checkpoint(
        checkpoint_dir, world_size=4, allow_topology_mismatch=True
    )
    assert overridden["world_size"] == 2

    # A completed checkpoint is never silently overwritten.
    with pytest.raises(FileExistsError):
        save_distributed_checkpoint(
            checkpoint_dir, _checkpoint_state(), rank=0, world_size=2
        )


def test_non_main_rank_does_not_write(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "run"
    result = save_distributed_checkpoint(
        checkpoint_dir, _checkpoint_state(), rank=1, world_size=2
    )
    assert result is None
    assert not checkpoint_dir.exists()


def test_unverified_checkpoint_directory_is_refused(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "raw"
    checkpoint_dir.mkdir()
    torch.save(_checkpoint_state(), checkpoint_dir / "checkpoint.pt")
    with pytest.raises(DistributedError, match="COMPLETED"):
        load_distributed_checkpoint(checkpoint_dir)


# ---------------------------------------------------------------------------
# Rank-aware logging
# ---------------------------------------------------------------------------


def test_rank_aware_logging(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    main_logger = configure_rank_logging(
        log_dir, rank=0, world_size=2, run_id="run-a"
    )
    worker_logger = configure_rank_logging(
        log_dir, rank=1, world_size=2, run_id="run-a"
    )
    try:
        main_logger.info("rank zero message")
        worker_logger.info("worker rank message")
    finally:
        close_rank_logging(main_logger)
        close_rank_logging(worker_logger)

    main_text = (log_dir / "main.log").read_text(encoding="utf-8")
    rank0_text = (log_dir / "rank_000.log").read_text(encoding="utf-8")
    rank1_text = (log_dir / "rank_001.log").read_text(encoding="utf-8")
    assert "rank zero message" in main_text
    assert "worker rank message" not in main_text
    assert "rank zero message" in rank0_text
    assert "worker rank message" in rank1_text
    assert "rank zero message" not in rank1_text
    assert "rank=1/2" in rank1_text


# ---------------------------------------------------------------------------
# Optimizer state
# ---------------------------------------------------------------------------


def test_shard_optimizer_state_ddp_returns_full_state() -> None:
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.compute_loss(
        (
            torch.randint(0, VOCAB_SIZE, (2, CONTEXT_LENGTH)),
            torch.randint(0, VOCAB_SIZE, (2, CONTEXT_LENGTH)),
        )
    ).backward()
    optimizer.step()

    state = shard_optimizer_state(model, optimizer, strategy="ddp")
    reference = optimizer.state_dict()
    assert set(state) == set(reference)
    assert set(state["state"]) == set(reference["state"])
    for key, value in reference["state"].items():
        for name, tensor in value.items():
            if isinstance(tensor, torch.Tensor):
                assert torch.equal(state["state"][key][name], tensor)


def test_shard_optimizer_state_fsdp2_refused_on_cpu() -> None:
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with pytest.raises(FSDP2UnavailableError):
        shard_optimizer_state(model, optimizer, strategy="fsdp2")


def test_distributed_package_exports_public_surface() -> None:
    for name in (
        "build_torchrun_command",
        "DistributedContext",
        "wrap_model",
        "shard_optimizer_state",
        "configure_rank_logging",
        "save_distributed_checkpoint",
        "load_distributed_checkpoint",
        "FSDP2UnavailableError",
        "TopologyMismatchError",
    ):
        assert hasattr(distributed_pkg, name), name
