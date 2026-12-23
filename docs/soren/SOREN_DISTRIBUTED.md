# Soren distributed training

**Date:** 2026-12-23
**Scope:** Phase 8 scaffold - distributed training launcher and CPU equivalence test (WP25)

The distributed scaffold lives in `ml/training/distributed/`. It is deliberately
conservative: DDP works everywhere a process group can be created, while FSDP2
is only enabled when the installed torch exposes
`torch.distributed.fsdp.fully_shard` **and** a CUDA device is available. There is
no silent fallback that would claim FSDP while running DDP.

## Components

| Path | Purpose |
| --- | --- |
| `ml/training/distributed/launcher.py` | `build_torchrun_command`, `DistributedContext`, `wrap_model`, `shard_optimizer_state`, rank-aware logging, distributed checkpoint save/load. |
| `tests/unit/test_soren_distributed.py` | CPU tests, including a real 2-process gloo gradient-equivalence run via `torch.multiprocessing.spawn`. |

## Launch modes

### Single GPU (or single CPU process)

One process needs no process group:

```bash
python scripts/run_soren_pretrain.py --config ... --data-manifest ... --output-dir ...
```

### Single node, multi-GPU (or multi-process CPU)

`build_torchrun_command` returns an argv list (never a shell string):

```python
from ml.training.distributed import build_torchrun_command

command = build_torchrun_command(
    nproc_per_node=8,
    config_path="configs/training/soren_125m_pretrain.yaml",
    checkpoint_dir="checkpoints/soren-125m",
    run_id="soren-125m-run-001",
)
# ["torchrun", "--nnodes=1", "--node-rank=0", "--nproc-per-node=8",
#  "--rdzv-backend=static", "--rdzv-endpoint=127.0.0.1:29500",
#  "--rdzv-id=soren-125m-run-001", "-m", "ml.training.train_loop",
#  "--config", ..., "--checkpoint-dir", ..., "--run-id", ...]
```

Every worker calls `DistributedContext.from_env()` (reads `RANK`,
`WORLD_SIZE`, `LOCAL_RANK`, `MASTER_ADDR`, `MASTER_PORT`), then
`init_process_group()`: `gloo` on CPU, `nccl` on CUDA.

### DDP -> FSDP2

- **DDP** is the default and always available once the process group is up:
  `wrap_model(model, strategy="ddp")`.
- **FSDP2** is requested with `wrap_model(model, strategy="fsdp2")`. It raises
  `FSDP2UnavailableError` naming the missing requirement when `fully_shard` is
  not exposed by the installed torch, or when no CUDA device is present. A CPU
  worker must use DDP.
- Optimizer state: `shard_optimizer_state(model, optimizer, strategy="ddp")`
  returns the full replica that rank 0 checkpoints;
  `strategy="fsdp2"` returns the rank-local shard through
  `torch.distributed.checkpoint` (gated the same way).

### Multi-node roadmap

Not implemented yet. The command builder already carries `nnodes`,
`node_rank`, `rdzv_backend`, `rdzv_endpoint` and `rdzv_id`, so the planned path
is:

1. Elastic rendezvous (`rdzv_backend=c10d`) with a shared endpoint.
2. A shared, verified checkpoint store (`checkpoint_hub` + the HF bucket in
   ADR-0004) so any node can resume.
3. Per-node local ranks mapped to `LOCAL_RANK`; rank 0 remains the single
   checkpoint writer.

## Checkpointing rules

`save_distributed_checkpoint` / `load_distributed_checkpoint` enforce:

- Only rank 0 writes. The consolidated checkpoint keeps the existing
  `train_loop` format (`model_state_dict`, `optimizer_state_dict`,
  `scheduler_state_dict`, `step`, `config`, losses, ...) and adds `world_size`
  plus `distributed_topology` (`world_size`, `backend`, `saved_by_rank`).
- After the file is on disk, rank 0 writes the `checkpoint_hub` `COMPLETED`
  marker (embedded manifest and SHA-256) for the checkpoint directory.
- Checkpoints are written exclusively: an existing checkpoint directory/file
  is never silently overwritten.
- Loading a directory requires a valid `COMPLETED` marker.
- Resume refuses a `world_size` or backend mismatch unless the caller passes
  `allow_topology_mismatch=True` on purpose.

## What is tested on CPU vs. what needs GPU hardware

Tested on this CPU-only machine (gloo):

- torchrun argv construction: list of strings, paths kept as single arguments,
  no token ever included;
- DDP wrapping of a tiny Soren model on CPU/gloo;
- a real 2-process gloo run whose all-reduced DDP gradients match a
  single-process run on the doubled batch (tolerance `1e-6`);
- FSDP2 refusal on CPU / when `fully_shard` is unavailable, with the missing
  requirement named;
- checkpoint `world_size`/backend mismatch refusal and COMPLETED marker;
- rank-aware logging (rank 0 main log, one log per rank).

Needs GPU hardware (not tested here):

- actual FSDP2 parameter sharding and its optimizer sharding;
- the `nccl` backend and multi-GPU throughput/scaling;
- multi-node rendezvous;
- bf16/fp16 mixed precision.

## Test command

```powershell
$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'
C:\Users\Admin\AppData\Local\Temp\opencode\soren-venv\Scripts\python -m pytest tests/unit/test_soren_distributed.py -q
```
