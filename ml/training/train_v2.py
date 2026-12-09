#!/usr/bin/env python3
"""VeyraPrimeV2 training loop: warmup-cosine LR, anomaly monitoring,
exclusive checkpointing (never overwrites), safetensors + .pt outputs
with tokenizer/data hashes recorded for provenance."""
from __future__ import annotations

import argparse
import hashlib
import logging
import pickle
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.optim import AdamW

from ml.models.transformer_v2 import ConfigV2, VeyraPrimeV2
from ml.training.anomaly import AnomalyMonitor
from ml.training.schedule import make_scheduler
from ml.hardware.inspector import detect_hardware

logger = logging.getLogger("veyra.training.v2")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def train_v2(*, data_path: Path, output_dir: Path, steps: int = 50, batch_size: int = 4,
             lr: float = 3e-3, warmup_steps: int = 5, seed: int = 42,
             config: ConfigV2 | None = None) -> Dict[str, Any]:
    with data_path.open("rb") as fh:
        dataset = pickle.load(fh)
    samples = dataset["samples"]
    if not samples:
        raise ValueError(f"{data_path} has no samples")
    vocab_size = int(dataset.get("vocab_size") or (config.vocab_size if config else 4096))
    context_length = int(dataset.get("context_length") or (config.context_length if config else 512))
    if config is None:
        config = ConfigV2(vocab_size=vocab_size, context_length=context_length)
    if config.vocab_size != vocab_size:
        raise ValueError("config vocab_size must match dataset vocab_size")

    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config.device = device
    model = VeyraPrimeV2(config).to(device)
    model.train()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = make_scheduler(optimizer, warmup_steps=warmup_steps, total_steps=steps)
    monitor = AnomalyMonitor()

    output_dir.mkdir(parents=True, exist_ok=True)
    final_pt = output_dir / "checkpoint_final.pt"
    final_st = output_dir / "checkpoint_final.safetensors"
    for existing in (final_pt, final_st):
        if existing.exists():
            raise FileExistsError(f"refusing to overwrite {existing}")

    losses: List[float] = []
    start = time.time()
    for step in range(1, steps + 1):
        batch = [samples[rng.randrange(len(samples))] for _ in range(batch_size)]
        x = torch.stack([s[0] for s in batch]).to(device)
        y = torch.stack([s[1] for s in batch]).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = model.compute_loss((x, y))
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        lv = float(loss.item())
        losses.append(lv)
        for alert in monitor.check(step=step, loss=lv, grad_norm=float(grad_norm)):
            logger.warning("ANOMALY: %s", alert)
        if step % max(1, steps // 10) == 0 or step == 1:
            logger.info("step %d loss %.4f lr %.2e elapsed %.1fs",
                        step, lv, optimizer.param_groups[0]["lr"], time.time() - start)

    state: Dict[str, Any] = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "step": steps, "config": config.to_dict(),
        "arch_version": "veyra-v2",
        "tokenizer_path": dataset.get("tokenizer_path", ""),
        "tokenizer_sha256": dataset.get("tokenizer_sha256"),
        "vocab_size": vocab_size,
        "dataset_file_sha256": _sha256(data_path),
        "losses": losses, "seed": seed, "lr_schedule": "warmup_cosine",
        "hardware_summary": detect_hardware()["summary"],
        "wall_time_s": time.time() - start,
    }
    with final_pt.open("xb") as fh:
        torch.save(state, fh)
    from ml.training.checkpoint import save_safetensors
    try:
        save_safetensors(final_st, model, metadata={
            "arch_version": "veyra-v2", "step": str(steps), "vocab_size": str(vocab_size)})
        st_note = "saved"
    except Exception as exc:  # safetensors optional
        st_note = f"unavailable ({exc})"
        final_st.unlink(missing_ok=True)
    result = {"checkpoint_pt": str(final_pt), "checkpoint_safetensors": str(final_st),
              "safetensors": st_note, "step": steps, "params": sum(p.numel() for p in model.parameters()),
              "final_loss": losses[-1] if losses else None,
              "first_loss": losses[0] if losses else None,
              "checkpoint_sha256": _sha256(final_pt),
              "anomalies": monitor.summary(), "arch_version": "veyra-v2"}
    logger.info("saved %s (sha256 %s)", final_pt, result["checkpoint_sha256"])
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("checkpoints/veyra010_v2_smoke"))
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup-steps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--context", type=int, default=128)
    args = ap.parse_args()
    with args.data.open("rb") as fh:
        vocab = int(pickle.load(fh).get("vocab_size", 4096))
    cfg = ConfigV2(vocab_size=vocab, context_length=args.context, embed_dim=args.embed_dim,
                   num_layers=args.layers, num_heads=args.heads, num_kv_heads=args.kv_heads)
    print(train_v2(data_path=args.data, output_dir=args.output_dir, steps=args.steps,
                   batch_size=args.batch_size, lr=args.lr, warmup_steps=args.warmup_steps,
                   seed=args.seed, config=cfg))
