from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import torch


def save_dataset(
    dataset: dict[str, Any],
    path: Path,
    *,
    exclusive: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "xb" if exclusive else "wb"
    with path.open(mode) as output:
        torch.save(dataset, output)


def load_dataset(path: Path) -> dict[str, Any]:
    try:
        dataset = torch.load(path, weights_only=True, map_location="cpu")
    except pickle.UnpicklingError as exc:
        raise ValueError(
            f"{path} is not a weights-only PyTorch dataset; legacy pickle loading "
            "is disabled. Regenerate the dataset as a .pt file."
        ) from exc
    if not isinstance(dataset, dict) or not isinstance(dataset.get("samples"), list):
        raise ValueError(f"{path} must contain a dictionary with a samples list")
    return dataset
