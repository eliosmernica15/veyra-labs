"""Safe serialization for Veyra training/instruction datasets.

Datasets are written with ``torch.save`` and read with
``torch.load(..., weights_only=True)`` so that loading a dataset never executes
arbitrary pickled code. A small allow-list of inert objects (pathlib paths and
``torch.device``) preserves compatibility with older repo-generated ``.pt``
datasets. Legacy ``pickle.dump`` files are refused by default; trusted ones must
be converted explicitly with ``scripts/convert_legacy_dataset.py
--trust-legacy-pickle``.
"""
from __future__ import annotations

import pickle
from pathlib import Path, PosixPath, WindowsPath
from typing import Any

import torch
from torch.serialization import safe_globals

_DATASET_SAFE_GLOBALS = [Path, PosixPath, WindowsPath, torch.device]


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
        with safe_globals(_DATASET_SAFE_GLOBALS):
            dataset = torch.load(path, weights_only=True, map_location="cpu")
    except pickle.UnpicklingError as exc:
        raise ValueError(
            f"{path} is not a weights-only PyTorch dataset; legacy pickle loading "
            "is disabled. Regenerate the dataset as a .pt file or convert a trusted "
            "legacy pickle with scripts/convert_legacy_dataset.py "
            "--trust-legacy-pickle."
        ) from exc
    if not isinstance(dataset, dict) or not isinstance(dataset.get("samples"), list):
        raise ValueError(f"{path} must contain a dictionary with a samples list")
    return dataset
