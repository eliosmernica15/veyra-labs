#!/usr/bin/env python3
"""Convert a trusted legacy pickle dataset to the weights-only .pt format."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import torch

from ml.data.serialization import load_dataset, save_dataset


def _validate_safe_value(value: Any, path: str) -> None:
    if value is None or type(value) in (bool, int, float, str) or type(value) is torch.Tensor:
        return
    if type(value) in (list, tuple):
        for index, item in enumerate(value):
            _validate_safe_value(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} contains a non-string metadata key")
            _validate_safe_value(item, f"{path}.{key}")
        return
    raise ValueError(f"{path} contains unsupported type {type(value).__name__}")


def convert_legacy_pickle(
    input_path: Path,
    output_path: Path,
    *,
    trust_legacy_pickle: bool = False,
) -> None:
    if not trust_legacy_pickle:
        raise ValueError(
            "Legacy pickle conversion can execute code from the input; "
            "pass trust_legacy_pickle=True only for a trusted file"
        )
    if output_path.suffix.lower() != ".pt":
        raise ValueError("The safe dataset output must use the .pt extension")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    with input_path.open("rb") as source:
        dataset = pickle.load(source)
    if not isinstance(dataset, dict) or not isinstance(dataset.get("samples"), list):
        raise ValueError(f"{input_path} must contain a dictionary with a samples list")
    _validate_safe_value(dataset, "dataset")
    save_dataset(dataset, output_path, exclusive=True)
    load_dataset(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--trust-legacy-pickle",
        action="store_true",
        required=True,
        help="allow code execution from this trusted pickle input",
    )
    args = parser.parse_args()
    convert_legacy_pickle(
        args.input,
        args.output,
        trust_legacy_pickle=args.trust_legacy_pickle,
    )
