#!/usr/bin/env python3
"""GGUF export for Soren checkpoints - documented STUB (WP53).

Real GGUF conversion requires llama.cpp tooling
(``convert_hf_to_gguf.py`` plus ``llama-quantize``) and a verified
tensor-name/metadata mapping for the ``veyra-007``/``veyra-008``
architectures. That tooling is not vendored in this repository and is not
present in the environments this script is tested in, so this script
deliberately does **not** produce a ``.gguf`` file. Faking one (renaming a
safetensors file, writing a header-only stub, ...) would produce an
artifact that silently cannot be loaded by llama.cpp, so the stub refuses.

What the stub does instead - the parts that are true today:

1. validates the checkpoint manifest binding: the weights and tokenizer
   SHA-256 digests recorded in ``metadata.json`` (and in a demo-style
   ``manifest.json`` when present) must match the actual files, and the
   tokenizer vocabulary must match the checkpoint config;
2. reads the tensor inventory (name, shape, dtype) from the safetensors
   header via ``safetensors.safe_open`` without loading tensor data;
3. writes an export-manifest JSON describing those tensors, the artifact
   hashes, and the quantization plan that a real conversion would apply
   (planned, not applied).

Usage::

    python scripts/export_gguf.py \\
        --checkpoint /path/to/checkpoint \\
        --output reports/soren_gguf_export_manifest.json

Asking for a ``.gguf`` output path is refused (exit code 2, no file is
created). The supported serving path until a real converter exists is the
native backend (``ml/serving/native_veyra.py``) - see
``docs/soren/SOREN_INDEPENDENT_SERVE.md``.

Exit codes: 0 export manifest written, 2 invalid input, refused ``.gguf``
output, or a checkpoint whose recorded hashes do not match its files.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.serving.backends import manifest_sha256  # noqa: E402
from ml.tokenizer.artifacts import sha256_file  # noqa: E402

SCHEMA_ID = "soren.gguf_export_manifest.v1"
STATUS_STUB = "stub_no_gguf_produced"
STUB_REASON = (
    "Real GGUF conversion requires llama.cpp tooling (convert_hf_to_gguf.py / "
    "llama-quantize and a verified veyra architecture adapter) which is not "
    "present or vendored in this environment; refusing to fake a .gguf binary."
)
CONVERTER_PROGRAMS = ("convert_hf_to_gguf.py", "convert_hf_to_gguf", "llama-quantize")


class GgufExportRefusedError(RuntimeError):
    """Raised when a real ``.gguf`` artifact is requested from the stub."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a Soren checkpoint and write a GGUF export manifest. "
            "STUB: no .gguf binary is produced (see module docstring)."
        ),
    )
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Local checkpoint directory to inspect")
    parser.add_argument("--tokenizer", type=Path, default=None,
                        help="Tokenizer JSON (default: checkpoint/tokenizer.json "
                             "or the path recorded in checkpoint metadata)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Export-manifest JSON path to write. A .gguf path is refused.")
    parser.add_argument("--quantization", default="Q8_0",
                        help="Quantization a real conversion would apply (planned only; "
                             "default: Q8_0)")
    return parser


# ---------------------------------------------------------------------------
# llama.cpp detection (reported honestly; never assumed)
# ---------------------------------------------------------------------------


def find_llama_cpp_converters() -> dict[str, Any]:
    """Report which llama.cpp converter programs are actually present."""
    searched: list[str] = []
    found: list[str] = []
    for program in CONVERTER_PROGRAMS:
        searched.append(program)
        located = shutil.which(program)
        if located:
            found.append(located)
    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        searched.append(env_dir)
        for program in CONVERTER_PROGRAMS:
            candidate = Path(env_dir) / program
            if candidate.is_file():
                found.append(str(candidate))
    return {"available": bool(found), "found": found, "searched": searched}


# ---------------------------------------------------------------------------
# Checkpoint inspection
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def _metadata_for(checkpoint: Path, weights: Path) -> dict[str, Any]:
    if checkpoint.is_dir():
        return _read_json(checkpoint / "metadata.json")
    meta = _read_json(weights.with_suffix(".meta.json"))
    return meta or _read_json(weights.parent / "metadata.json")


def _discover_weights(checkpoint: Path) -> Path:
    if checkpoint.is_dir():
        for name in ("model.safetensors", "checkpoint_final.pt"):
            candidate = checkpoint / name
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"no model.safetensors/checkpoint_final.pt inside checkpoint directory: {checkpoint}"
        )
    if checkpoint.is_file():
        return checkpoint
    raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")


def _discover_tokenizer(
    checkpoint: Path, metadata: Mapping[str, Any], explicit: Optional[Path]
) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    if checkpoint.is_dir():
        candidates.append(checkpoint / "tokenizer.json")
    recorded = metadata.get("tokenizer_path")
    if isinstance(recorded, str) and recorded:
        candidates.append(Path(recorded))
    candidates.append(checkpoint.parent / "tokenizer.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "no tokenizer found for checkpoint; pass --tokenizer or place tokenizer.json "
        f"in the checkpoint directory (looked in: {', '.join(str(c) for c in candidates)})"
    )


def _check_recorded_digest(label: str, recorded: Any, actual: str) -> None:
    if recorded is None:
        return
    if not isinstance(recorded, str) or recorded.lower() != actual.lower():
        raise ValueError(
            f"{label} sha256 recorded in the checkpoint manifest ({recorded!r}) does "
            f"not match the actual file digest ({actual!r}); refusing to export a "
            "checkpoint whose manifest binding is broken"
        )


def _check_demo_manifest(checkpoint: Path, actual_by_name: Mapping[str, str]) -> None:
    """Validate a demo-style ``manifest.json`` (``files[name].sha256``) when present."""
    manifest_path = checkpoint / "manifest.json" if checkpoint.is_dir() else None
    if manifest_path is None or not manifest_path.is_file():
        return
    data = _read_json(manifest_path)
    files = data.get("files")
    if not isinstance(files, Mapping):
        return
    for name, actual in actual_by_name.items():
        entry = files.get(name)
        if isinstance(entry, Mapping):
            _check_recorded_digest(f"manifest.json entry {name!r}", entry.get("sha256"), actual)


def _tensor_inventory(weights: Path) -> tuple[list[dict[str, Any]], dict[str, str], str]:
    """Return (tensors, safetensors_header_metadata, format) without loading data."""
    if weights.suffix == ".safetensors":
        from safetensors import safe_open

        tensors: list[dict[str, Any]] = []
        with safe_open(str(weights), framework="pt") as handle:
            header_metadata = {str(k): str(v) for k, v in (handle.metadata() or {}).items()}
            for name in sorted(handle.keys()):
                view = handle.get_slice(name)
                shape = [int(dim) for dim in view.get_shape()]
                numel = math.prod(shape) if shape else 1
                tensors.append(
                    {
                        "name": name,
                        "shape": shape,
                        "dtype": str(view.get_dtype()),
                        "numel": int(numel),
                    }
                )
        return tensors, header_metadata, "safetensors"

    if weights.suffix == ".pt":
        import torch

        try:
            state = torch.load(str(weights), map_location="cpu", weights_only=True)
        except Exception as exc:  # noqa: BLE001 - report any unreadable weights honestly
            raise ValueError(f"{weights}: cannot read tensors for the export manifest: {exc}") from exc
        candidates: list[Any] = []
        if isinstance(state, Mapping):
            for key in ("model_state_dict", "state_dict"):
                if isinstance(state.get(key), Mapping):
                    candidates.append(state[key])
                    break
            else:
                candidates.append(state)
        tensors = []
        for name, value in sorted(
            (str(k), v) for candidate in candidates for k, v in candidate.items()
        ):
            shape = getattr(value, "shape", None)
            dtype = getattr(value, "dtype", None)
            if shape is None or dtype is None:
                continue
            shape_list = [int(dim) for dim in shape]
            tensors.append(
                {
                    "name": name,
                    "shape": shape_list,
                    "dtype": str(dtype).removeprefix("torch."),
                    "numel": int(math.prod(shape_list) if shape_list else 1),
                }
            )
        if not tensors:
            raise ValueError(f"{weights}: no tensors found for the export manifest")
        return tensors, {}, "pytorch"

    raise ValueError(f"{weights}: unsupported weights format {weights.suffix!r} for export inspection")


def _tokenizer_vocab_size(tokenizer_path: Path) -> int:
    from tokenizers import Tokenizer

    return int(Tokenizer.from_file(str(tokenizer_path)).get_vocab_size())


def inspect_checkpoint(
    checkpoint: str | Path,
    tokenizer_path: Optional[str | Path] = None,
    *,
    quantization: str = "Q8_0",
) -> dict[str, Any]:
    """Validate a checkpoint and build the (stub) GGUF export manifest in memory.

    Raises ``ValueError`` when the recorded weights/tokenizer digests or the
    tokenizer vocabulary do not match the actual files/config - a broken
    manifest binding must never be papered over by an export description.
    """
    root = Path(checkpoint)
    if not root.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {root}")
    weights = _discover_weights(root)
    metadata = _metadata_for(root, weights)
    tokenizer = _discover_tokenizer(
        root, metadata, Path(tokenizer_path) if tokenizer_path is not None else None
    )

    weights_sha256 = sha256_file(weights)
    tokenizer_sha256 = sha256_file(tokenizer)
    _check_recorded_digest("weights", metadata.get("weights_sha256"), weights_sha256)
    _check_recorded_digest("tokenizer", metadata.get("tokenizer_sha256"), tokenizer_sha256)
    _check_demo_manifest(
        root, {weights.name: weights_sha256, tokenizer.name: tokenizer_sha256}
    )

    config = metadata.get("config") if isinstance(metadata.get("config"), Mapping) else {}
    vocab_size = _tokenizer_vocab_size(tokenizer)
    config_vocab = config.get("vocab_size", metadata.get("vocab_size"))
    if config_vocab is not None and int(config_vocab) != vocab_size:
        raise ValueError(
            f"tokenizer vocabulary ({vocab_size}) does not match the checkpoint "
            f"config vocab_size ({config_vocab}); refusing to export"
        )

    tensors, header_metadata, weights_format = _tensor_inventory(weights)
    artifact_manifest = {"weights": weights_sha256, "tokenizer": tokenizer_sha256}
    artifact_sha256 = manifest_sha256(artifact_manifest)
    converters = find_llama_cpp_converters()
    model_id = (
        str(metadata.get("release_id") or metadata.get("model_id") or "")
        or (root.name if root.is_dir() else root.stem)
    )

    return {
        "schema": SCHEMA_ID,
        "status": STATUS_STUB,
        "gguf_produced": False,
        "gguf_path": None,
        "reason": STUB_REASON,
        "checkpoint": str(root.resolve()),
        "model_id": model_id,
        "architecture_version": str(
            config.get("architecture_version")
            or metadata.get("architecture_version")
            or ""
        ),
        "config": dict(config),
        "weights": {
            "path": str(weights.resolve()),
            "name": weights.name,
            "sha256": weights_sha256,
            "format": weights_format,
        },
        "tokenizer": {
            "path": str(tokenizer.resolve()),
            "name": tokenizer.name,
            "sha256": tokenizer_sha256,
            "vocab_size": vocab_size,
        },
        "tensors": tensors,
        "tensor_count": len(tensors),
        # Stored tensors only: tied/shared tensors are deduplicated in the
        # safetensors file, so this is not the model parameter count.
        "stored_tensor_numel": sum(int(tensor["numel"]) for tensor in tensors),
        "safetensors_metadata": header_metadata,
        "artifact_manifest": artifact_manifest,
        "artifact_manifest_sha256": artifact_sha256,
        "quantization_plan": {
            "requested": quantization,
            "applied": False,
            "status": "planned_not_applied",
            "note": (
                "Quantization would be applied by llama-quantize after a real "
                "conversion; no quantized artifact was produced by this stub."
            ),
        },
        "llama_cpp": {
            "available": converters["available"],
            "found": converters["found"],
            "searched": converters["searched"],
            "note": (
                "Even where converter programs are on PATH, a veyra architecture "
                "adapter and a load-parity check against the native backend are "
                "still required; neither exists yet."
            ),
        },
        "limitations": [
            STUB_REASON,
            "Tensor inventory is read from the safetensors header via safe_open "
            "(name/shape/dtype only); no tensor data was converted or quantized.",
            "GGUF tensor naming and architecture metadata mapping for veyra "
            "checkpoints are not implemented; the native backend remains the "
            "supported offline serving path.",
        ],
    }


def write_export_manifest(
    checkpoint: str | Path,
    output: str | Path,
    tokenizer_path: Optional[str | Path] = None,
    *,
    quantization: str = "Q8_0",
) -> dict[str, Any]:
    """Write the stub export manifest JSON; refuse ``.gguf`` outputs outright."""
    destination = Path(output)
    if destination.suffix.lower() == ".gguf":
        raise GgufExportRefusedError(
            f"refusing to fake a .gguf binary at {destination}: {STUB_REASON} "
            "Write the export manifest JSON instead (a non-.gguf --output path)."
        )
    manifest = inspect_checkpoint(
        checkpoint, tokenizer_path, quantization=quantization
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = write_export_manifest(
            args.checkpoint,
            args.output,
            args.tokenizer,
            quantization=args.quantization,
        )
    except (GgufExportRefusedError, OSError, ValueError, TypeError, KeyError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("STUB: no .gguf binary was produced; real GGUF conversion requires "
          "llama.cpp tooling that is not present/verified here.")
    print(f"export manifest: {args.output}")
    print(f"tensors described: {manifest['tensor_count']} "
          f"(stored_tensor_numel={manifest['stored_tensor_numel']})")
    print(f"quantization plan (not applied): {manifest['quantization_plan']['requested']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
