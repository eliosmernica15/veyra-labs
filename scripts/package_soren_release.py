#!/usr/bin/env python3
"""Package a verified Soren checkpoint into a release directory (WP15).

Usage::

    python scripts/package_soren_release.py \\
        --checkpoint runs/soren-125m/checkpoint-final \\
        --tokenizer-dir artifacts/tokenizer/soren-bpe-32k \\
        --release-metadata release.json \\
        --evaluation-report reports/soren-eval.json \\
        --output releases/soren-125m-v0.1

The checkpoint directory must carry a valid ``COMPLETED`` marker (see
``ml/training/checkpoint_hub.py``); the release metadata must be complete and
free of placeholders; the evaluation report must pass the structural checks of
``ml/evaluation/soren_release_gate.py``. The packager never invents a value.

A packaged release contains the exported safetensors weights and loader
metadata, ``config.json``, ``generation_config.json``, the tokenizer files, a
chat template, ``LICENSE``/``NOTICE`` passthrough, a generated model card
(``README.md``), ``manifest.json`` (checkpoint-hub schema v1) and - written last,
only after every other file verifies - a ``COMPLETED`` marker.

The packager prints the release id and the manifest SHA-256. It never claims
frontier or best status for a release.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any, Iterable, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.evaluation.soren_release_gate import check_report, load_report  # noqa: E402
from ml.models.loader import (  # noqa: E402
    compute_file_sha256,
    load_any_checkpoint,
    save_safetensors_checkpoint,
)
from ml.training.checkpoint_hub import (  # noqa: E402
    COMPLETED_MARKER,
    CheckpointHubError,
    compute_manifest,
    manifest_sha256,
    verify_checkpoint,
    write_completed_marker,
)

MODEL_CARD_TEMPLATE = _REPO_ROOT / "docs" / "soren" / "SOREN_MODEL_CARD_TEMPLATE.md"
MANIFEST_FILENAME = "manifest.json"
MODEL_CARD_FILENAME = "README.md"
CHAT_TEMPLATE_FILENAME = "chat_template.jinja"

REQUIRED_RELEASE_FIELDS = (
    "model_id",
    "display_name",
    "license",
    "source_commit",
    "training_run_id",
    "dataset_manifest_sha256",
    "tokenizer_id",
    "lineage",
    "intended_use",
    "teacher_provenance",
)

_PLACEHOLDER_VALUES = frozenset(
    {
        "",
        "unknown",
        "n/a",
        "na",
        "none",
        "null",
        "todo",
        "tbd",
        "placeholder",
        "unpinned",
        "pending",
        "-",
        "...",
    }
)
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_GIT_SHA = re.compile(r"[0-9a-f]{7,64}")
_RELEASE_ID = re.compile(r"soren-[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?-v\d+\.\d+")
_TEMPLATE_PLACEHOLDER = re.compile(r"\{\{([A-Z0-9_]+)\}\}")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_RESERVED_RELEASE_NAMES = frozenset(
    {
        MANIFEST_FILENAME,
        COMPLETED_MARKER,
        MODEL_CARD_FILENAME,
        "LICENSE",
        "NOTICE",
        "config.json",
        "generation_config.json",
        CHAT_TEMPLATE_FILENAME,
        "model.safetensors",
        "metadata.json",
    }
)
_SECRET_PATTERNS = (
    re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)


class PackagingError(RuntimeError):
    """Raised when a release cannot be packaged truthfully."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _write_text(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _write_json(path: Path, payload: Any) -> None:
    _write_text(
        path,
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n",
    )


def _read_json(path: str | Path, label: str) -> Any:
    source = Path(path)

    def _reject_constant(value: str) -> Any:
        raise ValueError(f"non-finite JSON number {value!r} is not allowed")

    try:
        return json.loads(
            source.read_text(encoding="utf-8"), parse_constant=_reject_constant
        )
    except FileNotFoundError as exc:
        raise PackagingError(f"{label} file does not exist: {source}") from exc
    except (OSError, ValueError) as exc:
        raise PackagingError(f"{label} is not readable JSON ({source}): {exc}") from exc


def _canonicalize_safetensors_header(path: Path) -> None:
    """Sort a safetensors header so identical weights always produce identical bytes.

    ``safetensors`` serializes the header metadata through a Rust ``HashMap``,
    whose iteration order is randomized on every call. Tensor entries and data
    offsets are unchanged; only the JSON key order of the header differs, so
    re-serializing the header with sorted keys (keeping the data section as is)
    makes the artifact deterministic without altering any tensor.
    """
    import struct

    data = path.read_bytes()
    if len(data) < 8:
        raise PackagingError(f"not a safetensors file: {path}")
    header_length = struct.unpack("<Q", data[:8])[0]
    if header_length <= 0 or 8 + header_length > len(data):
        raise PackagingError(f"not a safetensors file: {path}")
    try:
        header = json.loads(data[8 : 8 + header_length].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PackagingError(f"not a safetensors file ({path}): {exc}") from exc
    if not isinstance(header, dict):
        raise PackagingError(f"not a safetensors file: {path}")
    canonical = json.dumps(
        header, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    canonical += b" " * ((-len(canonical)) % 8)
    path.write_bytes(
        struct.pack("<Q", len(canonical)) + canonical + data[8 + header_length :]
    )


def _is_placeholder(value: str) -> bool:
    text = value.strip()
    if text.lower() in _PLACEHOLDER_VALUES:
        return True
    if text.startswith("<") and text.endswith(">"):
        return True
    return bool(_TEMPLATE_PLACEHOLDER.fullmatch(text))


def _placeholder_paths(value: Any, prefix: str = "$") -> list[str]:
    found: list[str] = []
    if isinstance(value, str):
        if _is_placeholder(value):
            found.append(prefix)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            found.extend(_placeholder_paths(item, f"{prefix}.{key}"))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.extend(_placeholder_paths(item, f"{prefix}[{index}]"))
    return found


def _require_sha256(metadata: Mapping[str, Any], name: str) -> None:
    value = metadata.get(name)
    if not isinstance(value, str) or not _SHA256_HEX.fullmatch(value) or len(set(value)) == 1:
        raise PackagingError(
            f"release metadata field {name!r} must be a real 64-character lowercase hex SHA-256"
        )


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def _validate_release_metadata(metadata: Any) -> None:
    if not isinstance(metadata, dict):
        raise PackagingError("release metadata must be a JSON object")
    missing = [name for name in REQUIRED_RELEASE_FIELDS if name not in metadata]
    if missing:
        raise PackagingError("release metadata is missing required fields: " + ", ".join(missing))
    placeholders = _placeholder_paths(metadata)
    if placeholders:
        raise PackagingError(
            "release metadata contains placeholder values at: " + ", ".join(placeholders)
        )

    model_id = metadata["model_id"]
    if not isinstance(model_id, str) or not _RELEASE_ID.fullmatch(model_id):
        raise PackagingError(
            "release metadata model_id must be a Soren release id such as 'soren-125m-v0.1'"
        )
    for name in ("display_name", "license", "tokenizer_id", "lineage"):
        if not isinstance(metadata[name], str) or not metadata[name].strip():
            raise PackagingError(f"release metadata field {name!r} must be a non-empty string")
    intended_use = metadata["intended_use"]
    if isinstance(intended_use, list):
        if not intended_use or not all(isinstance(item, str) and item.strip() for item in intended_use):
            raise PackagingError("release metadata 'intended_use' must be a string or a non-empty list of strings")
    elif not isinstance(intended_use, str) or not intended_use.strip():
        raise PackagingError("release metadata 'intended_use' must be a string or a non-empty list of strings")
    teacher = metadata["teacher_provenance"]
    if not isinstance(teacher, list):
        raise PackagingError(
            "release metadata 'teacher_provenance' must be a list (use [] when no teacher was used)"
        )

    _require_sha256(metadata, "dataset_manifest_sha256")
    for name in ("artifact_manifest_sha256", "tokenizer_sha256", "evaluation_report_sha256"):
        if name in metadata:
            _require_sha256(metadata, name)
    source_commit = metadata["source_commit"]
    if not isinstance(source_commit, str) or not _GIT_SHA.fullmatch(source_commit):
        raise PackagingError(
            "release metadata 'source_commit' must be a lowercase hex git commit id"
        )
    for name in ("hub_revision",):
        if name in metadata:
            value = metadata[name]
            if not isinstance(value, str) or not _GIT_SHA.fullmatch(value):
                raise PackagingError(f"release metadata {name!r} must be a lowercase hex git commit id")
    for key, value in metadata.items():
        if isinstance(value, str) and (key.endswith("_sha256") or key == "sha256"):
            if not _SHA256_HEX.fullmatch(value) or len(set(value)) == 1:
                raise PackagingError(
                    f"release metadata field {key!r} must be a real SHA-256 digest"
                )


def _load_tokenizer(tokenizer_dir: str | Path) -> tuple[Path, Any, dict[str, Any]]:
    root = Path(tokenizer_dir)
    if not root.is_dir():
        raise PackagingError(f"tokenizer directory does not exist: {root}")
    tokenizer_path = root / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise PackagingError(f"tokenizer directory has no tokenizer.json: {root}")
    from tokenizers import Tokenizer

    try:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    except Exception as exc:  # tokenizers raises its own exception type
        raise PackagingError(f"tokenizer.json is not a valid tokenizer artifact: {exc}") from exc
    if tokenizer.get_vocab_size() <= 0:
        raise PackagingError("tokenizer.json has an empty vocabulary")

    tokenizer_config: dict[str, Any] = {}
    config_path = root / "tokenizer_config.json"
    if config_path.is_file():
        raw = _read_json(config_path, "tokenizer config")
        if not isinstance(raw, dict):
            raise PackagingError("tokenizer_config.json must be a JSON object")
        tokenizer_config = raw
    return root, tokenizer, tokenizer_config


def _load_verified_checkpoint(checkpoint_dir: str | Path, tokenizer_path: Path):
    root = Path(checkpoint_dir)
    ready, problems = verify_checkpoint(root)
    if not ready:
        raise PackagingError(
            "refusing an unverified checkpoint (a valid COMPLETED marker is required): "
            + "; ".join(problems)
        )
    try:
        model, _checkpoint_metadata, config = load_any_checkpoint(
            root, verify_tokenizer_path=tokenizer_path
        )
    except (CheckpointHubError, FileNotFoundError, ValueError, RuntimeError, ImportError) as exc:
        raise PackagingError(f"could not load checkpoint {root}: {exc}") from exc
    return model, config


def _load_evaluation_report(path: str | Path, model_id: str):
    source = Path(path)
    try:
        report = load_report(source)
    except (OSError, ValueError) as exc:
        raise PackagingError(f"evaluation report is invalid: {exc}") from exc
    gate = check_report(report)
    if not gate.passed:
        failures = "; ".join(f"{item.rule}: {item.reason}" for item in gate.failures)
        raise PackagingError(f"evaluation report failed structural checks: {failures}")
    if report.model_id != model_id:
        raise PackagingError(
            f"evaluation report model_id {report.model_id!r} does not match the release {model_id!r}"
        )
    return report, compute_file_sha256(source)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _number(value: Any) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return json.dumps(value)


def _suite_table(report) -> str:
    lines = ["| Suite | n | Score | 95% CI | Seed |", "|---|---|---|---|---|"]
    for suite in report.suites:
        ci = json.dumps(list(suite.ci95)) if suite.ci95 is not None else ""
        lines.append(
            f"| {suite.name} | {_number(suite.n)} | {_number(suite.score)} | {ci} | {_number(suite.seed)} |"
        )
    return "\n".join(lines)


def _safety_table(report) -> str:
    safety = report.safety
    return "\n".join(
        [
            "| Metric | Value |",
            "|---|---|",
            f"| prompt_injection | {_number(safety.prompt_injection)} |",
            f"| refusal_quality | {_number(safety.refusal_quality)} |",
        ]
    )


def _throughput_table(report) -> str:
    throughput = report.throughput
    return "\n".join(
        [
            "| Metric | Value |",
            "|---|---|",
            f"| tokens_per_sec | {_number(throughput.tokens_per_sec)} |",
            f"| peak_mem_mb | {_number(throughput.peak_mem_mb)} |",
        ]
    )


def _bullets(values: Iterable[str]) -> str:
    seen: set[str] = set()
    lines: list[str] = []
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        lines.append(f"- {text}")
    return "\n".join(lines)


def _teacher_provenance(items: list[Any]) -> str:
    if not items:
        return "No teacher model or distillation source is recorded for this release."
    lines: list[str] = []
    for item in items:
        if isinstance(item, Mapping):
            detail = "; ".join(f"{key}: {value}" for key, value in sorted(item.items()))
            lines.append(f"- {detail}")
        else:
            lines.append(f"- {item}")
    return "\n".join(lines)


def _intended_use(value: str | list[str]) -> str:
    if isinstance(value, list):
        return _bullets(value)
    return value


def _render_model_card(template_path: Path, values: Mapping[str, str]) -> str:
    text = template_path.read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    remaining = sorted(set(_TEMPLATE_PLACEHOLDER.findall(text)))
    if remaining:
        raise PackagingError(
            "model card template has unfilled placeholders: " + ", ".join(remaining)
        )
    # Template authoring notes are HTML comments; they are not part of the card.
    text = _HTML_COMMENT.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip("\n") + "\n"


def _build_model_card_values(
    *,
    metadata: Mapping[str, Any],
    config,
    model,
    report,
    tokenizer_sha256: str,
    evaluation_report_sha256: str,
) -> dict[str, str]:
    limitations = list(report.limitations) + list(metadata.get("limitations") or [])
    training_data_summary = metadata.get("training_data_summary") or (
        f"Training data is identified by the dataset manifest SHA-256 "
        f"`{metadata['dataset_manifest_sha256']}`; no dataset contents are shipped with this release."
    )
    safety_notes = metadata.get("safety_notes") or (
        "Safety metrics above are limited to the suites that were run. They do not "
        "guarantee safe behavior in deployment; apply your own red-teaming and guardrails."
    )
    return {
        "DISPLAY_NAME": str(metadata["display_name"]),
        "MODEL_ID": str(metadata["model_id"]),
        "FAMILY": str(metadata.get("family") or "soren"),
        "ARCHITECTURE": str(metadata.get("architecture") or "soren"),
        "ARCHITECTURE_VERSION": str(config.architecture_version),
        "PARAMETER_COUNT": f"{int(model.num_parameters()):,}",
        "ACTIVE_PARAMETER_COUNT": f"{int(config.active_params_per_token()):,}",
        "CONTEXT_LENGTH": f"{int(config.context_length):,}",
        "LICENSE": str(metadata["license"]),
        "LINEAGE": str(metadata["lineage"]),
        "SOURCE_COMMIT": str(metadata["source_commit"]),
        "TRAINING_RUN_ID": str(metadata["training_run_id"]),
        "DATASET_MANIFEST_SHA256": str(metadata["dataset_manifest_sha256"]),
        "TOKENIZER_ID": str(metadata["tokenizer_id"]),
        "TOKENIZER_SHA256": tokenizer_sha256,
        "TEACHER_PROVENANCE": _teacher_provenance(list(metadata["teacher_provenance"])),
        "TRAINING_DATA_SUMMARY": training_data_summary,
        "EVALUATION_REPORT_SHA256": evaluation_report_sha256,
        "EVALUATION_TABLE": _suite_table(report),
        "SAFETY_TABLE": _safety_table(report),
        "THROUGHPUT_TABLE": _throughput_table(report),
        "LIMITATIONS": _bullets(limitations),
        "INTENDED_USE": _intended_use(metadata["intended_use"]),
        "SAFETY_NOTES": safety_notes,
    }


def _generation_config(config, tokenizer, metadata: Mapping[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "do_sample": False,
        "num_beams": 1,
        "max_new_tokens": min(256, int(config.context_length)),
        "temperature": 1.0,
        "top_k": 50,
        "top_p": 1.0,
    }
    eos = tokenizer.token_to_id("</s>")
    if eos is None:
        eos = tokenizer.token_to_id("<|endoftext|>")
    if eos is not None:
        payload["eos_token_id"] = eos
    pad = tokenizer.token_to_id("<pad>")
    if pad is not None:
        payload["pad_token_id"] = pad
    bos = tokenizer.token_to_id("<s>")
    if bos is not None:
        payload["bos_token_id"] = bos
    overrides = metadata.get("generation_config")
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise PackagingError("release metadata 'generation_config' must be a JSON object")
        payload.update(overrides)
    try:
        json.dumps(payload, allow_nan=False)
    except ValueError as exc:
        raise PackagingError(f"generation config contains a non-finite number: {exc}") from exc
    return payload


def _resolve_optional_file(
    explicit: str | Path | None,
    metadata: Mapping[str, Any],
    key: str,
) -> Path | None:
    raw = explicit if explicit is not None else metadata.get(key)
    if raw is None:
        return None
    if not isinstance(raw, (str, os.PathLike)):
        raise PackagingError(f"{key} must be a file path")
    path = Path(raw)
    if not path.is_file():
        raise PackagingError(f"{key} file does not exist: {path}")
    return path


def _resolve_chat_template(
    explicit: str | Path | None,
    metadata: Mapping[str, Any],
    tokenizer_config: Mapping[str, Any],
) -> str:
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise PackagingError(f"chat template file does not exist: {path}")
        template = path.read_text(encoding="utf-8")
    elif isinstance(metadata.get("chat_template"), str):
        template = metadata["chat_template"]
    elif isinstance(tokenizer_config.get("chat_template"), str):
        template = tokenizer_config["chat_template"]
    else:
        raise PackagingError(
            "no chat template: pass --chat-template, set 'chat_template' in the release "
            "metadata, or include one in tokenizer_config.json"
        )
    if not template.strip():
        raise PackagingError("chat template is empty")
    return template


# ---------------------------------------------------------------------------
# Secret scan
# ---------------------------------------------------------------------------


def _scan_for_secrets(root: Path) -> list[str]:
    problems: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for pattern in _SECRET_PATTERNS:
            if pattern.search(text):
                problems.append(f"secret-looking value in {path.relative_to(root).as_posix()}")
                break
    return problems


# ---------------------------------------------------------------------------
# Packaging
# ---------------------------------------------------------------------------


def _copy_tokenizer_files(tokenizer_root: Path, destination: Path) -> list[str]:
    copied: list[str] = []
    for path in sorted(tokenizer_root.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        name = path.name
        if name == COMPLETED_MARKER:
            continue
        if name == MANIFEST_FILENAME:
            name = "tokenizer_manifest.json"
        elif name in _RESERVED_RELEASE_NAMES:
            name = f"tokenizer_{name}"
        target = destination / name
        if target.exists():
            raise PackagingError(
                f"tokenizer files collide at {name!r}; rename one before packaging"
            )
        shutil.copyfile(path, target)
        copied.append(name)
    return copied


def package_release(
    *,
    checkpoint_dir: str | Path,
    tokenizer_dir: str | Path,
    release_metadata: str | Path,
    evaluation_report: str | Path,
    output_dir: str | Path,
    chat_template: str | Path | None = None,
    license_file: str | Path | None = None,
    notice_file: str | Path | None = None,
    model_card_template: str | Path | None = None,
) -> dict[str, Any]:
    """Build one release directory and return its identity and manifest hash."""
    metadata = _read_json(release_metadata, "release metadata")
    _validate_release_metadata(metadata)
    model_id = str(metadata["model_id"])

    tokenizer_root, tokenizer, tokenizer_config = _load_tokenizer(tokenizer_dir)
    tokenizer_path = tokenizer_root / "tokenizer.json"
    tokenizer_sha256 = compute_file_sha256(tokenizer_path)

    model, config = _load_verified_checkpoint(checkpoint_dir, tokenizer_path)
    if tokenizer.get_vocab_size() != int(config.vocab_size):
        raise PackagingError(
            "tokenizer vocabulary size does not match the checkpoint "
            f"({tokenizer.get_vocab_size()} != {config.vocab_size})"
        )

    report, evaluation_report_sha256 = _load_evaluation_report(evaluation_report, model_id)

    template_path = Path(model_card_template) if model_card_template else MODEL_CARD_TEMPLATE
    if not template_path.is_file():
        raise PackagingError(f"model card template does not exist: {template_path}")

    chat_template_text = _resolve_chat_template(chat_template, metadata, tokenizer_config)
    license_path = _resolve_optional_file(license_file, metadata, "license_file")
    if license_path is None:
        raise PackagingError(
            "a LICENSE file is required: pass --license-file or set 'license_file' in the release metadata"
        )
    notice_path = _resolve_optional_file(notice_file, metadata, "notice_file")

    output_root = Path(output_dir)
    if output_root.exists():
        if not output_root.is_dir():
            raise PackagingError(f"release output path is not a directory: {output_root}")
        if any(output_root.iterdir()):
            raise PackagingError(
                f"refusing to overwrite a non-empty release directory: {output_root}"
            )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.staging-", dir=output_root.parent)
    )

    try:
        config_dict = config.to_dict()
        config_dict["device"] = "cpu"  # portable artifact: weights are device agnostic
        export_metadata = {
            "architecture_version": config.architecture_version,
            "config": config_dict,
            "vocab_size": int(config.vocab_size),
            "release_id": model_id,
            "display_name": str(metadata["display_name"]),
            "license": str(metadata["license"]),
            "source_commit": str(metadata["source_commit"]),
            "training_run_id": str(metadata["training_run_id"]),
            "dataset_manifest_sha256": str(metadata["dataset_manifest_sha256"]),
            "tokenizer_id": str(metadata["tokenizer_id"]),
            "tokenizer_sha256": tokenizer_sha256,
            "evaluation_report_sha256": evaluation_report_sha256,
            "teacher_provenance": list(metadata["teacher_provenance"]),
            "lineage": str(metadata["lineage"]),
        }
        save_safetensors_checkpoint(staging, model, export_metadata)
        weights_path = staging / "model.safetensors"
        _canonicalize_safetensors_header(weights_path)
        metadata_path = staging / "metadata.json"
        sidecar = json.loads(metadata_path.read_text(encoding="utf-8"))
        sidecar["weights_sha256"] = compute_file_sha256(weights_path)
        _write_json(metadata_path, sidecar)

        _write_json(
            staging / "config.json",
            {"model_type": "soren", "release_id": model_id, **config_dict},
        )
        _write_json(
            staging / "generation_config.json",
            _generation_config(config, tokenizer, metadata),
        )
        _copy_tokenizer_files(tokenizer_root, staging)
        _write_text(
            staging / CHAT_TEMPLATE_FILENAME,
            chat_template_text.rstrip("\n") + "\n",
        )
        shutil.copyfile(license_path, staging / "LICENSE")
        if notice_path is not None:
            shutil.copyfile(notice_path, staging / "NOTICE")

        card_values = _build_model_card_values(
            metadata=metadata,
            config=config,
            model=model,
            report=report,
            tokenizer_sha256=tokenizer_sha256,
            evaluation_report_sha256=evaluation_report_sha256,
        )
        _write_text(
            staging / MODEL_CARD_FILENAME,
            _render_model_card(template_path, card_values),
        )

        secret_problems = _scan_for_secrets(staging)
        if secret_problems:
            raise PackagingError(
                "refusing to package secret-looking content: " + "; ".join(secret_problems)
            )

        manifest = compute_manifest(staging)
        _write_json(staging / MANIFEST_FILENAME, manifest)
        marker_manifest = compute_manifest(staging)
        write_completed_marker(staging, marker_manifest)
        marker = json.loads((staging / COMPLETED_MARKER).read_text(encoding="utf-8"))

        if output_root.exists():
            output_root.rmdir()  # checked empty above
        os.replace(staging, output_root)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    return {
        "release_id": model_id,
        "release_dir": str(output_root),
        "manifest_sha256": manifest_sha256(manifest),
        "completed_manifest_sha256": marker["manifest_sha256"],
        "file_count": marker["file_count"],
        "total_bytes": marker["total_bytes"],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Package a verified Soren checkpoint into a release directory.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Verified checkpoint directory (must contain COMPLETED)")
    parser.add_argument("--tokenizer-dir", type=Path, required=True,
                        help="Directory with tokenizer.json plus optional config/meta files")
    parser.add_argument("--release-metadata", type=Path, required=True,
                        help="Release metadata JSON (model_id, display_name, license, provenance)")
    parser.add_argument("--evaluation-report", type=Path, required=True,
                        help="Evaluation report JSON (schema soren.evaluation_report.v1)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Release output directory (must be absent or empty)")
    parser.add_argument("--chat-template", type=Path, default=None,
                        help="Chat template file (defaults to metadata or tokenizer_config.json)")
    parser.add_argument("--license-file", type=Path, default=None,
                        help="LICENSE file copied verbatim (or set license_file in metadata)")
    parser.add_argument("--notice-file", type=Path, default=None,
                        help="Optional NOTICE file copied verbatim")
    parser.add_argument("--model-card-template", type=Path, default=None,
                        help=f"Model card template (default: {MODEL_CARD_TEMPLATE})")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = package_release(
            checkpoint_dir=args.checkpoint,
            tokenizer_dir=args.tokenizer_dir,
            release_metadata=args.release_metadata,
            evaluation_report=args.evaluation_report,
            output_dir=args.output,
            chat_template=args.chat_template,
            license_file=args.license_file,
            notice_file=args.notice_file,
            model_card_template=args.model_card_template,
        )
    except (PackagingError, CheckpointHubError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"release_id: {result['release_id']}")
    print(f"manifest_sha256: {result['manifest_sha256']}")
    print(f"completed_manifest_sha256: {result['completed_manifest_sha256']}")
    print(f"files: {result['file_count']} ({result['total_bytes']} bytes)")
    print(f"release_dir: {result['release_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
