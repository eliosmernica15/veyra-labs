#!/usr/bin/env python3
"""Build a ``soren.dataset_manifest.v1`` JSON from a YAML/JSON config.

The command is read-only on datasets: it hashes declared sources and report
files and either prints the manifest or writes it to an explicit output path.

Usage::

    python scripts/build_soren_dataset_manifest.py \
        --config configs/soren/dataset_manifest.yaml.example

    python scripts/build_soren_dataset_manifest.py \
        --config configs/soren/dataset_manifest.yaml.example \
        --output datasets/soren/dataset_manifest.json

Config keys (YAML or JSON; see ``configs/soren/dataset_manifest.yaml.example``):
``dataset_id``, ``revision``, ``sources`` (list of ``uri``/``license`` plus a
``sha256`` or a local ``path`` to hash), ``splits``, ``dedup_report``,
``contamination_report``, ``token_counts``, ``license_matrix`` and an optional
``output`` path. Report values may be inline objects, file paths or existing
SHA-256 digests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.data.soren_dataset_manifest import (  # noqa: E402
    build_manifest,
    write_manifest,
)

_ALLOWED_KEYS = frozenset({
    "dataset_id",
    "revision",
    "sources",
    "splits",
    "dedup_report",
    "contamination_report",
    "token_counts",
    "license_matrix",
    "output",
})
_SOURCE_KEYS = frozenset({"uri", "license", "sha256", "path"})
_HEX_DIGEST_LENGTH = 64


class ConfigError(ValueError):
    """Raised when the manifest config is malformed or points at missing inputs."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML (or JSON) config mapping with a clear error on failure."""
    source = Path(path)
    if not source.is_file():
        raise ConfigError(f"config not found: {source}")
    text = source.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
    except ImportError:
        if source.suffix.lower() != ".json":
            raise ConfigError(
                f"PyYAML is not installed, so only JSON configs can be read: {source}"
            )
        data = json.loads(text)
    else:
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigError(f"config {source} is not valid YAML/JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config {source} must be a mapping, got {type(data).__name__}")
    unknown = sorted(set(data) - _ALLOWED_KEYS)
    if unknown:
        raise ConfigError(
            f"config {source} has unknown keys: {', '.join(map(str, unknown))}; "
            f"allowed: {', '.join(sorted(_ALLOWED_KEYS))}"
        )
    return data


def _resolve_source(index: int, entry: Any) -> dict[str, str]:
    if not isinstance(entry, dict):
        raise ConfigError(f"sources[{index}] must be a mapping, got {type(entry).__name__}")
    unknown = sorted(set(entry) - _SOURCE_KEYS)
    if unknown:
        raise ConfigError(
            f"sources[{index}] has unknown keys: {', '.join(map(str, unknown))}; "
            f"allowed: {', '.join(sorted(_SOURCE_KEYS))}"
        )
    uri = str(entry.get("uri") or "").strip()
    license_name = str(entry.get("license") or "").strip()
    if not uri:
        raise ConfigError(f"sources[{index}] is missing uri")
    if not license_name:
        raise ConfigError(f"sources[{index}] ({uri}) is missing license")

    digest = entry.get("sha256")
    local_path: Path | None = None
    if entry.get("path"):
        local_path = Path(str(entry["path"]))
    elif "://" not in uri:
        local_path = Path(uri)
    if local_path is not None:
        if not local_path.exists():
            raise ConfigError(f"sources[{index}] path not found: {local_path}")
        if digest is None:
            if not local_path.is_file():
                raise ConfigError(
                    f"sources[{index}] {local_path} is a directory; provide sha256 explicitly"
                )
            digest = _sha256_file(local_path)
    if digest is None:
        raise ConfigError(
            f"sources[{index}] ({uri}) needs sha256, or a local path/file to hash"
        )
    return {"uri": uri, "license": license_name, "sha256": str(digest)}


def _resolve_report(value: Any, name: str) -> Any:
    """Return an inline object, an existing digest, or the parsed JSON at a path."""
    if value is None:
        raise ConfigError(f"{name} is required")
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        if len(text) == _HEX_DIGEST_LENGTH and all(ch in "0123456789abcdef" for ch in text):
            return text
        path = Path(text)
        if not path.is_file():
            raise ConfigError(f"{name} file not found: {path}")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{name} file {path} is not valid JSON: {exc}") from exc
    raise ConfigError(f"{name} must be a mapping, a JSON file path or a sha256 digest")


def manifest_from_config(config: dict[str, Any]) -> dict[str, Any]:
    """Build a manifest payload from an already-loaded config mapping."""
    missing = [
        name for name in ("dataset_id", "revision", "sources", "splits", "token_counts")
        if name not in config
    ]
    if missing:
        raise ConfigError(f"config is missing required keys: {', '.join(missing)}")
    raw_sources = config["sources"]
    if not isinstance(raw_sources, list):
        raise ConfigError(f"sources must be a list, got {type(raw_sources).__name__}")
    sources = [_resolve_source(index, entry) for index, entry in enumerate(raw_sources)]
    return build_manifest(
        sources,
        config["splits"],
        _resolve_report(config.get("dedup_report"), "dedup_report"),
        _resolve_report(config.get("contamination_report"), "contamination_report"),
        config["token_counts"],
        _resolve_report(config.get("license_matrix"), "license_matrix"),
        dataset_id=config["dataset_id"],
        revision=config["revision"],
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a soren.dataset_manifest.v1 JSON from a YAML/JSON config.",
    )
    parser.add_argument("--config", type=Path, required=True, help="Manifest config (YAML or JSON)")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the manifest here (overrides config 'output'); default: print to stdout",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        manifest = manifest_from_config(config)
        output = args.output or (Path(str(config["output"])) if config.get("output") else None)
        if output is None:
            sys.stdout.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        else:
            digest = write_manifest(output, manifest)
            print(f"wrote {output} (sha256 {digest})")
    except (ConfigError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
