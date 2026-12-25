#!/usr/bin/env python3
"""Offline Qwen3 compatibility checks for Soren teacher use (master plan §6.1).

This module only *verifies metadata* of an already-downloaded local snapshot.
It never downloads, never loads weights, and never enables remote code. A real
teacher run still requires the opt-in, pinned, rights-reviewed path in
``ml.foundation.hf_loader`` (``trust_remote_code=False``) and
``ml.foundation.teacher_catalog.require_approved_teacher``.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PICKLE_SUFFIXES = {".bin", ".pt", ".pth", ".ckpt", ".pkl"}
_REQUIRED_SPECIAL_FIELDS = ("eos_token", "pad_token", "bos_token")


class QwenCompatError(RuntimeError):
    """Raised when a snapshot cannot be checked at all (missing/unreadable)."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class CompatCheck:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class CompatReport:
    model_id: str
    revision: str
    snapshot_dir: str
    checks: List[CompatCheck] = field(default_factory=list)
    files: Dict[str, str] = field(default_factory=dict)
    weights_bytes: int = 0
    available_ram_bytes: Optional[int] = None
    notes: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks) and bool(self.checks)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["passed"] = self.passed
        return data


def _available_ram_bytes() -> Optional[int]:
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        try:
            import os

            return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_AVPHYS_PAGES"))  # type: ignore[attr-defined]
        except Exception:
            return None


def check_snapshot(
    snapshot_dir: str | Path,
    *,
    model_id: str,
    expected_revision: str,
    expected_hashes: Mapping[str, str],
    license_review_ref: str,
    available_ram_bytes: Optional[int] = -1,
) -> CompatReport:
    """Verify a local snapshot against a pinned revision and hash manifest.

    ``expected_hashes`` must be the exact regular-file set (relative POSIX
    paths) with lowercase SHA-256 digests. Any missing, extra or altered file
    fails. Pickle-weight files fail regardless of hashes.
    """
    root = Path(snapshot_dir)
    if not root.is_dir():
        raise QwenCompatError(f"snapshot directory not found: {root}")
    report = CompatReport(
        model_id=model_id,
        revision=expected_revision,
        snapshot_dir=str(root),
        available_ram_bytes=(
            _available_ram_bytes() if available_ram_bytes == -1 else available_ram_bytes
        ),
    )
    checks = report.checks

    revision_ok = bool(_REVISION_RE.fullmatch(expected_revision or ""))
    checks.append(CompatCheck("pinned_revision_format", revision_ok,
                              "expected_revision must be a full 40-character lowercase commit sha"))

    if not license_review_ref or not str(license_review_ref).strip():
        checks.append(CompatCheck("license_review_recorded", False, "license_review_ref is empty"))
    else:
        checks.append(CompatCheck("license_review_recorded", True, str(license_review_ref)))

    files = sorted(p for p in root.rglob("*") if p.is_file())
    rel = {p.relative_to(root).as_posix(): p for p in files}
    report.files = {name: _sha256_file(path) for name, path in rel.items()}

    expected = dict(expected_hashes)
    hash_format_ok = all(_SHA256_RE.fullmatch(v or "") for v in expected.values())
    checks.append(CompatCheck("expected_hashes_well_formed", hash_format_ok,
                              "every expected hash must be 64 lowercase hex characters"))

    missing = sorted(set(expected) - set(rel))
    extra = sorted(set(rel) - set(expected))
    checks.append(CompatCheck("exact_file_list", not missing and not extra,
                              f"missing={missing} extra={extra}" if (missing or extra) else "file list matches exactly"))

    mismatched = sorted(n for n in expected if n in report.files and expected[n].lower() != report.files[n])
    checks.append(CompatCheck("sha256_manifest", hash_format_ok and not mismatched and not missing,
                              f"mismatched={mismatched}" if mismatched else "all hashes match"))

    pickle_files = sorted(n for n in rel if Path(n).suffix.lower() in _PICKLE_SUFFIXES)
    checks.append(CompatCheck("no_pickle_weights", not pickle_files,
                              f"pickle weight files present: {pickle_files}" if pickle_files else "safetensors-only weights"))

    safetensors = [n for n in rel if n.lower().endswith(".safetensors")]
    report.weights_bytes = sum(rel[n].stat().st_size for n in safetensors)
    checks.append(CompatCheck("safetensors_present", bool(safetensors),
                              f"{len(safetensors)} safetensors file(s), {report.weights_bytes} bytes"))

    if report.available_ram_bytes:
        fits = report.weights_bytes <= 0.7 * report.available_ram_bytes
        checks.append(CompatCheck("memory_estimate", fits,
                                  f"weights={report.weights_bytes}B available={report.available_ram_bytes}B (70% gate)"))
    else:
        report.notes.append("available RAM unknown; memory gate skipped (loaders must still refuse oversized loads)")

    # Tokenizer / chat-template / special-token behaviour.
    tok_json = rel.get("tokenizer.json")
    tok_cfg_path = rel.get("tokenizer_config.json")
    checks.append(CompatCheck("tokenizer_present", tok_json is not None and tok_cfg_path is not None,
                              "tokenizer.json and tokenizer_config.json required"))

    chat_template = ""
    special: Dict[str, Any] = {}
    if tok_cfg_path is not None:
        try:
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            chat_template = str(tok_cfg.get("chat_template") or tok_cfg.get("chat_template_jinja") or "")
            special = {k: tok_cfg.get(k) for k in _REQUIRED_SPECIAL_FIELDS}
        except (ValueError, OSError) as exc:
            checks.append(CompatCheck("tokenizer_config_parse", False, str(exc)))
    jinja = rel.get("chat_template.jinja")
    if jinja is not None and jinja.stat().st_size > 0:
        chat_template = chat_template or jinja.read_text(encoding="utf-8", errors="replace")
    checks.append(CompatCheck("chat_template_present", bool(chat_template.strip()),
                              "non-empty chat template required for chat use"))
    checks.append(CompatCheck("special_tokens_present", all(v for v in special.values()),
                              f"special tokens: {special}" if special else "tokenizer_config.json missing/unparsed"))

    if tok_json is not None:
        try:
            parsed = json.loads(tok_json.read_text(encoding="utf-8"))
            vocab = (parsed.get("model") or {}).get("vocab") or {}
            checks.append(CompatCheck("tokenizer_vocab_parse", isinstance(vocab, dict) and len(vocab) > 0,
                                      f"vocab entries: {len(vocab) if isinstance(vocab, dict) else 'n/a'}"))
        except (ValueError, OSError) as exc:
            checks.append(CompatCheck("tokenizer_vocab_parse", False, str(exc)))

    if "config.json" not in rel:
        checks.append(CompatCheck("config_present", False, "config.json is required"))
    return report


def smoke_prompts() -> List[Dict[str, Any]]:
    """Deterministic smoke prompts (no benchmark answers, no external content)."""
    return [
        {"id": "smoke-hello", "prompt": "Say hello in one short sentence.", "max_new_tokens": 32},
        {"id": "smoke-add", "prompt": "What is 2 + 3? Reply with the number only.", "max_new_tokens": 16},
        {"id": "smoke-json", "prompt": "Reply with a JSON object with one key \"ok\" set to true.", "max_new_tokens": 32},
    ]


def check_context_bound(prompts: Sequence[Mapping[str, Any]], context_length: int) -> bool:
    """Conservative bound: prompt characters must fit the token context (chars >= tokens)."""
    if context_length <= 0:
        return False
    return all(len(str(p.get("prompt", ""))) + int(p.get("max_new_tokens", 0)) <= context_length for p in prompts)


def provenance_problems(response: Mapping[str, Any], *, model_id: str, revision: str) -> List[str]:
    """Every teacher response must carry source model id, revision and artifact hashes."""
    problems: List[str] = []
    if response.get("model_id") != model_id and response.get("source_model_id") != model_id:
        problems.append(f"model_id/source_model_id must be {model_id!r}")
    if response.get("revision") != revision:
        problems.append(f"revision must be the pinned {revision!r}")
    hashes = response.get("artifact_sha256") or response.get("artifact_hashes") or {}
    if not isinstance(hashes, dict) or not hashes:
        problems.append("artifact sha256 manifest missing")
    elif not all(_SHA256_RE.fullmatch(str(v).lower()) for v in hashes.values()):
        problems.append("artifact sha256 values must be 64 hex characters")
    if response.get("provenance") not in (None, "third_party_foundation", "teacher"):
        problems.append("provenance must identify third_party_foundation/teacher origin")
    return problems
