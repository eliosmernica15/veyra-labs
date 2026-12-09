"""Fail-closed checks for instruction-data provenance claims.

These checks validate an explicit attestation and metadata shape. They cannot
independently verify rights, the source file, or who made the attestation.
Processed pickle files must be trusted before they are opened.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from urllib.parse import urlsplit

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_RESERVED = {"example.com", "example.net", "example.org", "localhost", "invalid", "test"}


def _valid_source(entry: object) -> bool:
    if isinstance(entry, str):
        try:
            entry = json.loads(entry)
        except (ValueError, TypeError):
            return False
    if not isinstance(entry, Mapping):
        return False
    url = entry.get("source_url")
    if not isinstance(url, str):
        return False
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        if parsed.scheme.lower() != "https" or not host or parsed.username or parsed.password:
            return False
        # Reading port also rejects malformed ports and malformed IPv6 literals.
        _ = parsed.port
    except ValueError:
        return False
    host = host.lower().rstrip(".")
    return not any(host == name or host.endswith("." + name) for name in _RESERVED)


def require_reviewed_provenance(train: Mapping, val: Mapping, reviewed_sha256: str | None,
                                *, allow_unverified_smoke: bool = False) -> None:
    """Require matching source hashes and explicit review, except for smoke mode."""
    source_hash = train.get("input_sha256")
    if not isinstance(source_hash, str) or not _SHA256.fullmatch(source_hash):
        raise ValueError("dataset input_sha256 must be a lowercase SHA-256 digest")
    if source_hash != val.get("input_sha256"):
        raise ValueError("Training and validation datasets must come from the same source file")
    if allow_unverified_smoke:
        return
    sources = [train.get("sources"), val.get("sources")]
    if (reviewed_sha256 != source_hash or any(not isinstance(group, list) or not group for group in sources)
            or any(not _valid_source(item) for group in sources for item in group)):
        raise ValueError("dataset rights require explicit source-hash review and non-placeholder provenance; unverified fixtures are smoke-only")
