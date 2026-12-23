#!/usr/bin/env python3
"""Consistency checks for the Soren documentation set.

Light-touch checks only:

- every repository path referenced in ``docs/soren/*.md`` as a backticked
  ``ml/...``, ``services/...``, ``apps/...``, ``scripts/...``, ``tests/...``,
  ``configs/...`` or ``docs/...`` path exists on disk;
- every ``docs/soren`` markdown file has a non-empty title;
- the root README mentions Soren and the exact Soren-125M parameter count.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs" / "soren"
README = REPO_ROOT / "README.md"

PATH_PREFIXES = ("ml/", "services/", "apps/", "scripts/", "tests/", "configs/", "docs/")
BACKTICKED = re.compile(r"`([^`\n]+)`")


def _soren_docs() -> list[Path]:
    return sorted(DOCS_DIR.glob("*.md"))


def _referenced_paths(text: str) -> set[str]:
    """Backticked path-like references, tolerant of prose and symbol notation."""
    paths: set[str] = set()
    for match in BACKTICKED.finditer(text):
        candidate = match.group(1).strip()
        # `path.py::symbol` names a symbol in a file, not a second file.
        candidate = candidate.split("::", 1)[0].strip()
        if not candidate.startswith(PATH_PREFIXES):
            continue
        # Placeholders, globs and brace expansions are prose, not concrete paths.
        if any(char in candidate for char in "<>{}*"):
            continue
        last_segment = candidate.rsplit("/", 1)[-1]
        looks_like_file = "." in last_segment
        looks_like_dir = candidate.endswith("/") or (REPO_ROOT / candidate).is_dir()
        if not (looks_like_file or looks_like_dir):
            continue
        paths.add(candidate)
    return paths


def test_docs_soren_has_markdown_files() -> None:
    assert _soren_docs(), "docs/soren contains no markdown files"


def test_every_soren_doc_has_a_title() -> None:
    for doc in _soren_docs():
        lines = [line.strip() for line in doc.read_text(encoding="utf-8").splitlines()]
        first = next((line for line in lines if line), "")
        assert first.startswith("# ") and first[2:].strip(), f"{doc.name} has no markdown title"


def test_referenced_repository_paths_exist() -> None:
    missing = []
    for doc in _soren_docs():
        for path in sorted(_referenced_paths(doc.read_text(encoding="utf-8"))):
            if not (REPO_ROOT / path).exists():
                missing.append(f"{doc.name}: {path}")
    assert not missing, "docs/soren references missing paths:\n" + "\n".join(missing)


def test_readme_covers_soren() -> None:
    text = README.read_text(encoding="utf-8")
    assert "Soren" in text, "README does not mention Soren"
    assert "124,278,528" in text, "README does not state the verified Soren-125M parameter count"
