"""Artifacts / canvas blocks — durable structured outputs (docs, code, HTML)."""
from __future__ import annotations

import re
from dataclasses import dataclass

ARTIFACT_RE = re.compile(
    r"<<<ARTIFACT\s+type=\"([^\"]+)\"\s+title=\"([^\"]*)\">>>\s*(.*?)\s*<<<END_ARTIFACT>>>",
    re.DOTALL,
)


@dataclass(frozen=True)
class Artifact:
    artifact_type: str  # markdown | code | html | json
    title: str
    content: str


def parse_artifacts(text: str) -> list[Artifact]:
    return [
        Artifact(
            artifact_type=match.group(1).strip(),
            title=match.group(2).strip(),
            content=match.group(3).strip(),
        )
        for match in ARTIFACT_RE.finditer(text)
    ]


def format_artifact(artifact_type: str, title: str, content: str) -> str:
    return (
        f'<<<ARTIFACT type="{artifact_type}" title="{title}">>>\n'
        f"{content}\n"
        "<<<END_ARTIFACT>>>"
    )


def strip_artifacts(text: str) -> str:
    return ARTIFACT_RE.sub("", text).strip()
