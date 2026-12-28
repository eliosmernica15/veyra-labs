#!/usr/bin/env python3
"""Static validation of the Soren remote-workspace automation (no network, no Docker).

Guards the GitHub automation added for Soren (WP16): every workflow must parse
as YAML, pin its actions to full commit SHAs, avoid floating refs, declare
minimal permissions and carry no plaintext secrets. The dev container
definition must be valid JSON with the expected Python image, ports and
bootstrap command, and no secrets.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = ROOT / ".github" / "workflows"
DEVCONTAINER = ROOT / ".devcontainer" / "devcontainer.json"

WORKFLOW_FILES = sorted(WORKFLOW_DIR.glob("*.yml")) + sorted(WORKFLOW_DIR.glob("*.yaml"))

# An action ref is only acceptable when it is pinned to a full 40-hex commit SHA.
FLOATING_REF = re.compile(r"@(master|main|latest|HEAD)\b")
PINNED_ACTION_REF = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")

# High-signal token formats. References such as ${{ secrets.GITHUB_TOKEN }} or
# ${{ github.token }} are deliberately not matched: they are not plaintext.
PLAINTEXT_SECRET_PATTERNS = {
    "GitHub fine-grained PAT": re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    "GitHub classic PAT": re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    "Hugging Face token": re.compile(r"hf_[A-Za-z0-9]{20,}"),
    "AWS access key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "OpenAI-style key": re.compile(r"sk-[A-Za-z0-9]{20,}"),
    "Slack token": re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
}

SECRET_EXPRESSION = re.compile(r"secrets\.([A-Za-z0-9_]+)")


def _workflow_ids() -> list[str]:
    return [path.name for path in WORKFLOW_FILES]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_workflow(path: Path) -> dict[str, Any]:
    document = yaml.safe_load(_read(path))
    assert isinstance(document, dict), f"{path.name} did not parse into a mapping"
    return document


def _walk(node: Any) -> Iterator[dict[str, Any]]:
    """Yield every mapping nested anywhere in a parsed YAML/JSON document."""
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item)


def _triggers(document: dict[str, Any]) -> dict[str, Any]:
    # PyYAML resolves the unquoted YAML 1.1 key `on` to the boolean True.
    triggers = document.get("on", document.get(True))
    assert isinstance(triggers, dict), "workflow has no `on:` triggers"
    return triggers


def _action_refs(document: dict[str, Any]) -> list[str]:
    refs = []
    for mapping in _walk(document):
        value = mapping.get("uses")
        if isinstance(value, str):
            refs.append(value)
    return refs


@pytest.fixture(scope="module", params=WORKFLOW_FILES, ids=_workflow_ids())
def workflow(request: pytest.FixtureRequest) -> tuple[Path, dict[str, Any]]:
    path: Path = request.param
    return path, _load_workflow(path)


def test_expected_automation_files_exist() -> None:
    names = {path.name for path in WORKFLOW_FILES}
    assert "soren-ci.yml" in names
    assert "publish-images.yml" in names
    assert DEVCONTAINER.is_file()


def test_workflow_yaml_parses_with_jobs(workflow: tuple[Path, dict[str, Any]]) -> None:
    path, document = workflow
    jobs = document.get("jobs")
    assert isinstance(jobs, dict) and jobs, f"{path.name} has no jobs"


def test_workflow_actions_are_pinned_by_sha(workflow: tuple[Path, dict[str, Any]]) -> None:
    path, document = workflow
    refs = _action_refs(document)
    for ref in refs:
        assert not FLOATING_REF.search(ref), f"{path.name}: floating action ref {ref!r}"
        if ref.startswith("./"):
            continue  # local composite action, nothing to pin
        assert PINNED_ACTION_REF.match(ref), (
            f"{path.name}: action {ref!r} is not pinned to a full 40-hex commit SHA"
        )


def test_workflow_has_no_plaintext_secrets(workflow: tuple[Path, dict[str, Any]]) -> None:
    path, _ = workflow
    text = _read(path)
    for label, pattern in PLAINTEXT_SECRET_PATTERNS.items():
        match = pattern.search(text)
        assert match is None, f"{path.name}: possible plaintext {label}"


def test_workflow_uses_only_the_automatic_github_token(
    workflow: tuple[Path, dict[str, Any]],
) -> None:
    path, _ = workflow
    names = set(SECRET_EXPRESSION.findall(_read(path)))
    # Sanctioned secrets: the automatic GITHUB_TOKEN, plus HF_TOKEN only in the
    # production training/tokenizer-upload workflows (checkpoint/demonstration
    # upload to the owner's private HF repos; the value lives in repo secrets
    # and is never printed or committed).
    hf_upload_workflows = {
        "free-remote-train.yml",
        "gen-teacher-sft.yml",
        "sft-soren.yml",
        "train-tokenizer.yml",
    }
    allowed = {"GITHUB_TOKEN", "HF_TOKEN"} if path.name in hf_upload_workflows else {"GITHUB_TOKEN"}
    assert names <= allowed, f"{path.name}: unexpected secret references {sorted(names)}"


def test_workflow_declares_minimal_permissions(workflow: tuple[Path, dict[str, Any]]) -> None:
    path, document = workflow
    permissions = document.get("permissions")
    assert isinstance(permissions, dict), f"{path.name} has no top-level permissions"
    assert permissions.get("contents") == "read", f"{path.name} must read contents"
    assert "write-all" not in _read(path), f"{path.name} must not use write-all"


def test_soren_ci_is_cpu_only() -> None:
    path = WORKFLOW_DIR / "soren-ci.yml"
    document = _load_workflow(path)
    text = _read(path)
    for job_name, job in document["jobs"].items():
        runner = str(job.get("runs-on", "")).lower()
        assert "gpu" not in runner, f"soren-ci job {job_name} requests a GPU runner"
        assert "nvidia" not in runner, f"soren-ci job {job_name} requests an NVIDIA runner"
    assert "download.pytorch.org/whl/cpu" in text, "soren-ci must install CPU-only torch"
    assert 'OMP_NUM_THREADS: "2"' in text
    assert 'MKL_NUM_THREADS: "2"' in text
    assert "nvidia-smi" not in text


def test_soren_ci_covers_every_soren_suite() -> None:
    text = _read(WORKFLOW_DIR / "soren-ci.yml")
    for target in (
        "tests/unit/test_soren_*.py",
        "tests/integration/test_soren_api.py",
        "tests/unit/test_soren_serving.py",
        "tests/unit/test_soren_studio.py",
        "tests/unit/test_studio_app.py",
        "tests/unit/test_soren_train_smoke.py",
    ):
        assert target in text, f"soren-ci.yml does not run {target}"
    assert "python -m compileall" in text
    assert "ruff check" in text


def test_publish_images_workflow_contract() -> None:
    document = _load_workflow(WORKFLOW_DIR / "publish-images.yml")
    triggers = _triggers(document)
    assert "workflow_dispatch" in triggers
    push = triggers.get("push")
    assert isinstance(push, dict), "publish-images must also run on tag pushes"
    assert "soren-*" in (push.get("tags") or []), "publish-images must trigger on soren-* tags"

    permissions = document["permissions"]
    assert permissions.get("contents") == "read"
    assert permissions.get("packages") == "write"

    text = _read(WORKFLOW_DIR / "publish-images.yml")
    assert "Dockerfile.train" in text
    assert "Dockerfile.serve" in text
    assert "GITHUB_SHA" in text, "images must be tagged by commit SHA"
    assert "ghcr.io" in text


@pytest.mark.parametrize(
    "required",
    ["image", "workspaceFolder", "postCreateCommand", "forwardPorts"],
)
def test_devcontainer_json_is_valid_and_complete(required: str) -> None:
    data = json.loads(_read(DEVCONTAINER))
    assert isinstance(data, dict)
    assert required in data, f"devcontainer.json is missing {required!r}"


def test_devcontainer_contents() -> None:
    text = _read(DEVCONTAINER)
    data = json.loads(text)

    image = str(data["image"])
    assert "python" in image.lower()
    assert "3.12" in image, "dev container must use a Python 3.12 image"

    assert str(data["workspaceFolder"]).startswith("/workspaces/")
    assert sorted(data["forwardPorts"]) == [8000, 8501], "FastAPI (8000) and Streamlit (8501)"

    command = str(data["postCreateCommand"])
    assert "pip install" in command
    assert "-r requirements.txt" in command
    assert "python -m pytest tests/unit/test_soren_model.py -q" in command

    for label, pattern in PLAINTEXT_SECRET_PATTERNS.items():
        assert pattern.search(text) is None, f"devcontainer.json: possible plaintext {label}"
    assert "secrets" not in text.lower(), "devcontainer.json must not reference secrets"
