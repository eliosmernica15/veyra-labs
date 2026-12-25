#!/usr/bin/env python3
"""Tests for CI hardening (WP39): typecheck scope, SBOM and license jobs."""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SHA_PINNED = re.compile(r"@[0-9a-f]{40}$")


def _load_workflow(name: str) -> dict:
    return yaml.safe_load((ROOT / ".github/workflows" / name).read_text(encoding="utf-8"))


def _all_uses(node) -> list[str]:
    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "uses" and isinstance(value, str):
                found.append(value)
            else:
                found.extend(_all_uses(value))
    elif isinstance(node, list):
        for item in node:
            found.extend(_all_uses(item))
    return found


def test_pyproject_scopes_exist_and_are_real_paths():
    import tomllib

    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["tool"]["ruff"]["line-length"] == 100
    assert data["tool"]["mypy"]["python_version"] == "3.12"
    files = data["tool"]["mypy"]["files"]
    assert files, "mypy scope must not be empty"
    for entry in files:
        assert (ROOT / entry).exists(), entry
    assert "ml/models/soren.py" in files


def test_soren_ci_has_hardening_jobs():
    workflow = _load_workflow("soren-ci.yml")
    jobs = workflow["jobs"]
    for job in ("typecheck", "sbom", "license-scan"):
        assert job in jobs, job
        steps = jobs[job]["steps"]
        run_text = "\n".join(str(s.get("run", "")) for s in steps)
        assert "ubuntu" in str(jobs[job]["runs-on"])
        assert "gpu" not in run_text.lower()
    typecheck_run = "\n".join(str(s.get("run", "")) for s in jobs["typecheck"]["steps"])
    assert "mypy" in typecheck_run and "pyproject.toml" in typecheck_run
    sbom_run = "\n".join(str(s.get("run", "")) for s in jobs["sbom"]["steps"])
    assert "cyclonedx" in sbom_run.lower() and "requirements.txt" in sbom_run
    license_run = "\n".join(str(s.get("run", "")) for s in jobs["license-scan"]["steps"])
    assert "pip-licenses" in license_run


def test_all_workflow_actions_pinned_and_permissions_minimal():
    for name in ("soren-ci.yml", "hosted-cpu-verify.yml", "security-regression.yml", "publish-images.yml"):
        workflow = _load_workflow(name)
        for uses in _all_uses(workflow):
            assert SHA_PINNED.search(uses), f"{name}: unpinned action {uses}"
            assert "@main" not in uses and "@master" not in uses and "@latest" not in uses
        text = (ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
        assert not re.search(r"(ghp_|hf_|sk-)[A-Za-z0-9]{20,}", text), name
    publish = _load_workflow("publish-images.yml")
    assert publish["permissions"] in ({"contents": "read", "packages": "write"},)


def test_pyproject_triggers_ci():
    workflow = _load_workflow("soren-ci.yml")
    paths = workflow[True]["pull_request"]["paths"] if True in workflow else workflow["on"]["pull_request"]["paths"]
    assert "pyproject.toml" in paths


def test_devcontainer_still_valid_json_without_secrets():
    data = json.loads((ROOT / ".devcontainer/devcontainer.json").read_text(encoding="utf-8"))
    text = json.dumps(data)
    assert not re.search(r"(ghp_|hf_|sk-)[A-Za-z0-9]{20,}", text)
