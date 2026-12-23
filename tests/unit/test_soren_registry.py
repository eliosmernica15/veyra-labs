#!/usr/bin/env python3
"""Soren WP02: release provenance, deployment guard and release aliases."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from ml.registry.registry import ALIASES, ModelRecord, ModelRegistry

REPO = Path(__file__).resolve().parents[2]
MODELS_JSON = REPO / "ml" / "registry" / "data" / "models.json"

TO_RELEASE = ("under_review", "rights_approved", "technically_compatible",
              "download_approved", "downloaded", "loaded", "validated")


def _registry(tmp_path: Path) -> ModelRegistry:
    return ModelRegistry(tmp_path / "models.json", tmp_path / "audit.jsonl",
                         alias_path=tmp_path / "aliases.json",
                         alias_audit_path=tmp_path / "alias_audit.jsonl")


def _seed(reg: ModelRegistry, model_id: str, status: str = "validated") -> ModelRecord:
    return reg.register(ModelRecord(model_id=model_id, name=model_id, status=status))


def _advance_to_validated(reg: ModelRegistry, model_id: str) -> None:
    for status in TO_RELEASE:
        reg.transition(model_id, status, f"test -> {status}")


def _fill_release_provenance(rec: ModelRecord) -> None:
    rec.artifact_manifest_sha256 = "a" * 64
    rec.tokenizer_sha256 = "b" * 64
    rec.source_commit = "0123456789abcdef0123456789abcdef01234567"
    rec.training_run_id = "run-2026-12-001"
    rec.dataset_manifest_sha256 = "c" * 64
    rec.license_evidence = "LICENSE sha256 " + "d" * 64 + "; rights review approved"
    rec.evaluation_report = "reports/soren-eval-2026-12.json"


# ---------------------------------------------------------------------------
# Existing data file: loads read-only and round-trips unchanged
# ---------------------------------------------------------------------------

def test_existing_models_json_loads_read_only(tmp_path):
    before = hashlib.sha256(MODELS_JSON.read_bytes()).hexdigest()
    raw = json.loads(MODELS_JSON.read_text(encoding="utf-8"))

    reg = ModelRegistry(MODELS_JSON, tmp_path / "audit.jsonl",
                        alias_path=tmp_path / "aliases.json")

    expected = {item["model_id"]: item["status"] for item in raw["models"]}
    loaded = {model_id: rec.status for model_id, rec in reg.records.items()}
    assert len(reg.records) == len(raw["models"])
    assert loaded == expected
    # loading must never rewrite the checked-in registry
    assert hashlib.sha256(MODELS_JSON.read_bytes()).hexdigest() == before


def test_existing_models_json_round_trips_through_save(tmp_path):
    copy = tmp_path / "models.json"
    shutil.copyfile(MODELS_JSON, copy)
    original = json.loads(copy.read_text(encoding="utf-8"))

    reg = ModelRegistry(copy, tmp_path / "audit.jsonl", alias_path=tmp_path / "aliases.json")
    reg.save()  # rewrite in place with the extended schema

    reloaded = ModelRegistry(copy, tmp_path / "audit2.jsonl", alias_path=tmp_path / "aliases2.json")
    assert set(reloaded.records) == {item["model_id"] for item in original["models"]}
    for item in original["models"]:
        restored = reloaded.get(item["model_id"]).to_dict()
        for key, value in item.items():
            assert restored[key] == value, f"{item['model_id']}: {key} changed"


def test_new_provenance_fields_default_for_old_records():
    rec = ModelRecord(model_id="legacy", name="Legacy")
    assert rec.family == ""
    assert rec.parameter_count_total == 0
    assert rec.parameter_count_active is None
    assert rec.hub_revision == ""
    assert rec.is_latest is False
    assert rec.is_default is False
    assert rec.frontier_qualified is False


# ---------------------------------------------------------------------------
# Lifecycle discipline
# ---------------------------------------------------------------------------

def test_invalid_status_jump_rejected(tmp_path):
    reg = _registry(tmp_path)
    _seed(reg, "m1", "discovered")

    with pytest.raises(ValueError, match="invalid lifecycle transition"):
        reg.transition("m1", "validated")  # skips six stages

    with pytest.raises(ValueError, match="invalid lifecycle transition"):
        reg.register(ModelRecord(model_id="m1", name="m1", status="deployed"))

    assert reg.get("m1").status == "discovered"


def test_deploy_blocked_without_release_provenance(tmp_path):
    reg = _registry(tmp_path)
    _seed(reg, "soren-1", "discovered")
    _advance_to_validated(reg, "soren-1")

    with pytest.raises(ValueError) as excinfo:
        reg.transition("soren-1", "deployed")

    message = str(excinfo.value)
    for required in ("artifact_manifest_sha256", "tokenizer_sha256", "source_commit",
                     "training_run_id", "dataset_manifest_sha256", "license_evidence",
                     "evaluation_report"):
        assert required in message
    assert reg.get("soren-1").status == "validated"


def test_deploy_blocked_by_placeholder_values(tmp_path):
    reg = _registry(tmp_path)
    rec = _seed(reg, "soren-1", "discovered")
    _advance_to_validated(reg, "soren-1")
    _fill_release_provenance(rec)
    rec.evaluation_report = "TODO"
    rec.source_commit = "unknown"

    with pytest.raises(ValueError, match="evaluation_report"):
        reg.transition("soren-1", "deployed")
    assert reg.get("soren-1").status == "validated"


def test_deploy_allowed_with_full_release_provenance(tmp_path):
    reg = _registry(tmp_path)
    rec = _seed(reg, "soren-1", "discovered")
    rec.family = "soren"
    rec.origin = "veyra-native"
    rec.parameter_count_total = 8_000_000_000
    rec.parameter_count_active = 3_000_000_000
    rec.tokenizer_id = "soren-bpe-v1"
    rec.hub_repo = "veyra-labs/soren-1"
    rec.hub_revision = "main"
    reg.register(rec)  # persist metadata while still discovered
    _advance_to_validated(reg, "soren-1")
    _fill_release_provenance(reg.get("soren-1"))

    deployed = reg.transition("soren-1", "deployed", "release gate passed")

    assert deployed.status == "deployed"
    assert deployed.family == "soren"
    assert deployed.parameter_count_active == 3_000_000_000


def test_registering_already_deployed_record_is_guarded(tmp_path):
    reg = _registry(tmp_path)
    with pytest.raises(ValueError, match="cannot deploy"):
        reg.register(ModelRecord(model_id="direct", name="Direct", status="deployed"))
    assert reg.get("direct") is None


# ---------------------------------------------------------------------------
# Release aliases: independent, atomic, audited, rollback-able
# ---------------------------------------------------------------------------

def test_release_aliases_are_independent(tmp_path):
    reg = _registry(tmp_path)
    _seed(reg, "release-1")
    _seed(reg, "release-2")
    store = reg.aliases

    store.set("latest_release", "release-1")
    store.set("best_release", "release-2")
    assert store.get("latest_release") == "release-1"
    assert store.get("best_release") == "release-2"
    assert store.get("default_release") is None

    store.set("latest_release", "release-2")
    assert store.get("latest_release") == "release-2"
    assert store.get("best_release") == "release-2"  # untouched by the latest update
    store.set("default_release", "release-1")
    assert store.snapshot() == {"latest_release": "release-2",
                                "best_release": "release-2",
                                "default_release": "release-1"}


def test_alias_rollback_restores_previous_value(tmp_path):
    reg = _registry(tmp_path)
    _seed(reg, "release-1")
    _seed(reg, "release-2")
    store = reg.aliases

    store.set("latest_release", "release-1")
    store.set("latest_release", "release-2")
    store.set("best_release", "release-2")

    assert store.rollback("latest_release") == "release-1"
    assert store.get("latest_release") == "release-1"
    assert store.get("best_release") == "release-2"  # other aliases unaffected
    assert store.history_for("latest_release") == []

    with pytest.raises(ValueError, match="no previous value"):
        store.rollback("best_release")
    with pytest.raises(ValueError, match="unknown alias"):
        store.set("newest_release", "release-1")


def test_alias_only_points_to_validated_or_deployed(tmp_path):
    reg = _registry(tmp_path)
    _seed(reg, "candidate", "under_review")
    _seed(reg, "release-1", "validated")

    with pytest.raises(ValueError, match="validated/deployed"):
        reg.aliases.set("latest_release", "candidate")
    with pytest.raises(KeyError):
        reg.aliases.set("latest_release", "does-not-exist")
    assert reg.aliases.get("latest_release") is None

    reg.aliases.set("latest_release", "release-1")
    assert reg.aliases.get("latest_release") == "release-1"


def test_alias_update_is_atomic(tmp_path, monkeypatch):
    reg = _registry(tmp_path)
    _seed(reg, "release-1")
    _seed(reg, "release-2")
    store = reg.aliases
    store.set("latest_release", "release-1")
    alias_file = tmp_path / "aliases.json"
    before = alias_file.read_bytes()

    def crash(src, dst):
        raise OSError("simulated crash during replace")

    monkeypatch.setattr("ml.registry.registry.os.replace", crash)
    with pytest.raises(OSError, match="simulated crash"):
        store.set("latest_release", "release-2")
    monkeypatch.undo()

    # old file intact, no partial write, no stray temp file, in-memory state unchanged
    assert alias_file.read_bytes() == before
    assert store.get("latest_release") == "release-1"
    assert not list(tmp_path.glob("aliases.json.*.tmp"))
    assert json.loads(alias_file.read_text(encoding="utf-8"))["aliases"]["latest_release"] == "release-1"


def test_alias_store_persists_across_instances(tmp_path):
    reg = _registry(tmp_path)
    _seed(reg, "release-1")
    reg.aliases.set("best_release", "release-1")

    reloaded = _registry(tmp_path)
    assert reloaded.aliases.get("best_release") == "release-1"
    assert set(reloaded.aliases.snapshot()) == set(ALIASES)


# ---------------------------------------------------------------------------
# Audit logging
# ---------------------------------------------------------------------------

def test_audit_logs_receive_entries(tmp_path):
    reg = _registry(tmp_path)
    _seed(reg, "m1", "discovered")
    reg.transition("m1", "under_review", "review started")

    lifecycle = [json.loads(line) for line in
                 (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lifecycle[-1]["model_id"] == "m1"
    assert lifecycle[-1]["from"] == "discovered"
    assert lifecycle[-1]["to"] == "under_review"
    assert lifecycle[-1]["reason"] == "review started"

    _seed(reg, "release-1")
    reg.aliases.set("latest_release", "release-1", "first release")

    alias_log = [json.loads(line) for line in
                 (tmp_path / "alias_audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert alias_log[-1]["action"] == "set"
    assert alias_log[-1]["alias"] == "latest_release"
    assert alias_log[-1]["from"] == ""
    assert alias_log[-1]["to"] == "release-1"
    assert alias_log[-1]["reason"] == "first release"
