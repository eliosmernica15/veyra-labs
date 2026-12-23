#!/usr/bin/env python3
"""Soren WP11: model routing policies, specialist foundations and decisions."""
from __future__ import annotations

import json

import pytest

from ml.model_router.router import (
    INTENT_CATEGORIES,
    INTENT_POLICIES,
    LONG_CONTEXT_TOKENS,
    ModelRouter,
    RouteDecision,
    classify_route_category,
    register_native_soren,
)
from ml.model_router.selection import BENCHMARKS, artifact_manifest_sha256, hardware_fingerprint
from ml.registry.registry import ModelRecord, ModelRegistry
from services.api.model_service import DeterministicTestBackend, ModelBackend

HW = {"ram_bytes": 8_000_000_000, "cpu_logical_threads": 2, "disk_free_bytes": 10_000_000_000,
      "gpu": {"available": False, "name": None, "vram_bytes": None},
      "torch": {"version": "test", "cuda_available": False}}

REVISION = "a" * 40
WEIGHTS = "b" * 64
TOKENIZER = "c" * 64
SETTINGS = "e" * 64
LICENSE = "LICENSE sha256 " + "d" * 64 + "; rights review approved"
MANIFEST = {"model.safetensors": WEIGHTS, "tokenizer.json": TOKENIZER}


class FakeBackend:
    """In-memory backend with pinned identity; never loads weights."""

    def __init__(self, model_id, *, loaded=False, remote=False, manifest=None,
                 revision=REVISION):
        self.source_model_id = model_id
        self.revision = revision
        self.artifact_hashes = dict(manifest or MANIFEST)
        self.loaded = loaded
        self.is_remote = remote
        self.load_calls = 0
        self.unload_calls = 0
        self.prompts = []

    def inspect_artifacts(self):
        return dict(self.artifact_hashes)

    def load(self):
        self.load_calls += 1
        self.loaded = True

    def unload(self):
        self.unload_calls += 1
        self.loaded = False

    def generate(self, text, **kwargs):
        self.prompts.append(text)
        return {"output": f"fake output from {self.source_model_id}",
                "provenance": "third_party_foundation"}


def make_registry(tmp_path):
    return ModelRegistry(tmp_path / "models.json", tmp_path / "audit.jsonl",
                         alias_path=tmp_path / "aliases.json",
                         alias_audit_path=tmp_path / "alias_audit.jsonl")


def make_record(model_id, *, origin="third-party", status="validated",
                capabilities=("general",), license_evidence=LICENSE,
                revision=REVISION, weights=WEIGHTS, tokenizer=TOKENIZER,
                manifest=None, context_length=8192, benchmark_intent="general",
                score=0.8, settings=SETTINGS, hardware=HW, hardware_approved=True):
    manifest = dict(manifest if manifest is not None else MANIFEST)
    digest = artifact_manifest_sha256(manifest)
    record = ModelRecord(
        model_id=model_id, name=model_id, origin=origin, status=status,
        revision=revision, sha256=weights, tokenizer_sha256=tokenizer,
        artifact_manifest_sha256=digest, license_evidence=license_evidence,
        context_length=context_length, capabilities=list(capabilities))
    evidence = {"hardware_approved": hardware_approved,
                "hardware_fingerprint": hardware_fingerprint(hardware) if hardware else "",
                "artifact_manifest_sha256": digest,
                "capabilities": {}}
    if benchmark_intent:
        evidence["capabilities"][benchmark_intent] = {
            "benchmark": BENCHMARKS[benchmark_intent], "score": score, "sample_size": 10,
            "artifact_sha256": weights, "artifact_manifest_sha256": digest,
            "revision": revision, "settings_sha256": settings}
    record.evaluation_results = evidence
    return record


def make_router(registry, backends=None, **kwargs):
    return ModelRouter(registry=registry, hardware=HW,
                       foundation_backends=backends or {}, **kwargs)


def rejection(decision, model_id):
    return next((item.reason for item in decision.rejected if item.model_id == model_id), None)


# ---------------------------------------------------------------------------
# Policy mapping
# ---------------------------------------------------------------------------

def test_intent_categories_have_explicit_policies():
    assert set(INTENT_POLICIES) == set(INTENT_CATEGORIES)
    assert classify_route_category("What is 2+2?") == "math"
    assert classify_route_category("how much is 5 * 3") == "math"
    assert classify_route_category("Write Python code") == "coding"
    assert classify_route_category("describe this image") == "vision"
    assert classify_route_category("Research evidence about attention") == "retrieval"
    assert classify_route_category("call the tool with the weather api") == "tools"
    assert classify_route_category("hello") == "general"
    assert classify_route_category("hello", context_tokens=LONG_CONTEXT_TOKENS) == "long_context"


# ---------------------------------------------------------------------------
# Registry gates: unvalidated / unlicensed / identity mismatch
# ---------------------------------------------------------------------------

def test_unvalidated_backend_rejected(tmp_path):
    registry = make_registry(tmp_path)
    registry.register(make_record("fake/downloaded", status="downloaded"))
    router = make_router(registry, {"fake/downloaded": FakeBackend("fake/downloaded")})

    decision = router.route("hello")

    assert decision.selected_backend is None
    assert decision.origin == "none" and decision.fallback_primary is None
    assert "not validated or deployed" in (rejection(decision, "fake/downloaded") or "")


def test_unlicensed_backend_rejected(tmp_path):
    registry = make_registry(tmp_path)
    registry.register(make_record("fake/unlicensed", license_evidence=""))
    router = make_router(registry, {"fake/unlicensed": FakeBackend("fake/unlicensed")})

    decision = router.route("hello")

    assert decision.selected_backend is None
    assert "license evidence" in (rejection(decision, "fake/unlicensed") or "")


def test_tokenizer_and_manifest_mismatch_rejected(tmp_path):
    registry = make_registry(tmp_path)
    record = make_record("fake/identity")
    registry.register(record)
    backend = FakeBackend("fake/identity")
    router = make_router(registry, {"fake/identity": backend})

    backend.artifact_hashes["model.safetensors"] = "0" * 64
    decision = router.route("hello")
    assert decision.selected_backend is None
    assert "artifact manifest hash" in (rejection(decision, "fake/identity") or "")

    backend.artifact_hashes["model.safetensors"] = WEIGHTS
    record.tokenizer_sha256 = "f" * 64   # registry tokenizer differs from the backend manifest
    decision = router.route("hello")
    assert decision.selected_backend is None
    assert "tokenizer hash" in (rejection(decision, "fake/identity") or "")


def test_backend_model_id_mismatch_rejected(tmp_path):
    registry = make_registry(tmp_path)
    registry.register(make_record("fake/identity"))
    router = make_router(registry, {"fake/identity": FakeBackend("fake/other")})

    decision = router.route("hello")

    assert decision.selected_backend is None
    assert "model id" in (rejection(decision, "fake/identity") or "")


# ---------------------------------------------------------------------------
# Intent -> policy selection with several eligible backends
# ---------------------------------------------------------------------------

def test_general_policy_prefers_native_soren(tmp_path):
    registry = make_registry(tmp_path)
    registry.register(make_record("soren-general", origin="veyra-native"))
    registry.register(make_record("fake/general", score=0.95))
    router = make_router(registry, {"fake/general": FakeBackend("fake/general")})
    router.register_backend("soren-general", FakeBackend("soren-general"), origin="native_soren")

    decision = router.route("hello")

    assert decision.selected_backend == "soren-general"
    assert decision.origin == "native_soren"
    assert decision.provenance == "soren-native (own weights)"
    assert "fake/general" in decision.diagnostics["eligible"]


def test_coding_policy_prefers_measured_specialist(tmp_path):
    registry = make_registry(tmp_path)
    registry.register(make_record("soren-coding", origin="veyra-native", capabilities=("coding",)))
    registry.register(make_record("fake/coding-specialist", capabilities=("coding",),
                                  benchmark_intent="coding", score=0.8))
    router = make_router(registry, {"fake/coding-specialist": FakeBackend("fake/coding-specialist")})
    router.register_backend("soren-coding", FakeBackend("soren-coding"), origin="native_soren")

    decision = router.route("Write Python code to sort a list")

    assert decision.category == "coding"
    assert decision.selected_backend == "fake/coding-specialist"
    assert decision.origin == "routed_specialist"
    assert "third-party foundation" in decision.provenance
    assert "soren-native" not in decision.provenance
    assert decision.benchmark_evidence[0]["benchmark"] == BENCHMARKS["coding"]
    assert decision.benchmark_evidence[0]["score"] == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# Remote privacy consent
# ---------------------------------------------------------------------------

def test_remote_route_requires_explicit_consent(tmp_path):
    registry = make_registry(tmp_path)
    registry.register(make_record("fake/remote"))
    router = make_router(registry, {"fake/remote": FakeBackend("fake/remote", remote=True)})

    refused = router.route("hello")
    assert refused.selected_backend is None
    assert refused.is_remote is False
    assert refused.privacy_consent_required is True
    assert "privacy consent" in (rejection(refused, "fake/remote") or "")

    allowed = router.route("hello", privacy_consent=True)
    assert allowed.selected_backend == "fake/remote"
    assert allowed.is_remote is True
    assert allowed.privacy_consent_required is True  # remote routes always need consent
    assert allowed.diagnostics["privacy_consent"] is True
    assert "privacy consent recorded" in allowed.provenance


def test_remote_without_consent_downgrades_to_local(tmp_path):
    registry = make_registry(tmp_path)
    registry.register(make_record("fake/local", score=0.7))
    registry.register(make_record("fake/remote", score=0.9))
    router = make_router(registry, {"fake/local": FakeBackend("fake/local"),
                                    "fake/remote": FakeBackend("fake/remote", remote=True)})

    decision = router.route("hello")

    assert decision.selected_backend == "fake/local"
    assert decision.is_remote is False
    assert decision.privacy_consent_required is True
    assert any("routed locally instead" in reason for reason in decision.reasons)
    assert router.route("hello", privacy_consent=True).selected_backend == "fake/remote"


# ---------------------------------------------------------------------------
# Explainability and honest fallbacks
# ---------------------------------------------------------------------------

def test_decision_reasons_do_not_invent_assets(tmp_path):
    registry = make_registry(tmp_path)
    router = make_router(registry)

    decision = router.route("hello")

    assert isinstance(decision, RouteDecision)
    assert decision.selected_backend is None
    assert decision.fallback_primary is None
    assert decision.origin == "none" and decision.provenance == "none"
    assert decision.reasons and decision.benchmark_evidence == []
    assert "no asset is invented" in " ".join(decision.reasons)
    payload = decision.to_dict()
    assert payload["selected_backend"] is None and payload["rejected"] == []
    json.dumps(payload)  # the decision is a plain serializable structure


def test_decision_reports_benchmark_evidence_and_rejections(tmp_path):
    registry = make_registry(tmp_path)
    registry.register(make_record("fake/good"))
    registry.register(make_record("fake/bad", license_evidence="unknown"))
    router = make_router(registry, {"fake/good": FakeBackend("fake/good"),
                                    "fake/bad": FakeBackend("fake/bad")})

    decision = router.route("hello")

    assert decision.selected_backend == "fake/good"
    assert decision.benchmark_evidence[0]["model_id"] == "fake/good"
    assert any(item.model_id == "fake/bad" and "license" in item.reason
               for item in decision.rejected)
    assert any("selected fake/good" in reason for reason in decision.reasons)


# ---------------------------------------------------------------------------
# Lazy load/unload
# ---------------------------------------------------------------------------

def test_lazy_unload_called_when_switching(tmp_path):
    registry = make_registry(tmp_path)
    registry.register(make_record("fake/general", benchmark_intent="general"))
    registry.register(make_record("fake/coding", capabilities=("coding",),
                                  benchmark_intent="coding"))
    general = FakeBackend("fake/general")
    coding = FakeBackend("fake/coding")
    router = make_router(registry, {"fake/general": general, "fake/coding": coding})

    first = router.route("hello", load=True)
    assert first.selected_backend == "fake/general"
    assert general.load_calls == 1 and general.loaded is True

    second = router.route("Write Python code to sort a list", load=True)
    assert second.selected_backend == "fake/coding"
    assert coding.load_calls == 1 and coding.loaded is True
    assert general.unload_calls == 1 and general.loaded is False


# ---------------------------------------------------------------------------
# Native Soren adapter registration
# ---------------------------------------------------------------------------

def native_record(model_id="soren-125m-v0.1", *, status="validated", origin="veyra-native"):
    manifest = {"weights": WEIGHTS, "tokenizer": TOKENIZER}
    digest = artifact_manifest_sha256(manifest)
    return ModelRecord(
        model_id=model_id, name="Soren", origin=origin, status=status,
        revision=REVISION, sha256=WEIGHTS, tokenizer_sha256=TOKENIZER,
        artifact_manifest_sha256=digest, license_evidence=LICENSE,
        context_length=8192, capabilities=["general"],
        evaluation_results={"hardware_approved": True,
                            "hardware_fingerprint": hardware_fingerprint(HW),
                            "artifact_manifest_sha256": digest})


def test_register_native_soren_binds_serving_protocol(tmp_path):
    registry = make_registry(tmp_path)
    record = native_record()
    registry.register(record)
    router = ModelRouter(registry=registry, hardware=HW)
    backend = DeterministicTestBackend.for_record(record)
    assert isinstance(backend, ModelBackend)  # the adapter implements the API protocol

    release_id = register_native_soren(router, registry, lambda rec: backend,
                                       release_id=record.model_id)

    assert release_id == record.model_id
    decision = router.route("hello", load=True)
    assert decision.selected_backend == record.model_id
    assert decision.origin == "native_soren"
    assert decision.provenance == "soren-native (own weights)"
    assert backend.loaded is True


def test_register_native_soren_resolves_registry_alias(tmp_path):
    registry = make_registry(tmp_path)
    record = native_record()
    registry.register(record)
    registry.aliases.set("default_release", record.model_id, "test release")
    router = ModelRouter(registry=registry, hardware=HW)

    release_id = register_native_soren(
        router, registry, lambda rec: DeterministicTestBackend.for_record(rec))

    assert release_id == record.model_id


def test_register_native_soren_refuses_non_native_or_unreleased_records(tmp_path):
    registry = make_registry(tmp_path)
    registry.register(make_record("fake/third-party"))
    registry.register(native_record("soren-downloaded", status="downloaded"))
    router = ModelRouter(registry=registry, hardware=HW)
    factory = lambda rec: DeterministicTestBackend.for_record(rec)

    with pytest.raises(KeyError):
        register_native_soren(router, registry, factory, release_id="missing")
    with pytest.raises(ValueError, match="veyra-native"):
        register_native_soren(router, registry, factory, release_id="fake/third-party")
    with pytest.raises(PermissionError, match="validated/deployed"):
        register_native_soren(router, registry, factory, release_id="soren-downloaded")
    with pytest.raises(ValueError, match="unset"):
        register_native_soren(router, registry, factory)


def test_register_native_soren_checks_backend_identity_and_protocol(tmp_path):
    registry = make_registry(tmp_path)
    record = native_record()
    other = native_record("soren-other")
    registry.register(record)

    router = ModelRouter(registry=registry, hardware=HW)
    with pytest.raises(TypeError, match="serving protocol"):
        register_native_soren(router, registry, lambda rec: object(),
                              release_id=record.model_id)

    mismatched = DeterministicTestBackend.for_record(other)
    with pytest.raises(ValueError, match="model_id"):
        register_native_soren(router, registry, lambda rec: mismatched,
                              release_id=record.model_id)
