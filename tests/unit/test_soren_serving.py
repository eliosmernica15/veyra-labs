#!/usr/bin/env python3
"""Soren WP13 serving-layer tests.

Covers the canonical backend contract, the native checkpoint backend (real
tiny Veyra-007 checkpoint on CPU), third-party foundation provenance, and the
runtime's release gates. No network, no random weights, no FastAPI imports in
``ml/serving``.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from ml.model_router.router import RouteDecision
from ml.models.loader import save_safetensors_checkpoint
from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
from ml.registry.registry import ModelRecord, ModelRegistry
from ml.serving.backends import (
    BackendHealth,
    BackendNotLoadedError,
    GenerationChunk,
    GenerationResult,
    ModelBackend,
    ModelMetadata,
    manifest_sha256,
    metadata_from_record,
)
from ml.serving.hf_foundation import (
    FoundationProvenance,
    HuggingFaceFoundationBackend,
)
from ml.serving.native_veyra import CheckpointMismatchError, NativeVeyraBackend
from ml.serving.soren_runtime import ReleaseRefusedError, SorenRuntime
from ml.tokenizer.artifacts import sha256_file

RELEASE_ID = "soren-125m-v0.1-test"
REVISION = "a" * 40
LICENSE_EVIDENCE = "LICENSE sha256 " + "d" * 64

VOCAB = (
    "<unk>",
    "</s>",
    "<pad>",
    "hello",
    "world",
    "the",
    "quick",
    "brown",
    "fox",
    "jumps",
)


# ---------------------------------------------------------------------------
# Tiny real checkpoint helpers
# ---------------------------------------------------------------------------


def _write_tokenizer(path: Path, *, extra: tuple[str, ...] = ()) -> Tokenizer:
    tokens = VOCAB + tuple(extra)
    tokenizer = Tokenizer(
        models.WordLevel(
            vocab={token: index for index, token in enumerate(tokens)},
            unk_token="<unk>",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path))
    return tokenizer


def _tiny_config(vocab_size: int) -> Veyra007Config:
    return Veyra007Config(
        architecture_version="veyra-007",
        vocab_size=vocab_size,
        context_length=24,
        embed_dim=32,
        num_layers=1,
        num_heads=4,
        num_kv_heads=2,
        intermediate_dim=64,
        qk_norm=True,
        tie_word_embeddings=True,
        mtp_num_heads=0,
    )


@pytest.fixture()
def tiny_checkpoint(tmp_path: Path) -> dict:
    tokenizer_path = tmp_path / "tokenizer.json"
    _write_tokenizer(tokenizer_path)
    config = _tiny_config(len(VOCAB))
    torch.manual_seed(0)
    model = Veyra007ForCausalLM(config).eval()
    checkpoint = tmp_path / "checkpoint"
    save_safetensors_checkpoint(
        checkpoint,
        model,
        {
            "architecture_version": config.architecture_version,
            "config": config.to_dict(),
            "vocab_size": config.vocab_size,
            "model_id": RELEASE_ID,
            "revision": REVISION,
            "license": "Apache-2.0",
            "step": 1,
            "tokenizer_sha256": sha256_file(tokenizer_path),
        },
    )
    return {
        "checkpoint": checkpoint,
        "tokenizer": tokenizer_path,
        "config": config,
        "model": model,
    }


def _release_record(fixture: dict, **overrides) -> ModelRecord:
    metadata = json.loads(
        (fixture["checkpoint"] / "metadata.json").read_text(encoding="utf-8")
    )
    manifest = {
        "weights": metadata["weights_sha256"],
        "tokenizer": metadata["tokenizer_sha256"],
    }
    values = dict(
        model_id=RELEASE_ID,
        name="Soren Tiny",
        origin="veyra-native",
        status="validated",
        revision=REVISION,
        architecture="Veyra-007",
        architecture_version="veyra-007",
        parameter_count=sum(p.numel() for p in fixture["model"].parameters()),
        context_length=fixture["config"].context_length,
        license="Apache-2.0",
        license_evidence=LICENSE_EVIDENCE,
        sha256=manifest["weights"],
        tokenizer_sha256=manifest["tokenizer"],
        artifact_manifest_sha256=manifest_sha256(manifest),
        local_path=str(fixture["checkpoint"]),
        tokenizer=str(fixture["tokenizer"]),
    )
    values.update(overrides)
    return ModelRecord(**values)


# ---------------------------------------------------------------------------
# Native checkpoint backend
# ---------------------------------------------------------------------------


def test_native_backend_loads_checkpoint_and_streams(tiny_checkpoint: dict) -> None:
    record = _release_record(tiny_checkpoint)
    backend = NativeVeyraBackend(
        tiny_checkpoint["checkpoint"],
        record=record,
        tokenizer_path=tiny_checkpoint["tokenizer"],
    )
    assert isinstance(backend, ModelBackend)
    assert backend.loaded is False
    assert backend.ready() is False
    assert backend.health().loaded is False

    metadata = backend.load()
    assert backend.loaded is True
    assert backend.ready() is True
    assert backend.health().ready is True
    assert isinstance(metadata, ModelMetadata)
    assert metadata.model_id == RELEASE_ID
    assert metadata.architecture == "veyra-007"
    assert metadata.context_length == tiny_checkpoint["config"].context_length
    assert metadata.parameter_count == sum(
        p.numel() for p in tiny_checkpoint["model"].parameters()
    )
    assert metadata.is_local is True
    assert metadata.license == "Apache-2.0"
    assert metadata.artifact_manifest["tokenizer"] == record.tokenizer_sha256
    assert metadata.artifact_manifest["weights"] == record.sha256
    assert metadata.artifact_manifest_sha256() == record.artifact_manifest_sha256

    chunks = list(backend.generate_stream("hello world", max_tokens=4, temperature=0.0))
    assert len(chunks) > 1
    assert all(isinstance(chunk, GenerationChunk) for chunk in chunks)
    assert chunks[-1].finish_reason in {"stop", "length"}
    assert chunks[-1].token_count == 0
    assert sum(chunk.token_count for chunk in chunks) >= 1

    result = backend.generate("hello world", max_tokens=2, temperature=0.0)
    assert isinstance(result, GenerationResult)
    assert result.prompt_tokens == 2
    assert result.completion_tokens >= 1
    assert result.finish_reason in {"stop", "length"}

    backend.unload()
    assert backend.loaded is False
    with pytest.raises(BackendNotLoadedError):
        backend.generate("hello", max_tokens=1)


def test_native_backend_loads_without_registry_record(tiny_checkpoint: dict) -> None:
    backend = NativeVeyraBackend(
        tiny_checkpoint["checkpoint"],
        tokenizer_path=tiny_checkpoint["tokenizer"],
        release_id="soren-tiny-local",
    )
    metadata = backend.load()
    assert metadata.model_id == "soren-tiny-local"
    assert metadata.artifact_manifest_sha256() is not None


@pytest.mark.parametrize(
    "override, message",
    [
        ({"sha256": "0" * 64}, "weights"),
        ({"tokenizer_sha256": "0" * 64}, "tokenizer"),
        ({"artifact_manifest_sha256": "0" * 64}, "artifact manifest"),
        ({"parameter_count": 123}, "parameter"),
        ({"context_length": 999}, "context"),
        ({"revision": "b" * 40}, "revision"),
    ],
)
def test_native_backend_refuses_record_mismatch(
    tiny_checkpoint: dict, override: dict, message: str
) -> None:
    record = _release_record(tiny_checkpoint, **override)
    backend = NativeVeyraBackend(
        tiny_checkpoint["checkpoint"], record=record, tokenizer_path=tiny_checkpoint["tokenizer"]
    )
    with pytest.raises(CheckpointMismatchError, match=message):
        backend.load()
    assert backend.loaded is False


def test_native_backend_refuses_swapped_tokenizer(
    tiny_checkpoint: dict, tmp_path: Path
) -> None:
    other = tmp_path / "other-tokenizer.json"
    _write_tokenizer(other, extra=("different",))
    record = _release_record(tiny_checkpoint)
    with pytest.raises(CheckpointMismatchError, match="tokenizer"):
        NativeVeyraBackend(
            tiny_checkpoint["checkpoint"], record=record, tokenizer_path=other
        )


def test_native_backend_never_falls_back_to_random_weights(tmp_path: Path) -> None:
    tokenizer_path = tmp_path / "tokenizer.json"
    _write_tokenizer(tokenizer_path)
    empty = tmp_path / "empty-checkpoint"
    empty.mkdir()
    backend = NativeVeyraBackend(empty, tokenizer_path=tokenizer_path)
    with pytest.raises(FileNotFoundError):
        backend.load()
    assert backend.loaded is False


# ---------------------------------------------------------------------------
# Third-party foundation backend
# ---------------------------------------------------------------------------


def test_hf_foundation_backend_provenance(tmp_path: Path) -> None:
    metadata = ModelMetadata(
        model_id="third-party/demo",
        display_name="Demo Foundation",
        source="acme/demo",
        revision=REVISION,
        context_length=4096,
        parameter_count=1_000,
        license="Apache-2.0",
        is_local=False,
    )
    backend = HuggingFaceFoundationBackend(
        str(tmp_path), metadata=metadata, revision=REVISION, source_model_id="acme/demo"
    )
    assert backend.origin == "third_party_foundation"
    assert backend.is_local is True
    assert backend.is_remote is False
    assert backend.metadata.is_local is True
    assert backend.loaded is False
    assert backend.health().loaded is False

    provenance = backend.provenance
    assert isinstance(provenance, FoundationProvenance)
    assert provenance.source_model_id == "acme/demo"
    assert provenance.revision == REVISION
    assert provenance.origin == "third_party_foundation"
    assert provenance.is_local is True
    assert provenance.artifact_hashes == {}

    backend._hf.artifact_hashes = {"model.safetensors": "c" * 64}
    assert backend.provenance.artifact_hashes == {"model.safetensors": "c" * 64}
    assert backend.artifact_hashes == {"model.safetensors": "c" * 64}
    assert json.loads(json.dumps(backend.provenance.to_dict()))["origin"] == "third_party_foundation"

    with pytest.raises(BackendNotLoadedError):
        backend.count_tokens("hello")

    remote = HuggingFaceFoundationBackend(
        "acme/demo", revision=REVISION, source_model_id="acme/demo"
    )
    assert remote.is_local is False
    assert remote.is_remote is True
    assert remote.metadata.is_local is False


# ---------------------------------------------------------------------------
# Soren runtime: release gates, alias selection, provenance
# ---------------------------------------------------------------------------


class EchoBackend:
    """Minimal protocol backend used to test runtime selection without weights."""

    def __init__(self, record: ModelRecord) -> None:
        self._metadata = metadata_from_record(record)
        self._loaded = False

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self) -> ModelMetadata:
        self._loaded = True
        return self._metadata

    def unload(self) -> None:
        self._loaded = False

    def health(self) -> BackendHealth:
        return BackendHealth(
            status="ok" if self._loaded else "not_loaded",
            model_id=self._metadata.model_id,
            loaded=self._loaded,
            ready=self._loaded,
        )

    def ready(self) -> bool:
        return self._loaded

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate(
        self, prompt: str, *, max_tokens: int, temperature: float = 1.0,
        top_p: float = 1.0, top_k: int | None = None, stop=()
    ) -> GenerationResult:
        return GenerationResult(
            text="echo", finish_reason="stop", prompt_tokens=1, completion_tokens=1
        )

    def generate_stream(
        self, prompt: str, *, max_tokens: int, temperature: float = 1.0,
        top_p: float = 1.0, top_k: int | None = None, stop=()
    ):
        yield GenerationChunk(text="echo", finish_reason="stop", token_count=1)


def _registry(tmp_path: Path) -> ModelRegistry:
    return ModelRegistry(
        tmp_path / "models.json",
        tmp_path / "transitions.jsonl",
        alias_path=tmp_path / "aliases.json",
        alias_audit_path=tmp_path / "aliases_transitions.jsonl",
    )


def _release_record_light(
    model_id: str = "soren-125m-v0.1",
    *,
    status: str = "validated",
    license: str = "Apache-2.0",
    license_evidence: str = LICENSE_EVIDENCE,
) -> ModelRecord:
    return ModelRecord(
        model_id=model_id,
        name="Soren",
        origin="veyra-native",
        family="soren",
        status=status,
        revision=REVISION,
        context_length=1024,
        capabilities=["general"],
        license=license,
        license_evidence=license_evidence,
    )


def test_runtime_refuses_unvalidated_release(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    registry.register(_release_record_light("soren/pending", status="under_review"))
    runtime = SorenRuntime(registry, backend_factory=EchoBackend)

    with pytest.raises(ReleaseRefusedError, match="not validated"):
        runtime.resolve_release("soren/pending")
    with pytest.raises(ReleaseRefusedError, match="not validated"):
        runtime.backend_for("soren/pending")
    with pytest.raises(ReleaseRefusedError, match="unknown release"):
        runtime.resolve_release("soren/missing")
    entry = next(e for e in runtime.catalog() if e.model_id == "soren/pending")
    assert entry.refusal is not None
    assert entry.selectable is False


def test_runtime_refuses_unlicensed_release(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    registry.register(
        _release_record_light("soren/unlicensed", license="", license_evidence="")
    )
    runtime = SorenRuntime(registry, backend_factory=EchoBackend)

    with pytest.raises(ReleaseRefusedError, match="license"):
        runtime.resolve_release("soren/unlicensed")


def test_runtime_selects_validated_release_via_alias(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    record = registry.register(_release_record_light())
    registry.aliases.set("default_release", record.model_id, "test release")
    runtime = SorenRuntime(registry, backend_factory=EchoBackend)

    backend = runtime.backend_for(load=True)
    assert backend.metadata.model_id == record.model_id
    assert backend.loaded is True
    assert runtime.backend_for(load=False) is backend

    entry = next(e for e in runtime.catalog() if e.model_id == record.model_id)
    assert entry.refusal is None
    assert entry.selectable is True
    assert "default_release" in entry.aliases
    assert runtime.resolve_release(record.model_id).model_id == record.model_id
    assert runtime.resolve_release(alias="default_release").model_id == record.model_id


def test_runtime_refuses_unset_alias(tmp_path: Path) -> None:
    runtime = SorenRuntime(_registry(tmp_path), backend_factory=EchoBackend)
    with pytest.raises(ReleaseRefusedError, match="unset"):
        runtime.resolve_release()


def test_runtime_records_route_provenance(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    record = registry.register(_release_record_light())
    record.evaluation_results = {"teacher_provenance": ["teacher:acme/base@" + REVISION]}
    runtime = SorenRuntime(registry, backend_factory=EchoBackend)

    decision = RouteDecision(
        intent="general",
        category="general",
        policy="general",
        selected_backend=record.model_id,
        origin="native_soren",
        provenance="soren-native (own weights)",
        is_remote=False,
        privacy_consent_required=False,
    )
    provenance = runtime.provenance_for(decision)
    assert provenance.route == "native"
    assert provenance.origin == "native_soren"
    assert provenance.model_id == record.model_id
    assert provenance.lineage == (
        "origin:veyra-native",
        "family:soren",
        "teacher:acme/base@" + REVISION,
    )
    assert runtime.route_log[-1]["route"] == "native"

    specialist = RouteDecision(
        intent="general",
        category="general",
        policy="general",
        selected_backend="third-party/specialist",
        origin="routed_specialist",
        provenance="routed-specialist",
        is_remote=True,
        privacy_consent_required=True,
    )
    routed = runtime.provenance_for(specialist)
    assert routed.route == "routed_specialist"
    assert routed.is_remote is True
    assert routed.lineage == ()


# ---------------------------------------------------------------------------
# Layering: ml/serving must never pull in FastAPI or services.api
# ---------------------------------------------------------------------------


def test_ml_serving_modules_do_not_import_fastapi() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys\n"
        "import ml.serving.backends, ml.serving.native_veyra\n"
        "import ml.serving.hf_foundation, ml.serving.soren_runtime\n"
        "bad = sorted(n for n in sys.modules if n == 'fastapi' or n.startswith('fastapi.')\n"
        "             or n == 'services.api' or n.startswith('services.api.'))\n"
        "assert not bad, bad\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
