"""Offline foundation integration contract tests; all backends here are fakes."""
import hashlib
import types

import pytest

from ml.foundation.hf_loader import FoundationUnavailable, HuggingFaceBackend
from ml.model_router.router import ModelRouter, classify_intent
from ml.model_router.selection import BENCHMARKS, artifact_manifest_sha256, hardware_fingerprint, select_measured_backend
from ml.registry.registry import ModelRecord, ModelRegistry


HW = {"ram_bytes": 8_000_000_000, "cpu_logical_threads": 2, "disk_free_bytes": 10_000_000_000,
      "gpu": {"available": False, "name": None, "vram_bytes": None},
      "torch": {"version": "test", "cuda_available": False}}


class FakeBackend:
    def __init__(self, model_id="fake/model", loaded=True):
        self.source_model_id = model_id
        self.revision = "a" * 40
        self.artifact_hashes = {"model.safetensors": "b" * 64, "tokenizer.json": "c" * 64}
        self.loaded = loaded
        self.load_calls = 0

    def inspect_artifacts(self):
        return dict(self.artifact_hashes)

    def load(self):
        self.load_calls += 1
        self.loaded = True

    def unload(self):
        self.loaded = False

    def generate(self, text):
        return {"output": "fake output", "provenance": "third_party_foundation"}


def record_for(backend, *, score=.8, settings="d" * 64, status="validated"):
    digest = artifact_manifest_sha256(backend.artifact_hashes)
    return ModelRecord(model_id=backend.source_model_id, name="FAKE, not a real evaluation",
        revision=backend.revision, sha256=backend.artifact_hashes["model.safetensors"],
        status=status, context_length=8192, capabilities=["general"],
        evaluation_results={"rights_reviewed": True, "hardware_approved": True,
            "hardware_fingerprint": hardware_fingerprint(HW), "artifact_manifest_sha256": digest,
            "capabilities": {"general": {"benchmark": BENCHMARKS["general"], "score": score,
                "sample_size": 10, "artifact_sha256": backend.artifact_hashes["model.safetensors"],
                "artifact_manifest_sha256": digest, "revision": backend.revision, "settings_sha256": settings}}})


def test_selection_requires_all_measured_gates_and_matching_context():
    backend = FakeBackend()
    rec = record_for(backend)
    selected, why = select_measured_backend("general", [rec], {rec.model_id: backend}, HW, required_context_tokens=8192)
    assert selected == rec.model_id and not why
    assert select_measured_backend("general", [rec], {rec.model_id: backend}, HW, required_context_tokens=8193)[0] is None
    assert select_measured_backend("general", [rec], {rec.model_id: backend}, None)[0] is None
    rec.evaluation_results["rights_reviewed"] = False
    assert select_measured_backend("general", [rec], {rec.model_id: backend}, HW)[0] is None
    rec.evaluation_results["rights_reviewed"] = True
    backend.artifact_hashes["tokenizer.json"] = "e" * 64
    selected, why = select_measured_backend("general", [rec], {rec.model_id: backend}, HW)
    assert selected is None and "manifest" in why[rec.model_id]


def test_selection_refuses_to_compare_different_settings():
    a, b = FakeBackend("fake/a"), FakeBackend("fake/b")
    records = [record_for(a, score=.9), record_for(b, score=.95, settings="f" * 64)]
    selected, why = select_measured_backend("general", records, {a.source_model_id: a, b.source_model_id: b}, HW)
    assert selected is None and all("settings differ" in v for v in why.values())


def test_router_load_preflights_manifest_and_never_downloads(tmp_path):
    backend = FakeBackend(loaded=False)
    reg = ModelRegistry(tmp_path / "registry.json", tmp_path / "audit.jsonl")
    rec = record_for(backend, status="downloaded")
    reg.register(rec)
    router = ModelRouter(registry=reg, hardware=HW, foundation_backends={rec.model_id: backend})
    backend.artifact_hashes["tokenizer.json"] = "0" * 64
    with pytest.raises(PermissionError, match="manifest"):
        router.load_foundation(rec.model_id)
    assert backend.load_calls == 0
    backend.artifact_hashes["tokenizer.json"] = "c" * 64
    assert router.load_foundation(rec.model_id).loaded and backend.load_calls == 1
    assert router.plan("hello").primary == "veyra-native"  # downloaded is not evaluated/validated


def test_hf_loader_hashes_all_artifacts_and_rejects_bad_checksums(tmp_path, monkeypatch):
    from ml.hardware import inspector
    monkeypatch.setattr(inspector, "_mem_available_bytes", lambda: 10_000_000)
    (tmp_path / "model.safetensors").write_bytes(b"not real weights; test fixture only")
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "config.json").write_text("{}")
    expected = hashlib.sha256((tmp_path / "model.safetensors").read_bytes()).hexdigest()
    backend = HuggingFaceBackend(str(tmp_path), expected_hashes={"model.safetensors": expected})
    manifest = backend.inspect_artifacts()
    assert set(manifest) == {"model.safetensors", "tokenizer.json", "config.json"}
    (tmp_path / "tokenizer.json").write_text('{"changed":true}')
    assert artifact_manifest_sha256(manifest) != artifact_manifest_sha256(backend.inspect_artifacts())
    with pytest.raises(FoundationUnavailable, match="checksum"):
        HuggingFaceBackend(str(tmp_path), expected_hashes={"model.safetensors": "0" * 64}).inspect_artifacts()
    with pytest.raises(FoundationUnavailable, match="revision"):
        HuggingFaceBackend("fake/remote-id").inspect_artifacts()
    monkeypatch.setattr(inspector, "_mem_available_bytes", lambda: None)
    with pytest.raises(FoundationUnavailable, match="unknown"):
        backend.inspect_artifacts()


def test_hf_loader_mocked_generation_disables_remote_code_and_reports_provenance(tmp_path, monkeypatch):
    import sys
    import torch
    from ml.hardware import inspector
    monkeypatch.setattr(inspector, "_mem_available_bytes", lambda: 10_000_000)
    (tmp_path / "model.safetensors").write_bytes(b"FAKE: no real checkpoint was loaded")
    (tmp_path / "config.json").write_text("{}")
    calls = []
    class Tokenizer:
        chat_template = "fake template"
        eos_token_id = 0
        def apply_chat_template(self, messages, **kw): return "fake formatted prompt"
        def __call__(self, text, **kw): return {"input_ids": torch.tensor([[1, 2]])}
        def decode(self, tokens, **kw): return "fake generated output"
    class Model:
        device = torch.device("cpu")
        def eval(self): pass
        def generate(self, **kw): return torch.tensor([[1, 2, 3]])
    class AutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kw): calls.append(kw); return Tokenizer()
    class AutoModel:
        @staticmethod
        def from_pretrained(path, **kw): calls.append(kw); return Model()
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoModelForCausalLM=AutoModel, AutoTokenizer=AutoTokenizer))
    backend = HuggingFaceBackend(str(tmp_path), source_model_id="fake/model", revision="a" * 40, device_map="cpu")
    result = backend.generate("test", max_new_tokens=1, temperature=0)
    assert result["output"] == "fake generated output" and result["provenance"] == "third_party_foundation"
    assert all(c["trust_remote_code"] is False and c["local_files_only"] is True for c in calls)
    assert calls[1]["use_safetensors"] is True and result["chat_template_used"] is True


def test_router_attributes_fallback_and_does_not_invent_assets():
    router = ModelRouter(native_backend=lambda _: {"output": "native text", "provenance": "native fake"})
    fallback = router.answer("write Python code")
    assert fallback["route"]["planned_primary"] == "veyra-code-tool"
    assert fallback["route"]["executed_primary"] == "veyra-native" and fallback["route"]["provenance"] == "native fake"
    missing = router.answer("describe this image")
    assert missing["result"]["status"] == "needs_input" and missing["route"]["executed_primary"] is None
    mesh = router.answer("generate a 3D sphere mesh")
    assert mesh["result"]["primitive"] == "sphere" and mesh["route"]["executed_primary"] == "veyra-spatial-tool"
    assert classify_intent("integrate sin(x)") == "mathematics"
    assert classify_intent("sin 30 degrees") == "science"


def test_cgroup_memory_is_considered(monkeypatch):
    from ml.hardware import inspector
    monkeypatch.setattr(inspector, "_host_mem_total_bytes", lambda: 16_000)
    monkeypatch.setattr(inspector, "_host_mem_available_bytes", lambda: 12_000)
    monkeypatch.setattr(inspector, "_cgroup_memory", lambda: (4_000, 1_500))
    assert inspector._mem_total_bytes() == 4_000
    assert inspector._mem_available_bytes() == 2_500
