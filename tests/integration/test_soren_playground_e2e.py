#!/usr/bin/env python3
"""End-to-end Playground integration test (WP22).

The whole path is real: a tiny Soren/Veyra-007 checkpoint is trained and saved
to disk with ``save_safetensors_checkpoint``, registered as a validated release
in a temporary ``ModelRegistry`` (with real artifact/tokenizer hashes and a
temporary ``AliasStore`` default alias), loaded through ``NativeVeyraBackend``,
wired into the FastAPI ``/v1`` surface through ``ModelService`` and exercised
with ``TestClient``. The Studio side then talks to that same in-process app
through ``apps/studio/api_client.py`` (and the headless ``AppTest`` Playground),
so catalog -> dropdown entry -> selected release id -> chat request is covered
without mocks of the model, without network access and without a browser.

The checkpoint is deliberately tiny (a few 10k parameters, one layer) and the
short training loop only exists so the fixture emits readable text instead of
random special tokens; it is not a capability claim.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import requests
import torch
import torch.nn.functional as F
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from apps.studio import api_client
from ml.models.loader import save_safetensors_checkpoint
from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
from ml.registry.registry import ModelRecord, ModelRegistry
from ml.serving.backends import manifest_sha256
from ml.serving.native_veyra import NativeVeyraBackend
from ml.tokenizer.artifacts import sha256_file
from ml.tokenizer.schema import VeyraChatTemplate, build_versioned_bpe_tokenizer
from services.api import main as api
from services.api.model_service import ModelService

RELEASE_ID = "soren-tiny-v0.1-e2e"
PENDING_ID = "soren-tiny-v0.2-e2e-pending"
REVISION = "a" * 40
CONTEXT_LENGTH = 64
MAX_TOKENS = 6
APP_PATH = Path(__file__).parents[2] / "apps" / "studio" / "app.py"

CORPUS_TEXT = (
    "Soren is a native Veyra model family.\n"
    "The quick brown fox jumps over the lazy dog.\n"
    "Machine learning models learn patterns from data.\n"
    "Veyra Labs builds local-first model tooling.\n"
    "A small model can still serve a real request.\n"
)

# Instruction pairs used to teach the tiny fixture to answer chat prompts with
# readable text instead of random special tokens.
CHAT_EXAMPLES = (
    ("hello", "Soren is a native Veyra model family."),
    ("who are you", "I am Soren, a local model from Veyra Labs."),
    ("what can you do", "I answer questions and serve real requests."),
    ("tell me about the fox", "The quick brown fox jumps over the lazy dog."),
)

UNKNOWN_ID = "soren/does-not-exist"


# ---------------------------------------------------------------------------
# Tiny real checkpoint + validated registry release
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TinyRelease:
    checkpoint: Path
    tokenizer_path: Path
    model: Veyra007ForCausalLM
    registry: ModelRegistry
    record: ModelRecord


def _train_tiny_model(
    model: Veyra007ForCausalLM, tokenizer, *, steps: int = 240
) -> None:
    """Short instruction-style CPU training so the fixture answers with text.

    Loss is applied to the answer tokens only, the same shape as supervised
    fine-tuning; the tiny model is not a capability claim, it only makes the
    generated completion readable and deterministic.
    """
    template = VeyraChatTemplate()
    sequences: list[tuple[list[int], list[int]]] = []
    for user, answer in CHAT_EXAMPLES:
        prompt = template.format_messages(
            [{"role": "user", "content": user}], add_generation_prompt=True
        )
        sequences.append(
            (
                tokenizer.encode(prompt, add_special_tokens=False).ids,
                tokenizer.encode(answer, add_special_tokens=False).ids,
            )
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    for step in range(steps):
        prompt_ids, answer_ids = sequences[step % len(sequences)]
        ids = prompt_ids + answer_ids
        inputs = torch.tensor([ids[:-1]], dtype=torch.long)
        targets = torch.tensor(
            [[-100] * (len(prompt_ids) - 1) + answer_ids], dtype=torch.long
        )
        logits = model(inputs)
        loss = F.cross_entropy(
            logits.reshape(-1, model.config.vocab_size),
            targets.reshape(-1),
            ignore_index=-100,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()


@pytest.fixture(scope="module")
def tiny_release(tmp_path_factory: pytest.TempPathFactory) -> TinyRelease:
    root = tmp_path_factory.mktemp("soren-playground-e2e")

    corpus = root / "corpus.txt"
    corpus.write_text(CORPUS_TEXT * 4, encoding="utf-8")
    tokenizer, _manifest = build_versioned_bpe_tokenizer(
        [corpus], vocab_size=320, min_frequency=1
    )
    tokenizer_path = root / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    config = Veyra007Config(
        architecture_version="veyra-007",
        vocab_size=tokenizer.get_vocab_size(),
        context_length=CONTEXT_LENGTH,
        embed_dim=32,
        num_layers=1,
        num_heads=4,
        num_kv_heads=2,
        intermediate_dim=64,
        qk_norm=True,
        tie_word_embeddings=True,
        mtp_num_heads=0,
    )
    torch.manual_seed(0)
    model = Veyra007ForCausalLM(config)
    _train_tiny_model(model, tokenizer)

    checkpoint = root / "checkpoint"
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
            "tokenizer_path": str(tokenizer_path),
            "tokenizer_sha256": sha256_file(tokenizer_path),
        },
    )

    metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    weights_sha256 = metadata["weights_sha256"]
    tokenizer_sha256 = sha256_file(tokenizer_path)
    manifest = {"weights": weights_sha256, "tokenizer": tokenizer_sha256}

    registry_dir = root / "registry"
    registry = ModelRegistry(
        registry_dir / "models.json",
        registry_dir / "transitions.jsonl",
        alias_path=registry_dir / "aliases.json",
        alias_audit_path=registry_dir / "aliases_transitions.jsonl",
    )
    record = registry.register(
        ModelRecord(
            model_id=RELEASE_ID,
            name="Soren",
            publisher="Veyra Labs",
            origin="veyra-native",
            family="soren",
            status="validated",
            revision=REVISION,
            architecture="Veyra-007",
            architecture_version="veyra-007",
            parameter_count=model.num_parameters(),
            context_length=config.context_length,
            license="Apache-2.0",
            license_url="https://example.invalid/soren/LICENSE",
            capabilities=["general", "chat"],
            known_limitations=[
                "Tiny CPU fixture checkpoint: outputs exercise the pipeline only."
            ],
            sha256=weights_sha256,
            tokenizer_sha256=tokenizer_sha256,
            artifact_manifest_sha256=manifest_sha256(manifest),
            local_path=str(checkpoint),
            tokenizer=str(tokenizer_path),
        )
    )
    registry.aliases.set("default_release", record.model_id, "WP22 e2e default")

    registry.register(
        ModelRecord(
            model_id=PENDING_ID,
            name="Soren Pending",
            publisher="Veyra Labs",
            origin="veyra-native",
            family="soren",
            status="under_review",
            revision=REVISION,
            architecture="Veyra-007",
            architecture_version="veyra-007",
            context_length=config.context_length,
            local_path=str(checkpoint),
            tokenizer=str(tokenizer_path),
        )
    )

    return TinyRelease(
        checkpoint=checkpoint,
        tokenizer_path=tokenizer_path,
        model=model,
        registry=registry,
        record=record,
    )


@pytest.fixture(scope="module")
def serving(tiny_release: TinyRelease) -> tuple[ModelService, NativeVeyraBackend]:
    """Native backend loaded from the validated release and attached to the catalog."""
    backend = NativeVeyraBackend.from_record(tiny_release.record)
    service = ModelService(tiny_release.registry)
    service.attach_backend(backend)
    service.load(RELEASE_ID)
    assert backend.ready()
    return service, backend


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch, serving) -> TestClient:
    service, _backend = serving
    monkeypatch.setattr(api, "_model_service", service)
    monkeypatch.setattr(api, "API_KEY", None)
    monkeypatch.setattr(api, "_rate_limit_store", {})
    return TestClient(api.app)


# ---------------------------------------------------------------------------
# In-process requests transport for the Studio client
# ---------------------------------------------------------------------------


class InProcessTransport:
    """``requests``-shaped shim that routes Studio calls into ``TestClient``.

    This is a transport adapter, not a model mock: the request still goes
    through the real FastAPI app, the real ``ModelService`` and the real
    checkpoint backend.
    """

    def __init__(self, client: TestClient) -> None:
        self._client = client

    def __getattr__(self, name: str):
        return getattr(requests, name)

    @staticmethod
    def _path(url: str) -> str:
        parts = urlsplit(url)
        return f"{parts.path}?{parts.query}" if parts.query else parts.path

    def get(self, url: str, *, headers=None, timeout=None):
        return self._client.get(self._path(url), headers=headers)

    def post(self, url: str, *, headers=None, json=None, timeout=None, stream=False):
        return self._client.post(self._path(url), headers=headers, json=json)


@pytest.fixture()
def studio_env(
    monkeypatch: pytest.MonkeyPatch, client: TestClient, tmp_path: Path
) -> TestClient:
    """Point Studio at the in-process app instead of a network server."""
    monkeypatch.setenv("VEYRA_API_URL", "http://127.0.0.1:8000")
    monkeypatch.delenv("VEYRA_API_KEY", raising=False)
    monkeypatch.setattr(api_client, "requests", InProcessTransport(client))
    # The Overview page scans the checkpoint directory; keep it empty for speed.
    monkeypatch.setattr(api, "CHECKPOINT_DIR", tmp_path / "no-checkpoints")
    return client


def _chat(client: TestClient, **overrides):
    payload = {
        "model": RELEASE_ID,
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
    }
    payload.update(overrides)
    return client.post("/v1/chat/completions", json=payload)


def _sse_events(response) -> list[dict]:
    assert response.headers["content-type"].startswith("text/event-stream")
    lines = [line for line in response.text.splitlines() if line.startswith("data: ")]
    assert lines, "stream contained no SSE data lines"
    assert lines[-1] == "data: [DONE]"
    return [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]


# ---------------------------------------------------------------------------
# /v1 API over the real tiny checkpoint
# ---------------------------------------------------------------------------


def test_v1_catalog_exposes_exactly_one_validated_soren_release(
    client: TestClient, tiny_release: TinyRelease
) -> None:
    assert tiny_release.registry.aliases.get("default_release") == RELEASE_ID

    response = client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert [entry["id"] for entry in body["data"]] == [RELEASE_ID]
    assert body["default_model_id"] == RELEASE_ID

    entry = body["data"][0]
    assert entry["object"] == "model"
    assert entry["capability_status"] == "validated"
    assert entry["context_length"] == CONTEXT_LENGTH
    assert entry["parameter_count"] == tiny_release.model.num_parameters()
    assert entry["revision"] == REVISION
    assert entry["license"] == "Apache-2.0"
    assert entry["is_local"] is True
    assert entry["backend"] == {"loaded": True, "ready": True}
    assert PENDING_ID not in {item["id"] for item in body["data"]}

    detail = client.get(f"/v1/models/{RELEASE_ID}")
    assert detail.status_code == 200
    provenance = detail.json()
    assert provenance["display_name"] == "Soren"
    assert provenance["source"] == str(tiny_release.checkpoint)
    assert provenance["architecture"] == "Veyra-007"
    assert provenance["context_length"] == CONTEXT_LENGTH
    assert provenance["parameter_count"] == tiny_release.model.num_parameters()
    assert provenance["artifact_manifest"] == {
        "weights": tiny_release.record.sha256,
        "tokenizer": tiny_release.record.tokenizer_sha256,
    }
    assert (
        provenance["artifact_manifest_sha256"]
        == tiny_release.record.artifact_manifest_sha256
    )
    assert provenance["registry"]["status"] == "validated"
    assert provenance["registry"]["origin"] == "veyra-native"
    assert provenance["registry"]["publisher"] == "Veyra Labs"
    assert provenance["registry"]["capabilities"] == ["general", "chat"]
    assert provenance["backend"] == {"loaded": True, "ready": True}


def test_chat_completion_is_served_by_the_real_tiny_model(client: TestClient) -> None:
    response = _chat(client)

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == RELEASE_ID
    choice = body["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"].strip()
    assert choice["finish_reason"] in {"stop", "length"}
    usage = body["usage"]
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] >= 1
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_streaming_chat_emits_valid_sse_chunks_ending_with_done(
    client: TestClient,
) -> None:
    baseline = _chat(client).json()["choices"][0]["message"]["content"]

    response = _chat(client, stream=True)
    assert response.status_code == 200
    events = _sse_events(response)
    assert events
    assert all(event["object"] == "chat.completion.chunk" for event in events)
    assert len({event["id"] for event in events}) == 1
    assert all(event["model"] == RELEASE_ID for event in events)

    content = "".join(
        event["choices"][0]["delta"].get("content", "") for event in events
    )
    assert content == baseline  # same checkpoint, same greedy sampling

    final = events[-1]
    assert final["choices"][0]["finish_reason"] in {"stop", "length"}
    assert final["usage"]["completion_tokens"] >= 1
    assert final["usage"]["total_tokens"] == (
        final["usage"]["prompt_tokens"] + final["usage"]["completion_tokens"]
    )


def test_unknown_and_unvalidated_releases_are_never_served(
    client: TestClient, serving, tiny_release: TinyRelease
) -> None:
    service, _backend = serving
    messages = [{"role": "user", "content": "hello"}]

    assert client.get(f"/v1/models/{UNKNOWN_ID}").status_code == 404
    unknown = client.post(
        "/v1/chat/completions", json={"model": UNKNOWN_ID, "messages": messages}
    )
    assert unknown.status_code == 404

    # A real, loaded backend attached to an unvalidated release stays invisible.
    pending_backend = NativeVeyraBackend(
        tiny_release.checkpoint,
        tokenizer_path=tiny_release.tokenizer_path,
        release_id=PENDING_ID,
    )
    service.attach_backend(pending_backend)
    pending_backend.load()
    try:
        assert client.get(f"/v1/models/{PENDING_ID}").status_code == 404
        assert PENDING_ID not in {
            entry["id"] for entry in client.get("/v1/models").json()["data"]
        }
        pending = client.post(
            "/v1/chat/completions",
            json={"model": PENDING_ID, "messages": messages},
        )
        assert pending.status_code == 404
    finally:
        service.detach_backend(PENDING_ID)


# ---------------------------------------------------------------------------
# Studio Playground path
# ---------------------------------------------------------------------------


def test_studio_client_round_trips_catalog_and_chat(studio_env: TestClient) -> None:
    catalog = api_client.list_models(timeout=5)

    assert catalog["default_model_id"] == RELEASE_ID
    entries = catalog["data"]
    assert [entry["id"] for entry in entries] == [RELEASE_ID]
    # The Playground dropdown is keyed by the catalog entry id.
    selected_release_id = entries[0]["id"]
    assert "soren" in selected_release_id.lower()

    meta: dict = {}
    chunks = list(
        api_client.chat_completions_stream(
            {
                "model": selected_release_id,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": MAX_TOKENS,
                "temperature": 0.0,
            },
            timeout=30,
            meta=meta,
        )
    )
    assert "".join(chunks).strip()
    assert meta["model"] == RELEASE_ID
    assert meta["usage"]["completion_tokens"] >= 1
    assert meta["finish_reason"] in {"stop", "length"}


def test_studio_playground_selects_the_release_and_keeps_history(
    studio_env: TestClient,
) -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not app.exception

    app.radio(key="studio_section").set_value("Playground").run()
    assert not app.exception
    assert app.selectbox(key="playground_model").options == ["Soren - Latest"]

    # The Playground default (256 new tokens) exceeds this tiny model's context.
    app.number_input(key="playground_max_tokens").set_value(MAX_TOKENS).run()
    app.chat_input(key="playground_chat_input").set_value("hello").run()
    assert not app.exception

    history = app.session_state["playground_messages"]
    assert [message["role"] for message in history] == ["user", "assistant"]
    assert history[0]["content"] == "hello"
    assert history[1]["content"].strip()

    meta = app.session_state["playground_last_meta"]
    assert meta["model"] == RELEASE_ID
    assert meta["usage"]["completion_tokens"] >= 1

    # The conversation history helper output survives a Streamlit rerun.
    app.run()
    assert app.session_state["playground_messages"] == history
