#!/usr/bin/env python3
"""Live HTTP server smoke test for the Soren /v1 surface (WP43).

This complements ``test_soren_playground_e2e.py`` (the ``TestClient``
version) with a *real* HTTP server: the tiny validated Soren checkpoint is
served by a separate uvicorn **subprocess** (not an in-process
``uvicorn.Server`` thread) bound only to ``127.0.0.1`` on an ephemeral
port, and every request below travels over a real TCP socket via ``httpx``
(or ``requests`` through ``apps/studio/api_client.py``).

The subprocess runs a small generated runner script. That runner rebuilds
the temporary registry from the files written by the fixture, attaches a
``NativeVeyraBackend`` loaded from the validated record to a
``ModelService``, assigns it to ``services.api.main._model_service`` and
then calls ``uvicorn.run`` -- the same app object the production image
serves. The parent test process never imports ``services.api.main``.

Teardown is in the fixture ``finally`` block: the child is terminated
(escalated to kill only on timeout), waited on, and the test asserts the
child has exited and nothing is listening on the port any more, so no
orphan process or socket can leak into the rest of the suite.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest
import torch
import torch.nn.functional as F

from apps.studio import api_client
from ml.models.loader import save_safetensors_checkpoint
from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
from ml.registry.registry import ModelRecord, ModelRegistry
from ml.serving.backends import manifest_sha256
from ml.tokenizer.artifacts import sha256_file
from ml.tokenizer.schema import VeyraChatTemplate, build_versioned_bpe_tokenizer

RELEASE_ID = "soren-tiny-v0.1-live-server"
UNKNOWN_ID = "soren/does-not-exist"
REVISION = "a" * 40
CONTEXT_LENGTH = 64
MAX_TOKENS = 6
REPO_ROOT = Path(__file__).resolve().parents[2]

CORPUS_TEXT = (
    "Soren is a native Veyra model family.\n"
    "The quick brown fox jumps over the lazy dog.\n"
    "Machine learning models learn patterns from data.\n"
    "Veyra Labs builds local-first model tooling.\n"
    "A small model can still serve a real request.\n"
)

# Same instruction pairs as the TestClient e2e fixture: a few hundred CPU
# steps so greedy decoding answers "hello" with readable text instead of
# only whitespace/special tokens. This is a transport fixture, not a
# capability claim (see docs/soren/SOREN_LIVE_SMOKE.md).
CHAT_EXAMPLES = (
    ("hello", "Soren is a native Veyra model family."),
    ("who are you", "I am Soren, a local model from Veyra Labs."),
    ("what can you do", "I answer questions and serve real requests."),
    ("tell me about the fox", "The quick brown fox jumps over the lazy dog."),
)


# ---------------------------------------------------------------------------
# Tiny real checkpoint + validated registry release (parent process)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TinyRelease:
    root: Path
    checkpoint: Path
    tokenizer_path: Path
    registry_models: Path
    registry_transitions: Path
    registry_aliases: Path
    registry_alias_audit: Path
    record: ModelRecord
    parameter_count: int


def _train_tiny_model(model: Veyra007ForCausalLM, tokenizer, *, steps: int = 240) -> None:
    """Short instruction-style CPU training (answer tokens only), as in WP22."""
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
    root = tmp_path_factory.mktemp("soren-live-server")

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
    registry.aliases.set("default_release", record.model_id, "WP43 live-server default")

    return TinyRelease(
        root=root,
        checkpoint=checkpoint,
        tokenizer_path=tokenizer_path,
        registry_models=registry_dir / "models.json",
        registry_transitions=registry_dir / "transitions.jsonl",
        registry_aliases=registry_dir / "aliases.json",
        registry_alias_audit=registry_dir / "aliases_transitions.jsonl",
        record=record,
        parameter_count=model.num_parameters(),
    )


# ---------------------------------------------------------------------------
# Real uvicorn subprocess on 127.0.0.1, ephemeral port
# ---------------------------------------------------------------------------

# Written into the tmp dir by the fixture and executed with the test
# interpreter. It mirrors what a deployment entrypoint must do: resolve the
# validated record, load the exact checkpoint through NativeVeyraBackend,
# attach it to the ModelService used by services.api.main, then serve.
_RUNNER_SOURCE = '''\
import sys
from pathlib import Path


def main() -> None:
    models_path, transitions_path, alias_path, alias_audit_path, model_id = sys.argv[1:6]
    port = int(sys.argv[6])

    import uvicorn

    from ml.registry.registry import ModelRegistry
    from ml.serving.native_veyra import NativeVeyraBackend
    from services.api import main as api
    from services.api.model_service import ModelService

    registry = ModelRegistry(
        Path(models_path),
        Path(transitions_path),
        alias_path=Path(alias_path),
        alias_audit_path=Path(alias_audit_path),
    )
    record = registry.get(model_id)
    if record is None:
        raise SystemExit(f"release {model_id!r} is not in the registry")

    backend = NativeVeyraBackend.from_record(record)
    service = ModelService(registry)
    service.attach_backend(backend)
    service.load(model_id)
    if not backend.ready():
        raise SystemExit("native backend did not become ready")

    api._model_service = service
    api.API_KEY = None
    api._rate_limit_store = {}
    print(f"live-server ready model={model_id}", flush=True)
    uvicorn.run(api.app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class LiveServer:
    base_url: str
    port: int
    proc: subprocess.Popen
    log_path: Path


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _port_accepts_connections(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def _log_tail(log_path: Path, limit: int = 4000) -> str:
    try:
        return log_path.read_bytes()[-limit:].decode("utf-8", errors="replace")
    except OSError:
        return "<no server log available>"


def _wait_for_port_free(port: int, *, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _port_accepts_connections(port):
            return True
        time.sleep(0.2)
    return not _port_accepts_connections(port)


@pytest.fixture(scope="module")
def live_server(tiny_release: TinyRelease) -> LiveServer:
    """Start the real server subprocess; always shut it down in ``finally``."""
    root = tiny_release.root
    runner_path = root / "live_server_runner.py"
    runner_path.write_text(_RUNNER_SOURCE, encoding="utf-8")
    log_path = root / "live-server.log"

    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "VEYRA_ENV": "development",
            "VEYRA_STATE_DB": str(root / "veyra_state.sqlite3"),
            "VEYRA_TRUSTED_HOSTS": "127.0.0.1,localhost,testserver",
            "VEYRA_CORS_ORIGINS": "http://127.0.0.1,http://localhost",
        }
    )
    for name in ("VEYRA_API_KEY", "VEYRA_API_PRINCIPALS"):
        env.pop(name, None)

    proc: subprocess.Popen | None = None
    log_handle = None
    port: int | None = None
    problems: list[str] = []
    try:
        started = False
        last_error = ""
        # A chosen-then-closed ephemeral port can in principle be taken by
        # another process before the child binds it; retry with a fresh
        # port instead of failing spuriously. Real startup errors still
        # surface after the final attempt, with the server log attached.
        for _attempt in range(3):
            port = _free_loopback_port()
            base_url = f"http://127.0.0.1:{port}"
            log_handle = open(log_path, "ab")
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(runner_path),
                    str(tiny_release.registry_models),
                    str(tiny_release.registry_transitions),
                    str(tiny_release.registry_aliases),
                    str(tiny_release.registry_alias_audit),
                    RELEASE_ID,
                    str(port),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    response = httpx.get(base_url + "/health/live", timeout=2.0)
                except httpx.HTTPError:
                    time.sleep(0.25)
                    continue
                if response.status_code == 200:
                    started = True
                    break
                time.sleep(0.25)
            if started:
                break
            last_error = _log_tail(log_path)
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
            proc = None
            if log_handle is not None:
                log_handle.close()
                log_handle = None

        assert started and proc is not None, (
            "live uvicorn subprocess did not start serving on 127.0.0.1; "
            f"server log tail:\n{last_error or _log_tail(log_path)}"
        )
        yield LiveServer(
            base_url=f"http://127.0.0.1:{port}",
            port=port,
            proc=proc,
            log_path=log_path,
        )
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    problems.append("live server process did not exit after kill")
        if proc is not None and proc.poll() is None:
            problems.append("live server process is still running after teardown")
        if log_handle is not None:
            log_handle.close()
        if port is not None and not _wait_for_port_free(port):
            problems.append(f"port {port} still accepts connections after teardown")
        assert not problems, "; ".join(problems)


@pytest.fixture()
def http_client(live_server: LiveServer):
    with httpx.Client(base_url=live_server.base_url, timeout=30.0) as client:
        yield client


def _chat_payload(**overrides):
    payload = {
        "model": RELEASE_ID,
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Real-HTTP assertions (loopback TCP only)
# ---------------------------------------------------------------------------


def test_health_live_and_ready_reflect_loaded_backend(
    http_client: httpx.Client, live_server: LiveServer, tiny_release: TinyRelease
) -> None:
    assert live_server.proc.poll() is None, "server subprocess exited early"

    live = http_client.get("/health/live")
    assert live.status_code == 200
    assert live.json() == {"status": "alive", "service": "veyra-api"}

    ready = http_client.get("/health/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ready"
    assert body["catalog_size"] == 1
    assert body["default_model_id"] == RELEASE_ID
    assert len(body["backends"]) == 1
    backend = body["backends"][0]
    assert backend["model_id"] == RELEASE_ID
    assert backend["loaded"] is True
    assert backend["ready"] is True
    assert backend["status"] == "ok"
    assert tiny_release.record.model_id == RELEASE_ID


def test_v1_models_exposes_exactly_the_soren_entry_truthfully(
    http_client: httpx.Client, tiny_release: TinyRelease
) -> None:
    response = http_client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert body["default_model_id"] == RELEASE_ID
    assert [entry["id"] for entry in body["data"]] == [RELEASE_ID]

    entry = body["data"][0]
    assert entry["object"] == "model"
    assert entry["display_name"] == "Soren"
    assert entry["status"] == "validated"
    assert entry["capability_status"] == "validated"
    assert entry["parameter_count"] == tiny_release.parameter_count
    assert entry["parameter_count"] == tiny_release.record.parameter_count
    assert entry["context_length"] == CONTEXT_LENGTH
    assert entry["revision"] == REVISION
    assert entry["license"] == "Apache-2.0"
    assert entry["is_local"] is True
    assert entry["backend"] == {"loaded": True, "ready": True}


def test_chat_completion_non_streaming_over_real_http(http_client: httpx.Client) -> None:
    response = http_client.post("/v1/chat/completions", json=_chat_payload())
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == RELEASE_ID
    choice = body["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"].strip(), "completion content was empty"
    assert choice["finish_reason"] in {"stop", "length"}
    usage = body["usage"]
    assert usage["prompt_tokens"] > 0
    assert 1 <= usage["completion_tokens"] <= MAX_TOKENS
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["total_tokens"] <= CONTEXT_LENGTH


def test_chat_completion_streaming_sse_over_real_http(http_client: httpx.Client) -> None:
    baseline_response = http_client.post("/v1/chat/completions", json=_chat_payload())
    assert baseline_response.status_code == 200
    baseline = baseline_response.json()["choices"][0]["message"]["content"]

    with http_client.stream(
        "POST", "/v1/chat/completions", json=_chat_payload(stream=True)
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body_text = "".join(response.iter_text())

    lines = [line for line in body_text.splitlines() if line.startswith("data: ")]
    assert lines, "stream contained no SSE data lines"
    assert lines[-1] == "data: [DONE]"
    events = [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
    assert events
    assert all(event["object"] == "chat.completion.chunk" for event in events)
    assert len({event["id"] for event in events}) == 1
    assert all(event["model"] == RELEASE_ID for event in events)

    content = "".join(
        event["choices"][0]["delta"].get("content", "") for event in events
    )
    assert content.strip(), "streamed content was empty"
    # Same checkpoint, same greedy (temperature=0) sampling as the
    # non-streaming request above: the concatenated deltas must match it.
    assert content == baseline

    final = events[-1]
    assert final["choices"][0]["finish_reason"] in {"stop", "length"}
    assert final["usage"]["completion_tokens"] >= 1
    assert final["usage"]["total_tokens"] == (
        final["usage"]["prompt_tokens"] + final["usage"]["completion_tokens"]
    )


def test_unknown_model_context_overflow_and_malformed_json(http_client: httpx.Client) -> None:
    unknown = http_client.post(
        "/v1/chat/completions",
        json=_chat_payload(model=UNKNOWN_ID),
    )
    assert unknown.status_code == 404
    assert http_client.get(f"/v1/models/{UNKNOWN_ID}").status_code == 404

    overflow = http_client.post(
        "/v1/chat/completions",
        json=_chat_payload(
            messages=[{"role": "user", "content": "hello " * 120}],
            max_tokens=10,
        ),
    )
    assert overflow.status_code == 422
    assert "context" in overflow.text.lower()

    malformed = http_client.post(
        "/v1/chat/completions",
        content=b'{"model": "soren", "messages": [',
        headers={"Content-Type": "application/json"},
    )
    assert malformed.status_code == 422


def test_studio_api_client_list_models_against_live_server(
    monkeypatch: pytest.MonkeyPatch, live_server: LiveServer
) -> None:
    monkeypatch.setenv("VEYRA_API_URL", live_server.base_url)
    monkeypatch.delenv("VEYRA_API_KEY", raising=False)

    catalog = api_client.list_models(timeout=10)

    assert catalog["default_model_id"] == RELEASE_ID
    assert [entry["id"] for entry in catalog["data"]] == [RELEASE_ID]
    entry = catalog["data"][0]
    assert entry["display_name"] == "Soren"
    assert entry["status"] == "validated"
    assert entry["context_length"] == CONTEXT_LENGTH
    assert entry["backend"] == {"loaded": True, "ready": True}
