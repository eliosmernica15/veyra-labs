"""Protocol and security tests. Fixture weights are tiny, synthetic test artifacts."""
from __future__ import annotations

import json
import os
import random
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import pytest
import torch
import uvicorn
from fastapi.testclient import TestClient
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers

from agent.core import config as agent_config
from agent.core.approval_system import ApprovalSystem
from integrations.claude_desktop.app import MAX_BODY_BYTES, create_app
from integrations.claude_desktop.config import GatewaySettings
from integrations.claude_desktop.inference import Generation, InputError, ModelLoadError, NativeModel, PreparedRequest, StopFilter
from integrations.claude_desktop.protocol import MessagesRequest, render_prompt
from ml.models.transformer import Config, VeyraPrime
from ml.models.transformer_v2 import ConfigV2, VeyraPrimeV2
from ml.tokenizer.train_tokenizer import tokenizer_sha256
from ml.training.checkpoint import save_checkpoint

KEY = "test-only-key-0123456789-abcdefghijklmnopqrstuvwxyz"
HEADERS = {"Authorization": "Bearer " + KEY, "anthropic-version": "2023-06-01"}
BASE = {"model": "veyra-prime", "max_tokens": 4, "temperature": 0,
        "messages": [{"role": "user", "content": "hello"}]}


@pytest.fixture
def assets(tmp_path):
    # A real Veyra architecture/checkpoint and tokenizer, with deliberate
    # deterministic test-only weights. No production response is mocked.
    vocab = {word: i for i, word in enumerate(
        ["</s>", "<pad>", "<unk>", "system", "user", "assistant", "hello", "hi", "world", "kind", "there"])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(["</s>", "<pad>", "<unk>"])
    token_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(token_path))
    cfg = ConfigV2(vocab_size=len(vocab), context_length=32, embed_dim=16,
                   num_layers=1, num_heads=2, num_kv_heads=1, hidden_dim=32)
    model = VeyraPrimeV2(cfg)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.final_norm.weight.fill_(1)
        for index in range(len(vocab)):
            model.tok_embed.weight[index, index] = 1
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(checkpoint, model, None, 7, str(token_path), len(vocab))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state["tokenizer_sha256"] = tokenizer_sha256(token_path)
    torch.save(state, checkpoint)
    return GatewaySettings(api_key=KEY, checkpoint=checkpoint, tokenizer=token_path)


@pytest.fixture
def client(assets):
    with TestClient(create_app(assets), base_url="http://127.0.0.1:8001",
                    client=("127.0.0.1", 50000)) as test_client:
        yield test_client


def sse_events(response):
    events = []
    for frame in response.text.strip().split("\n\n"):
        lines = frame.splitlines()
        assert lines[0].startswith("event: ") and lines[1].startswith("data: ")
        event = json.loads(lines[1][6:])
        assert event["type"] == lines[0][7:]
        events.append(event)
    return events


def test_configuration_fails_closed_and_does_not_repr_secret(monkeypatch, assets):
    assert KEY not in repr(assets)
    monkeypatch.delenv("VEYRA_GATEWAY_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API_KEY"):
        GatewaySettings.from_env()
    with pytest.raises(ValueError, match="loopback"):
        GatewaySettings(api_key=KEY, host="0.0.0.0").validate()
    with pytest.raises(ValueError, match="API_KEY"):
        GatewaySettings(api_key="short").validate()
    with pytest.raises(ValueError, match="API_KEY"):
        GatewaySettings(api_key="a" * 32 + "\n").validate()
    monkeypatch.setenv("VEYRA_GATEWAY_API_KEY", KEY)
    assert GatewaySettings.from_env().host == "127.0.0.1"
    assert GatewaySettings.from_env().port == 8001


def test_launcher_fails_clearly_without_key_bad_bind_or_missing_checkpoint(assets, tmp_path):
    env = os.environ.copy()
    env.update({"VEYRA_GATEWAY_HOST": "127.0.0.1", "VEYRA_GATEWAY_CHECKPOINT": str(tmp_path / "missing.pt"),
                "VEYRA_GATEWAY_TOKENIZER": str(assets.tokenizer), "OMP_NUM_THREADS": "2"})
    env.pop("VEYRA_GATEWAY_API_KEY", None)
    result = subprocess.run([sys.executable, "-m", "integrations.claude_desktop"], env=env,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and "VEYRA_GATEWAY_API_KEY" in result.stderr
    env["VEYRA_GATEWAY_API_KEY"] = KEY
    env["VEYRA_GATEWAY_HOST"] = "0.0.0.0"
    result = subprocess.run([sys.executable, "-m", "integrations.claude_desktop"], env=env,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and "loopback" in result.stderr and KEY not in result.stderr
    env["VEYRA_GATEWAY_HOST"] = "127.0.0.1"
    result = subprocess.run([sys.executable, "-m", "integrations.claude_desktop"], env=env,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and "checkpoint not found" in result.stderr and KEY not in result.stderr


def test_health_auth_discovery_and_host_protection(client):
    for endpoint in ("/health", "/v1/models"):
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"x-api-key": KEY}):
            response = client.get(endpoint, headers=headers)
            assert response.status_code == 401 and response.json()["error"]["type"] == "authentication_error"
            assert response.headers["www-authenticate"] == "Bearer"
        assert client.get(endpoint, headers={**HEADERS, "Host": "evil.example"}).status_code == 400
    assert client.get("/health", headers=HEADERS).json()["status"] == "ok"
    body = client.get("/v1/models", headers=HEADERS).json()
    assert body["first_id"] == body["last_id"] == "veyra-prime"
    assert body["data"][0]["display_name"] == "Veyra Prime" and not body["has_more"]
    assert body["data"][0]["max_input_tokens"] == 31
    assert client.get("/v1/models?after_id=veyra-prime", headers=HEADERS).json()["data"] == []
    assert client.get("/v1/models?after_id=unknown", headers=HEADERS).status_code == 400
    assert client.get("/v1/models?after_id=", headers=HEADERS).status_code == 400
    assert client.get("/v1/models?limit=0", headers=HEADERS).status_code == 400
    assert client.get("/v1/models?limit=1&limit=2", headers=HEADERS).status_code == 400
    assert client.get("/v1/models", headers={**HEADERS, "anthropic-beta": "tools-2025"}).status_code == 400
    repeated = [("Authorization", "Bearer " + KEY), ("anthropic-beta", ""), ("anthropic-beta", "features")]
    assert client.get("/v1/models", headers=repeated).status_code == 400
    repeated_auth = [("Authorization", "Bearer " + KEY), ("Authorization", "Bearer " + KEY)]
    assert client.get("/health", headers=repeated_auth).status_code == 401
    assert client.post("/v1/messages", json=BASE).status_code == 401
    assert client.get("/docs", headers=HEADERS).status_code == 404
    with TestClient(client.app, base_url="http://127.0.0.1:8001",
                    client=("198.51.100.8", 50000)) as remote:
        assert remote.get("/health", headers=HEADERS).status_code == 403


def test_native_nonstream_stream_and_real_token_usage(client):
    response = client.post("/v1/messages", headers=HEADERS, json=BASE)
    assert response.status_code == 200
    result = response.json()
    assert result["type"] == "message" and result["role"] == "assistant"
    assert result["model"] == "veyra-prime" and result["id"].startswith("msg_")
    assert result["content"] == [{"type": "text", "text": "assistant assistant assistant assistant"}]
    assert result["usage"] == {"input_tokens": 3, "output_tokens": 4}
    assert result["stop_reason"] == "max_tokens" and result["stop_sequence"] is None

    response = client.post("/v1/messages", headers=HEADERS, json={**BASE, "stream": True})
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
    events = sse_events(response)
    assert [e["type"] for e in events] == ["message_start", "content_block_start"] + ["content_block_delta"] * 4 + [
        "content_block_stop", "message_delta", "message_stop"]
    assert events[0]["message"]["usage"] == {"input_tokens": 3, "output_tokens": 0}
    assert "".join(e["delta"]["text"] for e in events if e["type"] == "content_block_delta") == result["content"][0]["text"]
    assert events[-2]["usage"]["output_tokens"] == result["usage"]["output_tokens"]
    assert events[-2]["delta"]["stop_reason"] == result["stop_reason"]


def test_system_history_blocks_consecutive_turns_and_prefill(client):
    payload = {**BASE, "system": [{"type": "text", "text": "kind"}], "messages": [
        {"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"},
        {"role": "user", "content": [{"type": "text", "text": "world"}]},
        {"role": "user", "content": "there"}]}
    parsed = MessagesRequest.model_validate(payload)
    assert render_prompt(parsed) == "system\nkind\nuser\nhello\nassistant\nhi\nuser\nworld\nthere\nassistant\n"
    response = client.post("/v1/messages", headers=HEADERS, json=payload)
    assert response.status_code == 200
    assert response.json()["usage"]["input_tokens"] == 10
    prefill = {**BASE, "messages": [{"role": "user", "content": "hello"},
                                   {"role": "assistant", "content": "hi"}], "max_tokens": 1}
    assert client.post("/v1/messages", headers=HEADERS, json=prefill).json()["content"][0]["text"] == "hi"


def test_stop_spanning_tokens_and_stop_prefix_flush(client):
    payload = {**BASE, "stop_sequences": ["tant assi"]}
    result = client.post("/v1/messages", headers=HEADERS, json=payload).json()
    assert result["content"][0]["text"] == "assis"
    assert result["stop_reason"] == "stop_sequence" and result["stop_sequence"] == "tant assi"
    assert result["usage"]["output_tokens"] == 2  # includes the stop-containing token
    events = sse_events(client.post("/v1/messages", headers=HEADERS, json={**payload, "stream": True}))
    assert "".join(x["delta"]["text"] for x in events if x["type"] == "content_block_delta") == "assis"
    assert events[-2]["usage"]["output_tokens"] == 2
    partial = client.post("/v1/messages", headers=HEADERS,
                          json={**BASE, "max_tokens": 1, "stop_sequences": ["tant assi"]}).json()
    assert partial["content"][0]["text"] == "assistant" and partial["stop_reason"] == "max_tokens"
    f = StopFilter(["abcd", "xyz"])
    assert f.feed("hi ab") == ("hi ", None)
    assert f.feed("c") == ("", None)
    assert f.feed("d trailing") == ("", "abcd")


def test_stop_filter_randomized_character_stream():
    rng = random.Random(42)
    for _ in range(500):
        text = "".join(rng.choice("abc") for _ in range(rng.randrange(20)))
        stops = ["".join(rng.choice("abc") for _ in range(rng.randint(1, 5))) for _ in range(3)]
        filter_ = StopFilter(stops)
        emitted, match = "", None
        for character in text:
            chunk, match = filter_.feed(character)
            emitted += chunk
            if match is not None:
                break
        if match is None:
            emitted += filter_.finish()
            assert emitted == text
            assert all(stop not in text for stop in stops)
        else:
            assert emitted + match == text[:len(emitted) + len(match)]
            assert all(stop not in emitted for stop in stops)


def test_incomplete_utf8_tail_is_flushed_and_stop_filtered():
    # Force sampled IDs only to exercise a rare decoder edge case; the service
    # itself never uses this test double for production responses.
    tokenizer = Tokenizer(models.BPE(vocab={"</s>": 0, "<unk>": 1, "<0xE9>": 2},
                                     merges=[], unk_token="<unk>", byte_fallback=True))
    tokenizer.decoder = decoders.ByteFallback()
    tokenizer.add_special_tokens(["</s>", "<unk>"])
    engine = SimpleNamespace(model=SimpleNamespace(device=torch.device("cpu")), tokenizer=tokenizer, eos_id=0)
    for stops, expected, reason in [([], "�", "max_tokens"), (["�"], "", "stop_sequence")]:
        request = PreparedRequest(ids=[1], max_tokens=1, budget=1, temperature=0, top_p=1, top_k=0, stops=stops)
        generation = Generation(engine, request)
        generation._sample = lambda: 2
        step = generation.step()
        assert step.done and step.text == expected and step.stop_reason == reason and step.output_tokens == 1


def test_sse_inference_error_is_sanitized_and_releases_slot(client, monkeypatch, caplog):
    original = Generation.step
    calls = 0

    def fail_on_second(self):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("private-prompt-or-secret")
        return original(self)

    monkeypatch.setattr(Generation, "step", fail_on_second)
    response = client.post("/v1/messages", headers=HEADERS, json={**BASE, "stream": True})
    events = sse_events(response)
    assert events[-1]["type"] == "error" and events[-1]["error"]["type"] == "api_error"
    assert "private-prompt-or-secret" not in response.text and "private-prompt-or-secret" not in caplog.text
    monkeypatch.setattr(Generation, "step", original)
    assert client.post("/v1/messages", headers=HEADERS, json=BASE).status_code == 200


def test_eos_and_context_stop_reasons_and_sampling(client):
    engine = client.app.state.engine
    with torch.no_grad():
        engine.model.tok_embed.weight[engine.eos_id].copy_(engine.model.tok_embed.weight[5] * 2)
    result = client.post("/v1/messages", headers=HEADERS, json=BASE).json()
    assert result["content"][0]["text"] == "" and result["stop_reason"] == "end_turn"
    assert result["usage"]["output_tokens"] == 1
    # Reset EOS and show context clipping and top-k=1 sampling are real.
    with torch.no_grad():
        engine.model.tok_embed.weight[engine.eos_id].zero_()
    long = {**BASE, "max_tokens": 1000, "temperature": 1, "top_k": 1, "top_p": 0.5}
    result = client.post("/v1/messages", headers=HEADERS, json=long).json()
    assert result["stop_reason"] == "model_context_window_exceeded"
    assert result["usage"] == {"input_tokens": 3, "output_tokens": 29}
    assert result["content"][0]["text"].split() == ["assistant"] * 29
    tiny_temperature = client.post("/v1/messages", headers=HEADERS,
                                   json={**BASE, "temperature": 5e-324}).json()
    assert tiny_temperature["content"][0]["text"] == "assistant assistant assistant assistant"
    too_long = {**BASE, "messages": [{"role": "user", "content": "hello " * 31}]}
    response = client.post("/v1/messages", headers=HEADERS, json=too_long)
    assert response.status_code == 400 and "context window" in response.json()["error"]["message"]


@pytest.mark.parametrize("patch", [
    {"model": "claude-sonnet"}, {"max_tokens": 0}, {"max_tokens": True}, {"stream": "true"},
    {"temperature": -1}, {"temperature": 2}, {"top_p": 1.1}, {"top_k": -1},
    {"stop_sequences": [""]}, {"messages": []},
    {"messages": [{"role": "system", "content": "hello"}]},
    {"messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]},
    {"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x"}]}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}]}]},
    {"messages": [{"role": "user", "content": "unknownword"}]},
    {"messages": [{"role": "user", "content": "<pad>"}]},
    {"system": "\ud800"}, {"unknown_feature": True}, {"thinking": {"type": "enabled"}},
    {"cache_control": {"type": "ephemeral"}},
])
def test_invalid_or_unsupported_requests_never_generate(client, patch):
    # ensure_ascii also allows testing an escaped, invalid surrogate over HTTP.
    response = client.post("/v1/messages", headers={**HEADERS, "Content-Type": "application/json"},
                           content=json.dumps({**BASE, **patch}, ensure_ascii=True))
    assert response.status_code in (400, 404)
    assert response.json()["type"] == "error"
    assert response.json()["error"]["type"] in ("invalid_request_error", "not_found_error")
    assert KEY not in response.text


@pytest.mark.parametrize(("normalizer", "content"), [
    (normalizers.Replace("!", ""), "he!llo"),
    (normalizers.Replace("X", ""), "heXllo"),
    (normalizers.Lowercase(), "HELLO"),
])
@pytest.mark.parametrize("location", ["user", "system", "assistant"])
def test_lossy_normalizer_is_rejected_even_when_offsets_cover_input(client, monkeypatch, normalizer, content, location):
    engine = client.app.state.engine
    engine.tokenizer.normalizer = normalizer
    payload = {**BASE, "messages": [{"role": "user", "content": content if location == "user" else "hello"}]}
    if location == "system":
        payload["system"] = content
    elif location == "assistant":
        payload["messages"].append({"role": "assistant", "content": content})
    prompt = render_prompt(MessagesRequest.model_validate(payload))
    encoding = engine.tokenizer.encode(prompt, add_special_tokens=False)
    covered = {i for start, end in encoding.offsets for i in range(start, end)}
    # These are deliberately cases that defeat both the old offset-only check
    # and unknown-token detection.
    assert all(char.isspace() or i in covered for i, char in enumerate(prompt))
    assert not engine.special_ids.intersection(encoding.ids)
    monkeypatch.setattr(engine, "begin", lambda _: pytest.fail("lossy input reached inference"))
    for streaming in (False, True):
        response = client.post("/v1/messages", headers=HEADERS, json={**payload, "stream": streaming})
        assert response.status_code == 400
        assert "non-whitespace" in response.json()["error"]["message"]
        assert content not in response.text


def test_legacy_tokenizer_whitespace_is_not_lossless():
    tokenizer = Tokenizer.from_file("datasets/processed/tokenizer.json")
    engine = SimpleNamespace(tokenizer=tokenizer, context_length=128,
                             special_ids={tokenizer.token_to_id(token) for token in ("</s>", "<pad>", "<unk>")})
    def prepare(content):
        payload = {**BASE, "messages": [{"role": "user", "content": content}]}
        return NativeModel.prepare(engine, MessagesRequest.model_validate(payload))
    # Different accepted inputs can produce identical model IDs despite the
    # non-whitespace round-trip check; this is not lossless chat serialization.
    assert prepare("ll").ids == prepare("l l").ids
    for content in ("heLlo", "hÉllo", "hello😀", "hel\u200db", "hello!", "he\u0301llo"):
        with pytest.raises(InputError):
            prepare(content)


def test_tools_and_agent_approval_remain_disabled(client, monkeypatch, tmp_path):
    assert agent_config.AGENT_AUTONOMOUS_EXECUTION is False
    monkeypatch.setattr(ApprovalSystem, "request_approval", lambda *a, **k: pytest.fail("gateway must not invoke approval"))
    files_before = {p.name for p in tmp_path.iterdir()}
    payload = {**BASE, "tools": [{"name": "write_file", "input_schema": {"type": "object"}}]}
    result = client.post("/v1/messages", headers=HEADERS, json=payload)
    assert result.status_code == 400 and "Tool use" in result.json()["error"]["message"]
    assert client.post("/v1/messages", headers=HEADERS,
                       json={**BASE, "tool_choice": {"type": "any"}}).status_code == 400
    assert {p.name for p in tmp_path.iterdir()} == files_before


def test_strict_json_content_type_and_body_limit(client):
    endpoint = "/v1/messages"
    assert client.post(endpoint, headers=HEADERS, content="not json").status_code == 415
    headers = {**HEADERS, "content-type": "application/json"}
    for raw in ('{"model":"veyra-prime","model":"other"}', '{"x":NaN}', '[1,2]', '{'):
        response = client.post(endpoint, headers=headers, content=raw)
        assert response.status_code == 400 and response.json()["type"] == "error"
    assert client.post(endpoint, headers=headers, content=b"x" * (MAX_BODY_BYTES + 1)).status_code == 413
    chunks = iter([b"x" * (MAX_BODY_BYTES // 2 + 1), b"x" * (MAX_BODY_BYTES // 2 + 1)])
    assert client.post(endpoint, headers=headers, content=chunks).status_code == 413
    assert client.post(endpoint, headers={**headers, "anthropic-version": "1900-01-01"}, json=BASE).status_code == 400


def test_checkpoint_and_tokenizer_mismatch_fail_startup(assets, tmp_path):
    with pytest.raises(ModelLoadError, match="checkpoint not found"):
        NativeModel(GatewaySettings(api_key=KEY, checkpoint=tmp_path / "missing.pt", tokenizer=assets.tokenizer))
    with pytest.raises(ModelLoadError, match="tokenizer not found"):
        NativeModel(GatewaySettings(api_key=KEY, checkpoint=assets.checkpoint, tokenizer=tmp_path / "missing.json"))
    wrong = tmp_path / "wrong.json"
    document = json.loads(assets.tokenizer.read_text())
    a, b = document["model"]["vocab"]["hello"], document["model"]["vocab"]["world"]
    document["model"]["vocab"]["hello"], document["model"]["vocab"]["world"] = b, a
    wrong.write_text(json.dumps(document))
    with pytest.raises(ModelLoadError, match="tokenizer SHA-256"):
        NativeModel(GatewaySettings(api_key=KEY, checkpoint=assets.checkpoint, tokenizer=wrong))
    with pytest.raises(ModelLoadError, match="checkpoint SHA-256"):
        NativeModel(GatewaySettings(api_key=KEY, checkpoint=assets.checkpoint, tokenizer=assets.tokenizer,
                                    checkpoint_sha256="0" * 64))
    state = torch.load(assets.checkpoint, map_location="cpu", weights_only=True)
    state["tokenizer_sha256"] = tokenizer_sha256(wrong)
    del document["model"]["vocab"]["world"]
    wrong.write_text(json.dumps(document))
    state["tokenizer_sha256"] = tokenizer_sha256(wrong)
    torch.save(state, assets.checkpoint)
    with pytest.raises(ModelLoadError, match="vocabulary size"):
        NativeModel(GatewaySettings(api_key=KEY, checkpoint=assets.checkpoint, tokenizer=wrong))


def test_legacy_checkpoint_is_strict_and_path_only_identity_is_disclosed(assets):
    vocab = Tokenizer.from_file(str(assets.tokenizer)).get_vocab_size()
    model = VeyraPrime(Config(vocab_size=vocab, context_length=32, embed_dim=16,
                             num_layers=1, num_heads=2, hidden_dim=32, dropout=0))
    save_checkpoint(assets.checkpoint, model, None, 1, str(assets.tokenizer), vocab)
    loaded = NativeModel(assets)
    assert loaded.tokenizer_identity == "recorded_path_and_vocab_only"
    state = torch.load(assets.checkpoint, map_location="cpu", weights_only=True)
    state["model_state_dict"].pop("blocks.0.attn.qkv.weight")
    torch.save(state, assets.checkpoint)
    with pytest.raises(ModelLoadError, match="incomplete or incompatible"):
        NativeModel(assets)


def test_architecture_tied_weights_and_tokenizer_identity_fail_closed(assets, tmp_path):
    original = torch.load(assets.checkpoint, map_location="cpu", weights_only=True)
    state = dict(original)
    state["arch_version"] = "unknown-architecture"
    torch.save(state, assets.checkpoint)
    with pytest.raises(ModelLoadError, match="architecture"):
        NativeModel(assets)
    state = dict(original)
    state["model_state_dict"] = dict(original["model_state_dict"])
    state["model_state_dict"]["lm_head.weight"] = state["model_state_dict"]["lm_head.weight"].clone() + 1
    torch.save(state, assets.checkpoint)
    with pytest.raises(ModelLoadError, match="tied embedding"):
        NativeModel(assets)
    state = dict(original)
    state["tokenizer_sha256"] = None
    state["tokenizer_path"] = str(tmp_path / "different.json")
    torch.save(state, assets.checkpoint)
    with pytest.raises(ModelLoadError, match="recorded tokenizer path"):
        NativeModel(assets)


def _unsafe_checkpoint_side_effect(path):
    Path(path).write_text("not allowed")


class UnsafeCheckpointPayload:
    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return _unsafe_checkpoint_side_effect, (self.marker,)


def test_gateway_rejects_unsafe_pickle_without_executing(assets, tmp_path):
    state = torch.load(assets.checkpoint, map_location="cpu", weights_only=True)
    marker = tmp_path / "executed"
    state["extra"] = UnsafeCheckpointPayload(marker)
    torch.save(state, assets.checkpoint)
    with pytest.raises(ModelLoadError, match="unsafe Veyra checkpoint"):
        NativeModel(assets)
    assert not marker.exists()


@contextmanager
def live_gateway(app):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(.01)
        assert server.started
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        sock.close()
        assert not thread.is_alive()


def test_stream_is_incremental_over_real_http_and_busy_fails_closed(assets, monkeypatch):
    second_step, proceed = threading.Event(), threading.Event()
    original = Generation.step
    calls = 0
    lock = threading.Lock()

    def gated(self):
        nonlocal calls
        with lock:
            calls += 1
            current = calls
        if current == 2:
            second_step.set()
            if not proceed.wait(5):
                raise RuntimeError("test timed out")
        return original(self)

    monkeypatch.setattr(Generation, "step", gated)
    try:
        with live_gateway(create_app(assets)) as url, httpx.Client(base_url=url, timeout=6, trust_env=False) as network:
            with network.stream("POST", "/v1/messages", headers=HEADERS, json={**BASE, "stream": True}) as response:
                assert response.status_code == 200
                lines = response.iter_lines()
                for line in lines:
                    if line.startswith("data: ") and json.loads(line[6:])["type"] == "content_block_delta":
                        break
                assert second_step.wait(2) and not proceed.is_set()
                busy = network.post("/v1/messages", headers=HEADERS, json=BASE)
                assert busy.status_code == 429 and busy.json()["error"]["type"] == "rate_limit_error"
                proceed.set()
                assert any('"type":"message_stop"' in line for line in lines)
            assert network.post("/v1/messages", headers=HEADERS, json=BASE).status_code == 200
    finally:
        proceed.set()


def test_client_disconnect_releases_slot_only_after_inflight_step(assets, monkeypatch):
    entered, proceed = threading.Event(), threading.Event()
    original = Generation.step
    calls = 0

    def gated(self):
        nonlocal calls
        calls += 1
        if calls == 2:
            entered.set()
            if not proceed.wait(5):
                raise RuntimeError("test timed out")
        return original(self)

    monkeypatch.setattr(Generation, "step", gated)
    app = create_app(assets)
    with live_gateway(app) as url, httpx.Client(base_url=url, timeout=6, trust_env=False) as network:
        try:
            with network.stream("POST", "/v1/messages", headers=HEADERS, json={**BASE, "stream": True}) as response:
                for line in response.iter_lines():
                    if line.startswith("data: ") and json.loads(line[6:])["type"] == "content_block_delta":
                        break
                assert entered.wait(2)
                response.close()
                assert app.state.slot.value == 0  # in-flight model step still owns the slot
            proceed.set()
            deadline = time.monotonic() + 5
            while app.state.slot.value == 0 and time.monotonic() < deadline:
                time.sleep(.01)
            assert app.state.slot.value == 1
            assert network.post("/v1/messages", headers=HEADERS, json=BASE).status_code == 200
        finally:
            proceed.set()


def test_anthropic_python_sdk_over_gateway(assets):
    anthropic = pytest.importorskip("anthropic")
    with live_gateway(create_app(assets)) as url, httpx.Client(trust_env=False, timeout=10) as transport:
        sdk = anthropic.Anthropic(auth_token=KEY, base_url=url, http_client=transport, max_retries=0)
        models = sdk.models.list()
        assert models.data[0].id == "veyra-prime"
        message = sdk.messages.create(model="veyra-prime", max_tokens=4, temperature=0,
                                      messages=[{"role": "user", "content": "hello"}])
        assert message.content[0].text == "assistant assistant assistant assistant"
        assert message.usage.input_tokens == 3 and message.usage.output_tokens == 4
        with sdk.messages.stream(model="veyra-prime", max_tokens=4, temperature=0,
                                 messages=[{"role": "user", "content": "hello"}]) as stream:
            chunks = list(stream.text_stream)
            final = stream.get_final_message()
        assert "".join(chunks) == message.content[0].text
        assert final.usage.output_tokens == 4 and final.stop_reason == "max_tokens"


@pytest.mark.parametrize("checkpoint,identity", [
    ("checkpoints/checkpoint_final.pt", "recorded_path_and_vocab_only"),
    ("checkpoints/veyra010_v2_smoke/checkpoint_final.pt", "sha256_verified"),
])
def test_real_local_checkpoint_when_present(checkpoint, identity):
    # Ignored local weights are optional and are never downloaded by this test.
    if not Path(checkpoint).is_file():
        pytest.skip("local native checkpoint is not present")
    settings = GatewaySettings(api_key=KEY, checkpoint=Path(checkpoint))
    with TestClient(create_app(settings), base_url="http://127.0.0.1:8001",
                    client=("127.0.0.1", 50000)) as c:
        assert c.app.state.engine.tokenizer_identity == identity
        response = c.post("/v1/messages", headers=HEADERS, json=BASE)
        assert response.status_code == 200 and response.json()["usage"]["output_tokens"] >= 1
        stream = c.post("/v1/messages", headers=HEADERS, json={**BASE, "stream": True})
        events = sse_events(stream)
        assert events[0]["type"] == "message_start" and events[-1]["type"] == "message_stop"
        # Greedy decode through the same checkpoint must agree in both modes.
        text = "".join(e["delta"]["text"] for e in events if e["type"] == "content_block_delta")
        assert text == response.json()["content"][0]["text"]
        bad_chars = c.post("/v1/messages", headers=HEADERS,
                           json={**BASE, "messages": [{"role": "user", "content": "Hello!"}]})
        assert bad_chars.status_code == 400
