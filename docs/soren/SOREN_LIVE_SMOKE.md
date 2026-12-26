# Soren live HTTP server smoke test (WP43)

`tests/integration/test_soren_live_server.py` complements the `TestClient`
version in `tests/integration/test_soren_playground_e2e.py` (WP22) with a
**real HTTP server**: it starts an actual uvicorn process, binds it only to
`127.0.0.1` on an ephemeral port, and talks to it over real TCP sockets.
No `TestClient`, no in-process transport shim, no external network.

## What was run

- **Server form used: uvicorn subprocess** (not an in-process
  `uvicorn.Server` thread). The module-scoped `live_server` fixture writes
  a small runner script into the pytest tmp dir and launches it with the
  test interpreter (`sys.executable`). The runner rebuilds the tmp
  registry from disk, loads the exact checkpoint via
  `NativeVeyraBackend.from_record(...)`, attaches it to a `ModelService`,
  assigns that service to `services.api.main._model_service`, and calls
  `uvicorn.run(api.app, host="127.0.0.1", port=<ephemeral>)`.
- **Model fixture:** a tiny Veyra-007 checkpoint (1 layer, `embed_dim=32`,
  320-token BPE tokenizer, context length 64) saved with
  `save_safetensors_checkpoint`, registered as the single `validated`
  record `soren-tiny-v0.1-live-server` (display name `Soren`) in a tmp
  `ModelRegistry` with real weights/tokenizer/manifest hashes and the
  `default_release` alias set. The model is random-initialised and then
  briefly trained (240 CPU steps on four canned instruction pairs, the
  same fixture shape as WP22) solely so greedy decoding emits readable
  text instead of only whitespace/special tokens.
- **Clients:** `httpx` for the direct HTTP assertions (real TCP);
  `apps/studio/api_client.py` (`list_models`) with `VEYRA_API_URL` pointed at the
  live `http://127.0.0.1:<port>` base URL for the Studio-client assertion
  (real `requests` call, no shim).
- **Environment:** loopback only (`127.0.0.1`, ephemeral port chosen by
  binding port 0). `VEYRA_API_KEY`/`VEYRA_API_PRINCIPALS` are stripped for
  the child, so authentication follows the API's unauthenticated-loopback
  path; `OMP_NUM_THREADS`/`MKL_NUM_THREADS` are set to `2`; the child
  state DB lives in the tmp dir. Nothing binds a non-loopback interface
  and nothing reaches an external network.
- **Teardown:** in the fixture `finally` block the child is terminated
  (killed only if terminate times out), waited on, and the fixture asserts
  the process has exited and the port no longer accepts connections. A
  post-run process check on the development machine found no remaining
  `live_server_runner` process.

Reproduce with:

```powershell
$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'
<soren-venv>\Scripts\python -m pytest tests/integration/test_soren_live_server.py -v
```

## Exact results

Run on 2026-12-26 with the soren venv interpreter (Python 3.11.9,
httpx 0.28.1, uvicorn 0.58.0, fastapi 0.168.4, torch 2.14.1+cpu),
branch `feature/soren-wp43-live-server` from master `78541a2`:

```text
6 passed in 53.74s
```

The file was run a second time immediately afterwards to check for
port/process flakiness: `6 passed in 51.55s` again, with no orphan
server process left behind.

| Test | Real-HTTP assertion | Result |
|---|---|---|
| `test_health_live_and_ready_reflect_loaded_backend` | `GET /health/live` → 200 `{"status": "alive", ...}`; `GET /health/ready` → 200, `status=ready`, `catalog_size=1`, `default_model_id=soren-tiny-v0.1-live-server`, one backend with `loaded=true`, `ready=true` | passed |
| `test_v1_models_exposes_exactly_the_soren_entry_truthfully` | `GET /v1/models` → exactly the Soren entry; `display_name=Soren`, `status=validated`, `parameter_count` equals the fixture model's count, `context_length=64`, revision/license/backend flags truthful | passed |
| `test_chat_completion_non_streaming_over_real_http` | `POST /v1/chat/completions` (temperature 0, `max_tokens=6`) → 200, `model` matches the requested id, non-empty content, `prompt_tokens > 0`, `1 <= completion_tokens <= 6`, `total = prompt + completion` | passed |
| `test_chat_completion_streaming_sse_over_real_http` | `stream=true` → 200 `text/event-stream`, SSE chunks parse as `chat.completion.chunk` with one id, concatenated delta content is non-empty and **equals** the non-streaming greedy baseline, final chunk carries `finish_reason` + usage, body ends with `data: [DONE]` | passed |
| `test_unknown_model_context_overflow_and_malformed_json` | unknown model → 404 (chat and model detail); prompt + output over the 64-token context → 422; malformed JSON body → 422 | passed |
| `test_studio_api_client_list_models_against_live_server` | `api_client.list_models()` against the live base URL → `default_model_id` and the single Soren catalog entry | passed |

No production bug was exposed by the live run (server startup, routing,
JSON validation errors, context-overflow mapping, and SSE streaming flush
all behaved as designed over real HTTP), so **no production code was
changed** for WP43 — only the new test and this document were added.

## Explicit non-claims

- **No quality claim.** The tiny fixture checkpoint (random-initialised,
  briefly trained on four canned pairs) proves only the transport and
  serving path: catalog → backend → generation → HTTP/SSE response. Its
  output text is not evidence of model quality, capability, or training
  success, and must not be cited as such.
- **Not production serving.** This smoke test does not deploy anything.
  Production serving still needs a `Dockerfile.serve` deployment (pinned
  base image, non-root user, secrets supplied at runtime, a real
  validated registry release) and GPU hardware for real workloads, plus
  configured API keys/principals, trusted hosts/CORS for the actual
  network, TLS/reverse-proxy termination, and operational monitoring.
  None of that is exercised here: the bind is loopback-only and
  authentication is the unauthenticated-loopback path.
- **Not a load/soak test.** Requests are sequential, single-client, and
  a handful per run. Concurrency, throughput, long-stream behaviour,
  memory growth, and behaviour under a non-loopback or proxied
  deployment are not covered.
- **Readiness is only observed in the loaded state.** The runner loads
  the backend before uvicorn starts accepting connections, so the test
  asserts `/health/ready` returning 200 with the loaded backend; the
  pre-load 503 path is covered by the existing `TestClient` suite, not
  by a live reload here.
