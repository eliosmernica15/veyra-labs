# Veyra API Reference (`services/api/main.py`)

## Authentication, Rate Limiting & Host Policy
- **Default Bind**: `127.0.0.1:8000` (`VEYRA_API_HOST`, `VEYRA_API_PORT`).
- **Authentication**: Set `VEYRA_API_KEY=<secret>` to require `Authorization: Bearer <secret>` (verified with `secrets.compare_digest` via `Depends(verify_api_key)`).
- **Rate Limiting**: `VEYRA_RATE_LIMIT` requests/minute per client IP (returns `429 Too Many Requests`).
- **Payload Caps**: `VEYRA_MAX_REQUEST_SIZE` (`1 MiB` default, returns `413`), `VEYRA_MAX_RESPONSE_SIZE` (`10 MiB` default).

## Endpoints

| Method | Route | Description |
|---|---|---|
| `GET` | `/api/health` | Liveness probe + model lifecycle loaded flag |
| `GET` | `/api/system` | Platform, Python/PyTorch versions, and live `HardwareInspector` telemetry |
| `GET` | `/api/models` | Discoverable `.safetensors` and `.pt` checkpoints |
| `GET` | `/api/checkpoints` | Full metadata, architecture version, exact parameter count, and status per checkpoint |
| `POST` | `/api/models/reload` | Reload singleton model lifecycle (optionally targeting `?checkpoint=...`) |
| `GET` | `/api/training/config` | Active batch size, learning rate, step count, and compute device |
| `GET` | `/api/experiments` | List formal runs recorded in SQLite `ExperimentTracker` |
| `POST` | `/api/generate` | Cached autoregressive generation with optional live layer-norm & head-entropy capture (`inspect_activations=true`) |
| `POST` | `/api/generate/stream` | Server-Sent Events (`text/event-stream`) token-by-token streaming |
| `POST` | `/api/reasoning/verify` | Execute 8-stage `VeyraReasoningEngine` independent math/code/citation verification |
| `POST` | `/api/evaluate` | Evaluate active checkpoint on held-out dataset and persist `runs/evaluation_result.json` |
| `GET` | `/api/evaluations` | Return latest checkpoint evaluation and multi-model `benchmark_comparison.json` |
| `GET` | `/api/studio/overview` | Consolidated verified telemetry payload for all 23 sections of 3D Veyra Studio |
| `POST` | `/api/rag/query` | Hybrid BM25 + dense vector retrieval with RRF reranking and citation verification |
| `POST` | `/api/code/search` | Multi-language AST/symbol repository search (`VeyraCodeAnalyzer`) |
| `POST` | `/api/code/scan` | Static bug and security vulnerability scan |
| `WS` | `/ws/studio` | Real-time WebSocket system & architecture telemetry stream |

- `GET /api/health` — Service status
- `GET /api/system` — Hardware / environment info
- `GET /api/models` — Available checkpoints
- `GET /api/checkpoints` — Checkpoint list with metadata
- `GET /api/training/config` — Active training settings
- `POST /api/training/prepare-data` — Not implemented (use CLI scripts directly)
- `POST /api/training/runs` — Create a bounded local training job
- `GET /api/training/runs` — List the latest 100 persisted jobs
- `GET /api/training/{run_id}` — Job status and lifecycle timestamps
- `GET /api/training/{run_id}/logs` — Bounded log tail
- `POST /api/training/{run_id}/cancel` — Cancel a job supervised by this API process
- `POST /api/generate` — Text generation with checkpoint
- `POST /api/evaluate` — Evaluate the latest checkpoint and persist the result
- `GET /api/evaluations` — Latest 100 persisted evaluation results
- `GET /api/knowledge/documents` — Local source and review inventory
- `POST /api/knowledge/documents` — Add a provenance-labeled document
- `POST /api/knowledge/documents/{source_id}/review` — Record human review status
- `GET /api/knowledge/search?q=...&limit=5` — Search approved local documents
- `DELETE /api/knowledge/documents/{source_id}` — Remove a local source and chunks
- `GET /v1/backends` — List explicitly configured optional inference backends
- `POST /v1/backends/{backend_id}/completions` — Invoke a selected backend

Request/response formats are Pydantic-validated.

## Authentication and binding

The service binds to loopback by default. Set `VEYRA_API_KEY` to require
`Authorization: Bearer <key>` on the `/v1` routes and the legacy
`/api/system`, `/api/models`, `/api/checkpoints`, `/api/training/config`,
`/api/training/runs`, `/api/training/{run_id}`, `/api/training/{run_id}/logs`,
`/api/training/{run_id}/cancel`, `/api/generate`, `/api/evaluate`, and
`/api/evaluations` routes, and all `/api/knowledge` routes. Authenticated
requests use the existing per-IP rate limit.

Role-scoped API credentials can be supplied through `VEYRA_API_PRINCIPALS`, a
JSON object keyed by lowercase SHA-256 fingerprints of bearer tokens, with
values shaped as `{"tenant_id":"team-a","roles":["reader"]}`. Supported roles
are `admin`, `reader`, `trainer`, `evaluator`, and `knowledge_editor`.
Authorization maps route/method pairs to permissions; unrecognized mutations
are admin-only. The legacy `VEYRA_API_KEY` maps to the single tenant selected by
`VEYRA_TENANT_ID` (default `local`) with the `admin` role. When principals are
configured, every key must belong to the same tenant: multi-tenant access is
explicitly rejected because shared checkpoint, dataset, and model artifact
state is not yet isolated. Job/evaluation rows are tenant-filtered, legacy
rows are retained under `legacy-unassigned`, and retrieval uses a separate
SQLite database per tenant. The former shared retrieval database is left
untouched and is not exposed as a tenant index. Do not treat role-scoped
credentials as multi-tenant service readiness.

Set `VEYRA_ENV=production` to enable fail-fast startup checks. Production
requires an API key of at least 32 bytes, explicit non-wildcard CORS origins
and trusted hosts, and positive request, response, and rate limits. This is
configuration validation, not a substitute for TLS termination, a shared
rate-limit service, tenant isolation, or a production deployment review.

The module entry point reads `VEYRA_API_HOST` and `VEYRA_API_PORT`. A
non-loopback host requires `VEYRA_API_KEY`; do not expose the service to a
network without configuring authentication. Protected API routes reject
non-loopback requests when no key is configured, including when the app is
started through another ASGI server.

Studio reads its backend URL from `VEYRA_API_URL` (default
`http://127.0.0.1:8000`) and sends `VEYRA_API_KEY` from its environment or the
Streamlit secret `veyra_api_key` (also accepted: `VEYRA_API_KEY`). Use HTTPS
for remote API URLs. Keep
`.streamlit/secrets.toml` out of version control.

## Local training jobs

Create a job with `POST /api/training/runs`, for example
`{"steps": 20, "batch_size": 4}`. Both fields must be positive; `steps` is
limited to 100 and `batch_size` to 8. The response is HTTP 202 and contains
the job record:

```json
{"id":"<run_id>","status":"running","steps":20,"batch_size":4,
 "created_at":"<timestamp>","started_at":"<timestamp>","finished_at":null,
 "exit_code":null,"error":null}
```

`GET /api/training/runs` returns `{"runs":[<job record>, ...]}` (latest 100).
`GET /api/training/{run_id}` returns one job record or 404.
`GET /api/training/{run_id}/logs` returns
`{"run_id":"<run_id>","logs":"<tail text>","truncated":false}`; the response
includes at most the last 64 KiB. `POST /api/training/{run_id}/cancel` returns
the updated job record; it only signals a process launched by this API
instance. A concurrent local job is rejected with 409, invalid limits with
422, and an unavailable fixed dataset with 503.
Lifecycle statuses are `starting`, `running`, `cancelling`, `completed`,
`failed`, `cancelled`, and `interrupted`.

Jobs are stored in SQLite at `runs/veyra_state.sqlite3` by default; set
`VEYRA_STATE_DB` to choose another database file (relative paths are rooted at
the repository). Job output and logs stay under
`runs/training_jobs/<run_id>/`. The API launches only
`sys.executable -m ml.training.train_loop` with the repository's fixed
`datasets/processed/train.pt`; model configuration is inferred by that existing
trainer from the dataset. Clients cannot select an executable, dataset, config,
or output path. Jobs are local only; remote compute is disabled.

On API startup, jobs left in a non-terminal state by a previous process are
marked `interrupted`, not reported as running. The API does not signal persisted
PIDs during recovery, so a child may outlive an abruptly terminated API process;
restart recovery does not supervise or cancel it. Run a single API process for
job lifecycle management; multi-worker coordination is not implemented. Run
history and checkpoint output are retained without automatic cleanup.

`scripts/backup_state.py` can snapshot the API's SQLite databases (including
tenant retrieval databases) with SQLite's online backup API and a SHA-256
manifest. For example:

```powershell
py -3.11 scripts/backup_state.py backup --source-root . --output C:\backups\veyra-state
py -3.11 scripts/backup_state.py restore --backup C:\backups\veyra-state --destination-root C:\restore\veyra-state
```

Restore verifies each database and writes only to a new destination; it never
overwrites existing files. This covers SQLite state only, not checkpoints,
datasets, secrets, or full application disaster recovery. Store backups in
access-controlled storage and verify recovery procedures for the deployment.

## Evaluation history

Each successful `POST /api/evaluate` returns the measured evaluation result
with a persistent `id` and `created_at` timestamp. `GET /api/evaluations`
returns `{"results":[...]}` ordered newest first, retaining at most 100 records
in the local state database. Perplexity is `null` with
`perplexity_status="omitted_for_numerical_safety"` when the measured loss is
too large for the configured safe calculation threshold.

## Context and usage reporting

The Veyra completion and chat endpoints reject requests whose input plus requested
output exceeds the loaded checkpoint's context limit. Their responses include a
`context` object with the configured limit, input and retained-input token counts,
whether truncation occurred, retrieval and memory-compression indicators, the
requested output limit, and the remaining context budget. Streaming responses
include the same context and token-usage data in the final SSE event.
Usage counts a sampled end-of-sequence token even though it is not included in
the returned text.

The legacy `POST /api/generate` endpoint also reports context metadata and rejects
requests that exceed the checkpoint limit. Its `usage` object reports the actual
input and generated token counts from model token IDs; a generated end-of-sequence
token is included in `output_tokens`. Retrieval can be opted into on this
endpoint; memory compression is unavailable and its indicator remains `false`.

Measure native forward-pass context locally with
`python scripts/benchmark_context.py --checkpoint <checkpoint.pt> --tokenizer <tokenizer.json>`.
The harness verifies available tokenizer fingerprints, rejects lengths above
the checkpoint limit or its 4096-token default safety cap, and reports the
actual processed-token count and elapsed time. Historical pairs without a
fingerprint require the explicit `--allow-unverified-tokenizer` option. Results
are evidence only for the measured checkpoint, tokenizer, hardware, and lengths;
they do not establish generation quality or a million-token capability.

The local keyword knowledge index is documented in [RETRIEVAL.md](RETRIEVAL.md).
Search returns source attribution and labels matches `retrieved_unverified`;
`POST /api/generate` can opt in to adding approved excerpts and includes their
source IDs/hashes in its response. Retrieved material is not independently
verified. Review status is an operator-entered declaration, not legal clearance.
The v1 completion/streaming endpoints and optional external backend calls do not
use retrieval.

## Optional inference backends

The native Veyra checkpoint remains the default. An optional OpenAI-compatible
backend is disabled unless `VEYRA_OPENAI_COMPATIBLE_URL` and
`VEYRA_OPENAI_COMPATIBLE_MODEL` are configured. Optional settings are
`VEYRA_OPENAI_COMPATIBLE_ID` and `VEYRA_OPENAI_COMPATIBLE_API_KEY`. Remote URLs
must use HTTPS; loopback URLs may use HTTP. Provider redirects are not followed.

`GET /v1/backends` reports the configured provider and whether it is local.
Call `POST /v1/backends/{backend_id}/completions` to explicitly select it. For
non-loopback providers, the request must include
`"confirm_remote_data_transfer": true`; otherwise it is rejected before the
prompt is sent. The response identifies the configured backend and discloses
the target host. Provider usage is not reported by this adapter and is returned
as `usage: null`; external charges, data handling, and provider-side retention
are controlled by the configured service and must be checked before use.
Streaming and model routing are not implemented for optional backends.

These are checkpoint limits, not claims of long-context capability. The context
limit reflects the loaded model configuration; this checkout's preserved
checkpoints have a limit of 128 tokens.
