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
