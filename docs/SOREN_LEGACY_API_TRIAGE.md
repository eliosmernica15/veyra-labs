# Soren WP18 - Legacy API triage

Work package: **WP18 (legacy API compatibility repair)**
Worktree: `C:\Users\Admin\AppData\Local\Temp\opencode\wt-legacyapi`
Branch: `feature/soren-wp18-legacy-api`
Interpreter: `C:\Users\Admin\AppData\Local\Temp\opencode\soren-venv\Scripts\python`
Environment: `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, Windows 11 (win32), no network in tests.

## What was repaired

The legacy `/api` surface that `tests/integration/test_api.py` and
`tests/integration/test_api_legacy_security.py` target existed at commit
`b17a9b1` (an ancestor of this branch) and was dropped when `services/api/main.py`
was later rewritten. It was restored on top of the current file, without
removing any route:

- `RUNTIME_ENVIRONMENT` + `validate_runtime_configuration()` (production
  rejects weak `VEYRA_API_KEY`, wildcard CORS/hosts, bad limits).
- Principal-aware `verify_api_key`: hashed `VEYRA_API_PRINCIPALS` credentials,
  tenant in `request.state.principal`, and centralized role permissions
  (`services/api/auth.py`).
- `_training_jobs` / `_evaluation_runs` module objects, the persistent
  `/api/training/runs`, `/api/training/{run_id}`, `/logs`, `/cancel` routes and
  the persisted `/api/evaluate` + `/api/evaluations` history.
- `_load_checkpoint_tokenizer()` (tokenizer identity + SHA-256 fingerprint
  checks, release-manifest support) and the artifact-aware model lifecycle.
- Reviewed-retrieval generation in `/api/generate` (`use_retrieval`,
  `search_approved_documents`, bounded prompt composition, attribution and
  context metadata).
- The local knowledge router (`/api/knowledge/...`) and the training/evaluation
  tenant isolation it shares.
- `TrainingJobManager` is again a module-level name of `services.api.main`, and
  `_validate_server_bind()` refuses a non-loopback bind without
  `VEYRA_API_KEY` (RuntimeError naming the variable); `verify_api_key` refuses
  non-loopback requests with a 503 when no authentication is configured. The
  default bind stays loopback and `uvicorn.run` uses `API_HOST`.

One supporting regression was fixed outside `main.py`:
`ml/retrieval/__init__.py` had started exporting the newer RAG chunk as
`RetrievedChunk`, shadowing the document-index chunk that the legacy API (and
`services/api/knowledge.py`) uses. The historical name is restored and the RAG
chunk remains importable as `RagChunk`.

## Test counts

Requested command:

```
pytest tests/integration/test_api.py tests/integration/test_soren_api.py tests/unit/test_api_backends.py tests/unit/test_api_auth.py -q
```

| Run | Result |
|---|---|
| Before | **25 failed, 37 passed** |
| After | **13 failed, 49 passed** |

`tests/integration/test_api_legacy_security.py` (Security regression workflow):
**3 failed, 4 passed** before, **7 passed** after.

Full suite (`pytest tests agent/tests --continue-on-collection-errors -q`):

| Run | Failed | Passed | Skipped | Errors |
|---|---:|---:|---:|---:|
| Branch baseline | 93 | 714 | 17 | 37 |
| After WP18 | **76** | **731** | 17 | 37 |

No previously passing test regressed; the 17 additional passes are exactly the
17 fewer failures.

## Remaining test_api.py failures: documented design conflicts

All 13 remaining failures exercise the **pre-WP03 `/v1` surface**. The `/v1`
namespace is now owned by the Soren model service (WP03): model identity comes
only from the approved registry (`_model_service`), there is no checkpoint
directory scan and no implicit "newest `.pt`" fallback, and a backend must be
explicitly attached and loaded before anything is served. These tests
(`install_fake_checkpoint`, mtime-selected checkpoint, raw `FakeModel`/
`FakeTokenizer`) demand the opposite contract, so they were **not**
implemented. Re-adding those routes would create a second inference path that
bypasses the registry deploy guard and could serve unapproved weights, which
would weaken the final design.

| Test | Legacy behavior demanded | Conflict with the final `/v1` design |
|---|---|---|
| `test_v1_health_and_models_use_checkpoint_identity` | `/v1/health` and `/v1/models` report the newest checkpoint on disk (id, step, `capability_status`) | `/v1/models` is the registry catalog; `/v1/health` is not part of it. Checkpoint-directory identity is explicitly forbidden. |
| `test_v1_completion_real_generation_fixture` | `/v1/completions` generates from the newest checkpoint and returns `checkpoint_step`, legacy `context` | `/v1/completions` does not exist by design; `/v1/chat/completions` resolves through the registry, never the checkpoint directory. |
| `test_v1_completion_counts_eos_in_usage` | `/v1/completions` EOS accounting on the mtime-selected model | Same: requires the legacy completions route and checkpoint-selected model. |
| `test_v1_chat_completion_fixture` | `/v1/chat/completions` served by the newest checkpoint with legacy `context` fields | The current route requires an approved registry record and a loaded backend; no implicit checkpoint fallback. |
| `test_v1_completion_streaming_is_bounded_sse` | Streaming `/v1/completions` over the checkpoint model | Same: legacy completions route + checkpoint identity. |
| `test_v1_chat_completion_stream_reports_context_in_final_event` | Legacy chat streaming `usage`/`context` from the checkpoint tokenizer | Current streaming is registry/backend based and does not expose legacy checkpoint context. |
| `test_v1_validation_and_missing_model` | Empty prompt rejection and unknown-model 404 on `/v1/completions` | The route does not exist; validation of the legacy surface cannot be reproduced without re-adding it. |
| `test_v1_completion_context_limit_accepts_boundary_and_rejects_overflow` | Context boundary enforcement from the checkpoint `context_length` | Context limits now come from the registry record/backend metadata, not the checkpoint file. |
| `test_v1_missing_checkpoint_fails_clearly` | `/v1/models` returns 404 when `CHECKPOINT_DIR` is empty | Registry catalog intentionally does not depend on the checkpoint directory; an empty catalog is a valid 200 response. |
| `test_v1_status_reports_loaded_checkpoint` | `/v1/status` reports the loaded checkpoint and `streaming` flag | `/v1/status` reports checkpoint-mtime model identity, which the final design forbids. (Adding only this route would still not satisfy the checkpoint-identity contract.) |
| `test_v1_rejects_model_invalid_sampling[top_k-0]` | `/v1/completions` rejects `top_k=0` | Requires the legacy completions request model/route. |
| `test_v1_rejects_model_invalid_sampling[top_p-0]` | `/v1/completions` rejects `top_p=0` | Requires the legacy completions request model/route. |
| `test_v1_stop_sequence_truncates_safely` | Stop-sequence truncation on `/v1/completions` | Requires the legacy completions route and checkpoint model. |

These tests have been unchanged since `b17a9b1`, while the `/v1` surface was
replaced by WP03 afterwards. They are stale tests for a superseded contract, not
regressions in the current design. None of them was made to pass by weakening
authentication or validation.

## Other out-of-scope failures observed

- `tests/integration/test_ascend6_api.py` (8): routes from a different legacy
  main (`/api/chat`, `/api/memory`, `/api/orchestrator/*`, `/api/retrieval/*`,
  `_retrieval_engine`) that are not part of this work package.
- `tests/unit/test_stage_b_c_data.py` (1): masked instruction-training
  checkpoint fixture, unrelated to the API.
- `tests/unit/test_ascend5_security.py` (3): loop-authorization aliases,
  `weights_only` source check in `ml/training/checkpoint.py`, and Studio
  authorization source check - unrelated to this work package. The API
  localhost-bind check now passes.
- The pre-existing `test_claude_gateway.py` runtime errors (37) and the
  model-config/tokenizer failures listed in
  `docs/SOREN_BASELINE_REPAIR_REPORT.md` are unchanged.
