# Soren WP30 — ASCEND-6 legacy API drift repair

Work package: **WP30 (legacy API drift repair — `test_ascend6_api.py`)**
Worktree: `C:\Users\Admin\AppData\Local\Temp\opencode\wt-ascendapi`
Branch: `feature/soren-wp30-ascend-api`
Interpreter: `C:\Users\Admin\AppData\Local\Temp\opencode\soren-venv\Scripts\python`
Environment: `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, Windows 11 (win32), no network in tests.

## What was repaired

The ASCEND-6 legacy `/api` surface documented in `docs/ASCEND6_FINAL_REPORT.md`
and exercised by `tests/integration/test_ascend6_api.py` was dropped when
`services/api/main.py` was rewritten for the Soren model platform. It is now
restored on top of the current file, with **no route removed** and no `/v1`,
`/api/v2` or `/admin` route changed:

- Module-level `_retrieval_engine` and `_get_retrieval()` (lazy
  `ml.retrieval.engine.RetrievalEngine`), so tests and callers can inject an
  engine via `monkeypatch.setattr(api, "_retrieval_engine", ...)`.
- Provenance-aware `POST /api/chat`: delegates to `ml.model_router.router.ModelRouter`
  and returns the router's `answer` key together with `channel`, `result`, and
  `route` (`planned_primary` / `executed_primary` / `provenance`). The optional
  native generation callable is resolved through `_model_service` (an approved
  registry record with a loaded backend); when none is loaded the router reports
  "no generation backend loaded" instead of scanning checkpoint directories.
- Tool and validation endpoints: `/api/math/solve`, `/api/science/solve`,
  `/api/science/compute`, `/api/code/run`, `/api/spatial/mesh`,
  `/api/spatial/export`, `/api/spatial/scripts`, `/api/cad/build`,
  `/api/multimodal/image`, `/api/multimodal/audio`, plus `/api/registry`,
  `/api/foundations`, `/api/hardware`, `/api/benchmarks/math`,
  `/api/benchmarks/consistency`, `/api/mcp/tools`, `/api/mcp/call`.
- Consent-gated memory endpoints: `/api/memory` (POST/GET/DELETE) and
  `/api/memory/search`, with explicit `consent` required for user-scope writes,
  owner-scoped queries, and 422 validation on empty `owner_id`.
- Attributed retrieval endpoints: `/api/retrieval/ingest` and
  `/api/retrieval/search` with span citations, source SHA-256, contradiction
  detection, and 422 validation for text/query/limit.
- Opt-in orchestrator checkpoints: `/api/orchestrator/plan`,
  `/api/orchestrator/run`, `/api/orchestrator/resume`, with secret detection on
  checkpoint save, `confirm_resume=True` requirement, path traversal rejection,
  and owner-scoped memory re-query on resume.

### Security and design invariants preserved

- Every restored endpoint depends on the centralized `verify_api_key`
  (never the weaker legacy `require_key_if_configured`): rate limiting,
  loopback-only anonymous local dev, `VEYRA_API_KEY` /
  `VEYRA_API_PRINCIPALS` verification, and `required_permission` role checks.
  Setting `API_KEY` returns 401 on `/api/chat` and `/api/memory` without a
  valid Bearer token.
- Strict Pydantic/HTTP validation is retained (400 on malformed science params,
  extreme algebra, unsafe CAD boolean coercion; 422 on out-of-range sizes,
  invalid primitives, empty `owner_id`, bad retrieval payloads).
- The WP03 registry-backed `/v1` model service is untouched: no `/v1/completions`,
  `/v1/health`, or `/v1/status` route, and no "newest `.pt`" fallback in
  `/api/chat` native generation or `/api/benchmarks/consistency`.
- `CORS_ALLOW_ORIGINS` middleware now also advertises `DELETE` (used by
  `/api/memory`); allowlists, trusted hosts, request size limits and
  `RUNTIME_ENVIRONMENT` validation are unchanged.

## Test counts

Requested command:

```
pytest tests/integration/test_ascend6_api.py tests/integration/test_api.py tests/integration/test_soren_api.py tests/integration/test_soren_admin_api.py tests/integration/test_soren_playground_e2e.py -q
```

| Run | Result |
|---|---|
| Before | **21 failed, 57 passed** (8 in `test_ascend6_api.py`, 13 in `test_api.py`) |
| After | **13 failed, 65 passed** (`test_ascend6_api.py`: **8 passed**; remaining 13 are the `/v1` conflicts below) |

No previously passing test regressed; the 8 additional passes are exactly the
8 fewer failures in `test_ascend6_api.py`.

Additional regression checks (all pass):

- `tests/integration/test_ascend6_api.py`, `tests/integration/test_api_legacy_security.py`,
  `tests/unit/test_api_auth.py`, `tests/unit/test_api_backends.py`,
  `tests/unit/test_ascend6_foundation_router.py`: **35 passed**.
- Full suite (`pytest tests agent/tests --continue-on-collection-errors -q`):
  **25 failed, 899 passed, 17 skipped** (checkpoint 4 baseline: 39 failed,
  885 passed; 14 more passes, 14 fewer failures, no new failures).

## Remaining failures: documented design conflicts

All 13 remaining failures in the requested command are in
`tests/integration/test_api.py` and were already failing before this work
package. They are the pre-WP03 `/v1` checkpoint-identity tests that conflict
with the current registry-backed `/v1` model-service design (no `/v1/completions`,
`/v1/health` or `/v1/status`; model identity never derived from checkpoint
mtime). They are catalogued individually in
[`SOREN_LEGACY_API_TRIAGE.md`](SOREN_LEGACY_API_TRIAGE.md) and were deliberately
not "fixed" by weakening `/v1`.

Other full-suite failures (claude gateway launcher timeout, Studio approval
source check, agent-loop authorization aliases, training validation, Windows
symlink privileges, HMAC re-request semantics) are outside the API scope and
unchanged by this work package.

## Files changed

- `services/api/main.py` — restored the legacy ASCEND-6 endpoints and
  `_retrieval_engine`, integrated with current auth and the registry-backed
  `/v1` design.
- `docs/SOREN_ASCEND_API_TRIAGE.md` — this report.

No supporting modules needed changes; no tests were modified, skipped or weakened.

## Blockers

None. Push to `origin feature/soren-wp30-ascend-api` completed.
