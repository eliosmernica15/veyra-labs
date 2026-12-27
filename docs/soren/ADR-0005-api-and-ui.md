# ADR-0005: API and Studio Playground integration

**Status:** accepted
**Date:** 2026-12-23

## Context

The FastAPI service (`services/api`) currently exposes legacy `/api/...` routes plus `/v1/backends`, and the Streamlit Studio Playground selects a backend from that list. Tests and clients already reference `/v1` chat routes that do not exist. The Soren experience must be added without breaking existing clients.

## Decision

- Add a versioned, OpenAI-compatible surface while keeping legacy routes:
  - `GET /v1/models`, `GET /v1/models/{model_id}`
  - `POST /v1/chat/completions` (non-stream and SSE stream)
  - `GET /health/live`, `GET /health/ready`
  - protected `POST /admin/models/{model_id}/activate`, `GET /admin/training/jobs`
- Model selection is explicit (`model`/`model_id`) and resolved **only** through the approved registry. No newest-mtime checkpoint selection. Mismatched tokenizer/manifest/config is rejected with 409/422.
- Backends implement one typed protocol: load/unload/health/ready/generate/generate_stream plus metadata (model ID, source, revision, context, license, local/remote).
- No silent fallback to random weights or unverified backends; unloaded models return 503.
- Studio Playground extends the existing app: API-driven model dropdown, streaming chat, session history, reset, per-backend generation controls, privacy consent for remote routes, and truthful labels.
- Display name is exactly `Soren`; `Soren - Latest` only when the catalog resolves it to the approved latest release; `Experimental` until release gates qualify a `Frontier` label. Frontier qualification requires predeclared benchmark thresholds plus independent review.

## Consequences

- Frontend does not need redeploying to add a model release; the catalog drives it.
- Existing `/api/generate` and `/api/v2/*` clients keep working until migrated.

## Admin routes

The admin/deployment surface is deliberately stricter than the public surface:

- `POST /admin/models/{model_id}/activate` (model IDs may contain `/`)
- `GET /admin/training/jobs`, `GET /admin/training/jobs/{job_id}`, `GET /admin/training/jobs/{job_id}/logs`

Authentication always applies: the existing `verify_api_key` dependency runs first
(rate limit + `VEYRA_API_KEY` check), then the principal/role model from
`services.api.auth` is consulted. When neither `VEYRA_API_KEY` nor
`VEYRA_API_PRINCIPALS` is configured the request is rejected with 401 instead of
falling back to anonymous local development, and a principal without the
`admin` role gets 403. Mutations additionally use a tighter, separately tracked
rate-limit bucket (`VEYRA_ADMIN_RATE_LIMIT`, default 30/min).

Activation accepts only registry records in `validated` or `deployed` state
with a recorded license (or license evidence) and pinned weights **and**
tokenizer hashes. The canonical serving manifest `{weights, tokenizer}` is
re-hashed and must equal the record's `artifact_manifest_sha256`; an attached
backend's manifest must agree too. Outcomes: unknown model 404, unvalidated /
unlicensed / hash mismatch 409, success 200 with provenance and the audit entry.
The `default_release` alias is written atomically through the registry
`AliasStore` (audit-logged, rollback-able) and becomes the `/v1/models`
default while it still points at a selectable record.

Training-job routes are read-only, tenant-scoped views of the existing
`TrainingJobManager` store; there is no admin route that starts or cancels a job.

## Deployment tiers (WP48 pointer)

Where this API/UI surface actually runs is specified separately in
[`SOREN_DEPLOYMENT.md`](SOREN_DEPLOYMENT.md): tier 0 local CPU (current),
tier 1 HF Space CPU Basic (UI only, free), tier 2 single-GPU inference
endpoint, tier 3 multi-GPU large model. Capacity/cost estimates come
from `ml.serving.capacity` (see `configs/serve/soren_large.yaml` for the
large-tier example). Nothing above tier 0 is deployed; paid tiers remain
gated on owner budget approval per ADR-0004.
