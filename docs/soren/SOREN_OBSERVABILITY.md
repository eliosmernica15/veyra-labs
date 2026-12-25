# Soren observability (WP40, master plan §15.3)

In-process metrics for the API process plus derived per-training-job metrics.
The rule throughout: **a value this process did not measure is reported as
`null` with a note — never estimated, interpolated, or copied from another
source.** Counters live in `ml/observability/metrics.py` and are wired into
`services/api/main.py` by an HTTP middleware that records `/v1/*` traffic
(the metrics endpoint itself is excluded so scraping never feeds itself).

## Endpoints

| Route | Auth | What it returns |
|---|---|---|
| `GET /v1/metrics` | Admin semantics (`require_admin` in `services/api/main.py`): a configured API key/principal with the `admin` role is required; unauthenticated → 401, non-admin principal → 403, nothing configured → 401 (fail-closed, same as `/admin/*`) | Uptime, request/token/error aggregates, latency histogram, concurrency, streams, process memory, per-model load status/memory/provenance |
| `GET /admin/training/jobs/{job_id}/metrics` | Admin only, tenant-scoped to the job, read-only | Step, tokens seen, loss/grad-norm/LR/tokens-per-sec, ETA, budget, and checkpoint verification derived from the job record (see below) |

## What is measured (API process)

- **API latency / throughput / concurrency**: every `/v1` request is timed
  with a monotonic clock (SSE latency runs until the stream is exhausted,
  not until headers are sent). Counts are kept by status class and by
  (route template, model id, status class); throughput is requests ÷ uptime;
  `active_requests` is the in-flight count at scrape time.
- **Tokens**: prompt/completion/total tokens are counted only when the
  serving backend reports them in its usage object. Requests without
  reported usage contribute nothing; partial usage (only one side known)
  is not summed into `total_tokens`.
- **Errors**: HTTP statuses ≥ 400, grouped in `by_status_class`; `error_rate`
  is errors ÷ total requests, and is `null` (not 0) before any request has
  been recorded. In-stream generation failures after a 200 response are
  counted separately under `streams.errors`.
- **Streams**: started/finished/active SSE streams.
- **Model load status/memory**: per selectable registry model — `loaded` /
  `not_loaded`, ready flag, registry provenance (status, origin, publisher,
  revision), and `memory_bytes` only if the attached backend reports it.
- **Process memory**: RSS via `psutil` when importable (guarded; stdlib-only
  otherwise), else `null`.

## What is intentionally null

| §15.3 item | Why it is null here |
|---|---|
| GPU utilisation / GPU memory | No GPU instrumentation runs in the API process. Reported `null` in both endpoints, never probed or guessed. |
| Training loss / grad-norm / LR / tokens-per-sec (in `/v1/metrics`) | No training loop runs in the API process. Per-job values appear only in the per-job endpoint, copied from the job record or checkpoint metrics when actually recorded. |
| Current step / tokens + ETA (API process) | Same as above; per-job ETA is `null` unless the job record or checkpoint `metrics.json` records `eta_seconds` — it is never extrapolated from elapsed time. |
| Run cost / budget remaining (local jobs) | The local training-job store records no budget. Remote job records carry `budget.approved_cap` / `estimated` / `actual`; `remaining` is shown only when both approved and actual are recorded. |
| Queue depth | This API has no request queue to measure; `null`, not 0. |
| Checkpoint upload status | Verification proves the local directory matches its `COMPLETED` manifest; it does not prove anything was uploaded. `upload_status` is `null` unless the job record explicitly records it. |
| Fallback route | There is none: the `/v1` surface returns an error for unknown/unloaded models instead of falling back (see `docs/soren/ADR-0005-api-and-ui.md`). |

## Per-job derivation

`GET /admin/training/jobs/{job_id}/metrics` whitelists fields — arbitrary
job payload content (tokens, keys) can never appear in the response:

1. From the job record: `job_id`, `status`, current `step` and `tokens_seen`
   when recorded, `loss`, `grad_norm`, `learning_rate`, `tokens_per_second`,
   `eta_seconds`, planned steps, and budget
   (`approved_cap`/`estimated`/`actual`/`remaining`, currency).
   Note `steps` in the local store is the *planned* total, reported as
   `planned_steps`, never presented as the current step.
2. From a checkpoint directory, when provided (the `checkpoint_dir` query
   parameter, the `VEYRA_JOB_CHECKPOINT_DIR` environment variable, a
   `checkpoint_dir`/`output_dir` recorded on the job, or an auto-discovered
   local job output directory that contains a `COMPLETED` marker or
   `metrics.json`): the marker's `manifest_sha256`, `file_count` and
   `total_bytes`, re-verified with `ml/training/checkpoint_hub.py`
   (`verify_checkpoint`), plus whitelisted numbers from an optional
   `metrics.json` or `best_checkpoint.json` in that directory. A provided
   directory that does not exist reports `unavailable` with `verified: null`;
   a tampered directory reports `verification_failed` with the problems list.

## Retention

In-process only. Counters start at zero and the uptime clock at process
start; a restart resets everything. Nothing is persisted, shipped, or
exported by this package — scraping is the only way metrics leave the
process, and histograms are cumulative summaries (no per-request records
are retained).

## Scraping

```bash
curl -H "Authorization: Bearer $VEYRA_API_KEY" http://127.0.0.1:8000/v1/metrics
curl -H "Authorization: Bearer $VEYRA_API_KEY" \
  "http://127.0.0.1:8000/admin/training/jobs/<job_id>/metrics?checkpoint_dir=<synced-checkpoint-dir>"
```

Scrape through your scheduler/monitoring stack like any protected admin
route; do not expose `/v1/metrics` unauthenticated. Response field names
are stable: `requests`, `latency_seconds`, `tokens`, `concurrency`,
`streams`, `process_memory`, `gpu`, `training`, `models`, `notes` (plus
`error_rate` and `fallback_route`). Treat every `null` as "not measured",
not as zero.

Tests: `tests/unit/test_soren_observability.py` (registry + derivation) and
`tests/integration/test_soren_observability_api.py` (TestClient recording,
auth, and per-job endpoints).
