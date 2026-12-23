# Soren artifact schemas

**Date:** 2026-12-23
**Status:** v0.1 contracts (implemented by the registry and HF lifecycle work packages)

All identifiers are immutable once published. Every hash is lowercase hex SHA-256.

## 1. Model release record (registry)

```json
{
  "model_id": "soren-125m-v0.1",
  "display_name": "Soren",
  "family": "soren",
  "origin": "native_veyra",
  "architecture": "veyra-007",
  "architecture_family": "veyra007_008",
  "parameter_count_total": 124278528,
  "parameter_count_active": 121917696,
  "tokenizer_id": "<immutable-tokenizer-id>",
  "tokenizer_sha256": "<sha256>",
  "training_run_id": "<run-id>",
  "dataset_manifest_sha256": "<sha256>",
  "source_commit": "<git-commit-sha>",
  "hub_repo": "<HF_NAMESPACE>/soren-models",
  "hub_revision": "<immutable-commit-sha>",
  "artifact_manifest_sha256": "<sha256>",
  "license": "<verified-license>",
  "evaluation_report": "<immutable-evaluation-artifact>",
  "teacher_provenance": [],
  "status": "validated",
  "is_latest": false,
  "is_default": false,
  "frontier_qualified": false
}
```

Placeholder strings (`<...>`, `unknown`, `tbd`) are forbidden in a promoted record.

## 2. Artifact manifest (`manifest.json` inside a release/checkpoint dir)

```json
{
  "schema": "soren.artifact_manifest.v1",
  "created_utc": "2026-12-23T00:00:00Z",
  "files": [
    {"path": "model-00001-of-00002.safetensors", "sha256": "<hex>", "bytes": 123}
  ],
  "manifest_sha256": "<sha256 over sorted (path, sha256, bytes) entries>",
  "source_commit": "<git sha>",
  "pipeline_image_digest": "sha256:<docker digest>"
}
```

A checkpoint directory is only considered complete when `COMPLETED` exists and its `manifest_sha256` matches a verified re-hash of every file.

## 3. Dataset manifest

```json
{
  "schema": "soren.dataset_manifest.v1",
  "dataset_id": "<id>",
  "revision": "<hub commit>",
  "sources": [{"uri": "...", "license": "...", "sha256": "..."}],
  "splits": {"train": 0, "validation": 0, "test": 0, "challenge": 0},
  "dedup_report_sha256": "<sha256>",
  "contamination_report_sha256": "<sha256>",
  "token_count_by_domain": {},
  "license_matrix_sha256": "<sha256>"
}
```

Train/validation/test are disjoint at source/document level. The sealed test set is never mounted into training jobs.

## 4. Training job record

```json
{
  "job_id": "<provider job id>",
  "provider": "huggingface_jobs",
  "hardware": {"flavor": "a100-large", "gpu_count": 1, "region": "..."},
  "image": "ghcr.io/<owner>/veyra-soren-train@sha256:<digest>",
  "source_commit": "<git sha>",
  "config_sha256": "<sha256>",
  "dataset_manifest_sha256": "<sha256>",
  "checkpoint_prefix": "hf://buckets/<ns>/soren-training/runs/<run-id>",
  "budget": {"currency": "USD", "approved_cap": 0.0, "estimated": 0.0, "actual": 0.0},
  "resume_from": "<checkpoint uri or null>",
  "status": "submitted|running|completed|failed|cancelled",
  "created_utc": "..."
}
```

Status is written from provider-reported state only. A job is `completed` only after process exit and artifact verification.

## 5. Evaluation report

```json
{
  "schema": "soren.evaluation_report.v1",
  "model_id": "<release id>",
  "artifact_manifest_sha256": "<sha256>",
  "suites": [{"name": "...", "n": 0, "score": 0.0, "ci95": [0.0, 0.0], "seed": 0}],
  "safety": {"prompt_injection": 0.0, "refusal_quality": 0.0},
  "throughput": {"tokens_per_sec": 0.0, "peak_mem_mb": 0.0},
  "limitations": ["..."],
  "raw_results_sha256": "<sha256>"
}
```

No score may be copied from a teacher or model card.
