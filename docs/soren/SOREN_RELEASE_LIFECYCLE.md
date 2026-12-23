# Soren release lifecycle and naming

**Date:** 2026-12-23

## Naming

| Kind | Pattern | Example |
|---|---|---|
| Release ID | `soren-<size>-v<major>.<minor>` | `soren-125m-v0.1` |
| MoE release | `soren-moe-<total>-v<major>.<minor>` | `soren-moe-350m-v0.1` |
| Hub model repo | `<HF_NAMESPACE>/soren-models` with versioned folders/tags | `soren-models/soren-125m-v0.1` |
| Checkpoint run prefix | `hf://buckets/<ns>/soren-training/runs/<run-id>/step-<n>` | - |
| Aliases | `latest`, `best`, `default` | independent pointers |

## Lifecycle

Registry lifecycle (existing, forward-only):
`discovered -> under_review -> rights_approved -> technically_compatible -> download_approved -> downloaded -> loaded -> validated -> deployed` (plus `rejected`/`deprecated` terminals).

Soren release stages on top of that:

1. **candidate** - config + exact count tests pass; branch CI green for the new tests.
2. **trained** - real remote training run with verified checkpoint manifests and a training report.
3. **evaluated** - all benchmark tracks run on hidden held-out data; evaluation report artifact hash recorded.
4. **validated** - registry record complete (tokenizer, dataset, artifact, source commit, license, eval report).
5. **deployed** - serving deployment verified (load, readiness, smoke generation, read-back hashes).
6. **aliased** - `latest`/`best`/`default` updated atomically after owner approval; rollback tested.

## Rules

- `latest`, `best` and `default` are independent. A newer but worse checkpoint never auto-replaces `best` or `default`.
- `frontier_qualified=true` requires predeclared thresholds and independent review. Until then UI shows `Experimental` or `Latest`.
- A release with unknown lineage, tokenizer, license or evaluation stays in review - never promoted.
- Every alias change and promotion is audit-logged and reversible.
