# ADR-0001: Soren model identity

**Status:** accepted
**Date:** 2026-12-23

## Context

Veyra Labs has multiple model generations (Veyra-000 through Veyra-009) with different architectures, tokenizers and checkpoint formats. The Soren family must be distinguishable from both earlier Veyra models and from third-party foundations (Qwen and others) that may be used as teachers or routed specialists.

## Decision

- Product/assistant display name: **Soren**.
- Native model family ID: `soren`, origin `native_veyra`.
- Immutable release IDs: `soren-<size>-v<major>.<minor>` (e.g. `soren-125m-v0.1`, `soren-3b-v0.1`).
- Hub repositories: `<HF_NAMESPACE>/soren-models` (model), `<HF_NAMESPACE>/soren-datasets` (data), buckets `soren-training` (mutable checkpoints) and `soren-backups` (durable backups).
- `soren-latest` is an alias that resolves to exactly one validated deployed release. Alias updates are atomic and audit-logged.
- Third-party models keep their own IDs and lineage. A Qwen checkpoint is never labelled Soren, and a Soren release that was distilled from a teacher records `teacher` provenance in its metadata.

## Consequences

- Registry, API catalog and Studio dropdown all resolve `Soren` through the same registry record, never through a hard-coded list.
- Display labels are truthful: `Soren`, `Soren - Latest`, `Soren - Experimental`. `Frontier` is gated by ADR-0005 and release criteria.
