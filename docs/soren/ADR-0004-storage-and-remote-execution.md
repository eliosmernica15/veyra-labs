# ADR-0004: Storage and remote execution

**Status:** accepted
**Date:** 2026-12-23

## Context

The local control machine is CPU-only (AMD Ryzen 7 5700U, 13.8 GB RAM, no CUDA). Model weights, checkpoints and training must live remotely. GitHub hosts source, Hugging Face hosts artifacts and can host managed compute.

## Decision

- **GitHub** (`eliosmernica15/veyra-labs`): source, tests, configs, docs, CI workflows, small fixtures and checksum manifests only. No large weights, no secrets, no private corpora.
- **Hugging Face Hub**: private model repo, dataset repo, mutable checkpoint bucket and backup bucket. Fine-grained write token from the environment only (`HF_TOKEN`), never in files, logs or prompts.
- **Compute**: Hugging Face Jobs (or another owner-approved GPU provider) for training and batch inference; a persistent remote deployment for interactive serving. Provider is abstracted behind a launcher interface.
- **Local PC**: control surface only - CLI, code review, small tests. No working copy is required on the PC when a Codespace is used.
- Checkpoints are written locally on the remote worker, hashed, verified, uploaded to a unique run/step prefix, re-verified on the Hub, and only then marked `COMPLETED`. At least one previous known-good checkpoint is retained.
- No destructive `hf buckets sync --delete` in normal operation.
- Budget guardrail: every paid job requires an explicit owner-approved budget cap; the launcher refuses to submit above it.

## Consequences

- Training cannot start until the owner approves GPU budget.
- The repo must remain runnable and testable on CPU for CI.
