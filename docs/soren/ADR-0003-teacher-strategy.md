# ADR-0003: Teacher and specialist strategy (Qwen and other open-weight models)

**Status:** accepted
**Date:** 2026-12-23

## Context

Open-weight models such as Qwen can accelerate capability work, but naive weight blending across different architectures/tokenizers is invalid, and licenses differ per model, revision and use.

## Decision

Allowed integration modes, in order of preference:

1. **Architecture/technique reuse** - implement ideas independently; cite papers and upstream sources; review licenses for any copied code.
2. **Teacher distillation** - run a pinned, rights-reviewed teacher on curated prompts; store demonstrations with teacher ID, immutable revision, hashes, prompt provenance, generation settings, license review and filter decisions; train Soren on filtered outputs; evaluate Soren independently.
3. **Compatible adapters/LoRA** - only as an explicitly labelled third-party derivative track that keeps base-model lineage and license notices.
4. **Router composition** - independent live models (specialists, tools, retrieval) behind one Soren assistant endpoint; every route is logged and disclosed; the native weights are never claimed to have produced routed output.

Forbidden: averaging/concatenating weights across architectures, transplanting tokenizer embeddings between vocabularies, renaming a third-party checkpoint Soren, or summing parameter counts.

## Rules

- Every teacher is pinned to a full commit revision and passes a written license review before download or use.
- `trust_remote_code=False` stays the default; enabling remote code requires a separate reviewed adapter and owner approval.
- Teacher outputs are training data, not Soren capability claims.
- The existing `Qwen/Qwen3-0.6B` smoke revision `c1899de289a04d12100db370d81485cdf75e47ca` remains the compatibility baseline.

## Consequences

- The registry must distinguish `native_veyra`, `third_party_foundation`, `derivative_adapter` and `routed_specialist` origins.
- No Soren release may claim benchmark scores copied from a teacher model card.
