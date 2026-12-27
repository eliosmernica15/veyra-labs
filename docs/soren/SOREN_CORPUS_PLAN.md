# Soren corpus plan (WP49)

**Date:** 2026-12-27
**Status:** pipeline implemented; **no corpus ingested yet**.

**Owner approval recorded 2026-12-27 (build-mode session):** the owner approved
ingestion of FineMath-4plus (`finemath-4plus`), SmolLM-Cosmopedia-v2
(`smollm-cosmopedia-v2`), SmolLM FineWeb-Edu dedup (`smollm-fineweb-edu-dedup`,
capped slices only), Cosmopedia web samples / OpenStax pilot, and GSM8K
**train split only** (`gsm8k-main`, MIT), with attribution/license notices
recorded in every manifest and checkpoint. Review reference used by pipelines:
`owner-approval-2026-12-27` (recorded verbatim in ingest manifests and
checkpoint metadata; the catalog dataclass still keeps
`license_verified=False` in code ΓÇö verification is this recorded owner action,
not a code flag flip). Wikipedia (CC-BY-SA/GFDL), Pile, and StarCoderData remain
**excluded** pending separate review.

## Why this exists

The current Soren checkpoint was trained on 2.88 MB of repo text (60 steps). Measured
behaviour: repeated underscores greedy, character salad sampled. That is the expected
output of a near-random model (loss ~8.0 vs ln(4096)≈8.3). Capability is bounded by
data scale and quality, not by the architecture. This plan is the path from demo to
trained model; it does not claim any of it has happened yet.

## Candidate sources (pinned from HF API metadata, 2026-12-27)

Full machine-readable catalog: `ml/data/corpus_sources.py` (`CORPUS_SOURCES`,
exact 40-hex revisions, per-source license claims). Every entry:
`license_verified=False` (enforced by the dataclass), gated/private flags recorded.

| Key (see catalog) | HF dataset | Claimed license ΓÇö read the notes |
|---|---|---|
| cosmopedia-web-samples-v2 | `HuggingFaceTB/cosmopedia` | Apache-2.0 (synthetic educational web text; underlying web lineage still needs review) |
| wikipedia | `wikimedia/wikipedia` | CC BY-SA ΓÇö **share-alike**: redistribution of derivatives may inherit SA. Owner decision required |
| finemath / smollm-corpus (where listed) | Hub API metadata | per-entry; verify before use |
| pile / starcoderdata-class entries (where listed) | Hub API metadata | **mixed licenses / risky** ΓÇö do not use without per-source review |

A Hub `license` tag is the publisher's claim, not a rights review. Underlying
third-party content in a compilation is not cleared by the compilation's tag.

## Token budget math (estimates, not promises)

- Chinchilla-style guidance ≈ 20 tokens per parameter: 125M ΓåÆ ~2.5B tokens;
  3B ΓåÆ ~60B tokens. Quality-per-compute curves from pilot runs should override
  slogans (master plan ┬º8.4).
- Current corpus: ~0.88M tokens. Gap to even a *small* serious 125M run: ~3 orders
  of magnitude. Free CPU/GitHub-runner training cannot close that gap; it can only
  prove the loop (WP45/WP46).

## Ingestion steps (once a source is owner-approved)

1. Record the review: `scripts/ingest_corpus.py --source <key> --i-confirm-review <ref> --execute`
   (refuses without it; the ref is hashed into the manifest).
2. Stream-filter-dedup-withdrawal-check (50 MB/run default cap) ΓåÆ text shards.
3. Upload shards + `manifest.json` to private `eliosmernica15/soren-datasets`
   under `corpora/<key>/`; verify read-back SHA-256.
4. Train with the bound tokenizer (WP41) via the remote workflow; log run id,
   dataset manifest hash and loss curve into checkpoint metadata.

## Costs (estimates)

- Private HF storage ≈ $8ΓÇô18/TB/mo by tier (public pricing page, Dec 2026).
  A 2.5B-token text corpus is roughly 8ΓÇô12 GB ΓåÆ low single-digit $/mo.
- GPU training remains the dominant cost (see `SOREN_DEPLOYMENT.md` /
  `SOREN_SCALING_PLAN.md`) and is budget-gated.

## Gate

Owner approval for the sources listed in the header box above was recorded
2026-12-27 (`owner-approval-2026-12-27`). Any other source still requires an
explicit recorded review before ingestion; this document is the record for
the approved set only.
