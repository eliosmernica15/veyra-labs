# Soren data and tokenizer reproducibility

**Date:** 2026-12-23
**Scope:** Phase 6 (WP09) - dataset manifest v1, split isolation, deduplication,
contamination, PII, tokenizer binding and deletion workflow.

Section 3 of `SOREN_SCHEMAS.md` defines the manifest contract; this document
explains the policy behind it. Implementation:
`ml/data/soren_dataset_manifest.py`, CLI:
`scripts/build_soren_dataset_manifest.py`, example:
`configs/soren/dataset_manifest.yaml.example`.

## Domains

The corpus registry (`ml/data/corpus_registry.py`) accepts these domains:
`general_language`, `code`, `mathematics`, `science`, `reasoning`,
`multilingual`, `instruction_tuning`, `preference_training`.

Token counts are reported per domain in the manifest's
`token_count_by_domain`, sorted by domain name. A domain name must be
non-empty; counts are non-negative integers.

## Provenance

- Every source is recorded as `{uri, license, sha256}`. The URI identifies the
  dataset or file, the license is the verified license, and the SHA-256 is the
  verified content digest (file digests are computed by the CLI when a local
  file is given; directories require an explicit digest).
- Rights are verified per source (`datasets/source_research_manifest.json`
  records `rights_status`, `rights_basis` and attribution). Unverified or
  rejected sources are excluded, not silently used.
- Each manifest revision is immutable: `dataset_id` plus `revision` (hub commit
  or git SHA) identifies it. Placeholder values (`<hub commit>`, `unknown`,
  `tbd`) are rejected by `build_manifest`.
- The license matrix is hashed into the manifest (`license_matrix_sha256`) so
  license decisions cannot drift from the data they cover.

## Split policy

- Splits are `train`, `validation`, `test` and `challenge`, counted in
  documents, and disjoint at **document level** - a document and all of its
  chunks belong to exactly one split. Chunk-level splitting across documents is
  never allowed.
- The sealed `test` set is never mounted into training jobs; `challenge` is
  reserved for held-out evaluation too. Training jobs only see `train` (and
  `validation` for monitoring).
- `check_split_isolation(documents_by_split)` enforces this: it reports exact
  duplicates (whitespace-normalized hash) and near-duplicates (Jaccard over
  word n-grams, default n=5, threshold 0.8) across splits. Duplicates inside a
  single split are a dedup concern, not an isolation problem.

## Deduplication

Documents are deduplicated before splitting: exact duplicates on normalized
content (SHA-256), near-duplicates on shingles/Jaccard
(`ml/data/deduplication.py`, `_ngram_hashes` here). The dedup report is hashed
into the manifest as `dedup_report_sha256`, so a manifest pins the exact
deduplication evidence used to build it.

## Contamination

`check_contamination(train_texts, benchmark_texts, n=13)` reports how many
13-gram windows each training document shares with each held-out benchmark
document. The report never copies benchmark content, only indices and counts.
The contamination report is hashed into the manifest as
`contamination_report_sha256`. Any overlap must be resolved (remove or
quarantine the training document) before a manifest is promoted.

## PII

Text passes `scan_and_redact_pii` (`ml/data/filters.py`) before it enters a
corpus: emails, SSNs, phone numbers, payment cards and API keys are replaced by
typed markers, and counts are kept in the corpus registry and dataset report.
Manifests store hashes and counts only - never raw text or PII.

## Tokenizer binding

- One immutable tokenizer per checkpoint. `save_versioned_tokenizer()` writes
  `<name>.meta.json` with `tokenizer_sha256`, vocabulary size and the special
  token map; `verify_tokenizer_checkpoint_binding()` / `load_any_checkpoint()`
  reject a mismatched digest or vocabulary before training resume or inference
  (`docs/TOKENIZER.md`).
- Dataset artifacts record `tokenizer_path`, `tokenizer_sha256` and
  `tokenizer_manifest_sha256` so a dataset cannot be silently re-tokenized.
- `tokenizer_round_trip(tokenizer_path, samples)` checks Unicode and whitespace
  losslessness (deterministic encode, exact decode). It follows the loader
  conventions of `ml/data/prepare.py`: a release directory with
  `manifest.json` is loaded and fingerprint-checked, otherwise a bare
  `tokenizer.json` is used. An unavailable tokenizer is reported as a skipped
  check - never as success.
- Chat-template behavior (`veyra-chat-v5.0`) is covered by the tokenizer
  tests: special token IDs 0-9, response-only loss masking, and exact
  round-trip across scripts, code and emoji.

## Building and verifying a manifest

```bash
# print to stdout (read-only on datasets)
python scripts/build_soren_dataset_manifest.py --config configs/soren/dataset_manifest.yaml.example

# write atomically, then print the verified SHA-256
python scripts/build_soren_dataset_manifest.py \
    --config configs/soren/dataset_manifest.yaml --output datasets/soren/dataset_manifest.json
```

The file is written in canonical JSON (sorted keys, compact, UTF-8), so the
file SHA-256 equals the hash over canonical JSON. `write_manifest()` verifies
what it wrote; `verify_manifest(path, expected_sha256)` re-hashes the file,
validates the schema and fails on any tampering or non-canonical edit. Release
records (`dataset_manifest_sha256`) and training job records store that digest.

## Do-not-train and deletion workflow

1. **Mark the source.** Set its `rights_status`/`excluded_from_training_data`
   in `datasets/source_research_manifest.json` with the reason and date; never
   edit or repurpose the source's documents.
2. **Remove derived artifacts.** Delete processed splits, packed tensors and
   tokenized caches derived from that source. Do not leave them in
   `datasets/processed/` where a later pipeline could pick them up.
3. **Rebuild, do not patch.** Build a new manifest with a **new revision**.
   Existing manifests are immutable and must never be overwritten in place;
   the new manifest's sources no longer include the removed source.
4. **Re-verify.** Run split isolation, contamination and tokenizer round-trip
   checks on the rebuilt data, then record the new digest.
5. **Invalidate downstream state.** Checkpoints trained on the removed data are
   quarantined (not promoted, not resumed). Any tokenizer or cache keyed on the
   old manifest digest is discarded; caches key on the manifest SHA-256, so a
   stale cache is a hard error, not a silent reuse.
6. **Record the deletion.** Keep the old manifest and the deletion note
   (source id, reason, date, replacing manifest digest) so the history stays
   auditable.

## Withdrawal / do-not-train workflow

`ml/data/withdrawal.py` implements the machine-readable half of the policy
above, driven by `scripts/withdraw_soren_data.py`:

- `WithdrawalLedger` stores each request (document/source SHA-256, source id,
  reason, requester, ISO-8601 timestamp, status) as a canonical JSONL audit
  log with atomic append. Requests missing a valid lowercase hex SHA-256 or a
  real reason are refused. `active` requests form the denylist; `revoked`
  cancels a request without erasing its audit entry. `audit()` returns a
  deterministic report with the ledger digest.
- `check_denylist(documents, ledger)` returns offending documents before
  dataset creation or training; `build_manifest(..., ledger=ledger)` and
  `check_withdrawals(...)` in `ml/data/soren_dataset_manifest.py` reject any
  withdrawn source or document when building a manifest.
- `filter_withdrawn(dataset_payload, ledger)` returns a filtered copy plus a
  deterministic report with `removed_count` and `remaining_manifest_sha256`
  (over the surviving sorted document hashes). If packed `samples` were
  present, the report sets `rebuild_required`: packed tensors still contain
  the withdrawn text and must be rebuilt, not merely relabeled.
- The CLI (`record`, `check`, `filter`, `audit`) is **dry-run by default**;
  `--apply` is required to append to the ledger or write a filtered copy.
  Nothing in this workflow deletes or modifies source files: purging source
  files and derived artifacts remains an explicit operator action.
