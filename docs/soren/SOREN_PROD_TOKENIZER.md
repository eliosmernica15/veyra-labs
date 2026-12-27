# Soren Production Tokenizer (WP51)

Trains the production Soren BPE tokenizer from a **streamed, capped slice**
of a licensed corpus catalog entry — never by materializing the whole
corpus in RAM, and never by committing tokenizer files to git.

## Pipeline

```text
HF dataset (streaming=True, pinned catalog revision)
  -> scripts/train_prod_tokenizer.py   (iter_source_texts adapter)
  -> ml/tokenizer/streaming_train.py   (record-at-a-time -> temp file, --max-mb cap)
  -> ml/tokenizer/train_tokenizer.py   (existing ByteLevel BPE trainer, all 10 SOREN_SPECIAL_TOKENS)
  -> ml/tokenizer/artifacts.py         (publish_tokenizer_release: tokenizer.json + manifest.json)
  -> verify_soren_tokenizer(...)       (round-trip + special IDs 0..9, before and after reload)
```

- `streaming_train.train_tokenizer_from_stream(records, ...)` takes any
  injected iterable of texts. It writes records one at a time to a temp
  file (joined with `\n\n`), hashing exactly the bytes written, and stops
  pulling records as soon as the next record would exceed the `max_mb`
  cap (record-granular; the rejected record is not written). An empty
  stream is refused; a slice under 200 chars is refused by
  `train_tokenizer` downstream.
- The report and the release manifest carry: requested vs. actual vocab,
  `corpus_sha256` (SHA-256 of the streamed slice actually written — a
  sample of the source, computed incrementally), records seen / written /
  skipped, corpus bytes/chars, the cap and whether it bound (`capped`),
  the source identity (dataset id + pinned 40-hex revision + config +
  split + license claim), the recorded `license_review_ref`, and
  `tokenizer_sha256`.

## Honest vocab expectation (read before dispatching)

BPE with `min_frequency=2` can only use merges the slice supports. **A
200 MB slice may or may not reach 32768** — no measurement has been made
of a full production run yet, and this document deliberately claims none.
Whatever the trainer achieves is reported as `actual_vocab_size`, warned
about when it is below the request, encoded in the release version name
(`soren-bpe-<actual>-tok<ver>-<corpus-sha12>`), and recorded in the
manifest. Actual is never padded or faked up to 32768.

Consequences:

- Only bind the release to a checkpoint whose config has
  `vocab_size == actual` (see "Binding to checkpoints" below). If the
  slice yields, say, 24000, either enlarge/re-stream the slice, or train
  with a config whose `vocab_size` is 24000 — do not edit the manifest.
- A larger slice (more diverse text, more repeated merges) is how actual
  grows toward 32768; raise `--max-mb` through the workflow only within
  its bounded input (≤ 200 today — raise the bound deliberately, in the
  workflow file, if a bigger slice is ever approved).

## How to dispatch

### Local dry-run first (streams nothing)

```bash
python scripts/train_prod_tokenizer.py \
    --source cosmopedia-web-samples-v2 \
    --license-review-ref <recorded-review-ref>
```

Prints the exact plan: HF dataset id, pinned revision, config, split,
license claim (`license_verified=False`), requested vocab, special
tokens, `max_mb`, and `[dry-run] no records streamed`. Every catalog
entry is license-unverified (`ml/data/corpus_sources.py`); the
`--license-review-ref` flag is required on dry-runs too and records the
human review — it is not itself the review.

### GitHub Actions (the intended production path)

`.github/workflows/train-tokenizer.yml` is manual-dispatch only, CPU
runner (`ubuntu-22.04`), installs `tokenizers<1.0` + `datasets` +
`huggingface_hub`, streams with `--execute`, prints SHA-256s, and uploads
`tokenizer.json` + `manifest.json` to
`eliosmernica15/soren-datasets` under `tokenizers/<version>/` using
`secrets.HF_TOKEN`. Inputs:

| Input | Default | Notes |
| --- | --- | --- |
| `source` | `cosmopedia-web-samples-v2` | WP49 catalog key (choice list; non-streamable entries such as `pile` are omitted and refused by the CLI) |
| `max_mb` | `200` | Bounded: must be in (0, 200] |
| `vocab_size` | `32768` | Requested; actual is reported honestly |
| `license_review_ref` | *(required)* | Recorded verbatim in the manifest |
| `release_version` | *(empty)* | Empty = derived from actual size + corpus hash |

Dispatch on the branch containing this workflow (merge WP51 first, or
dispatch from the feature branch), confirm the `[plan]` lines name the
exact dataset/revision you intended, and read the `Actual vocab size`
and `tokenizer_sha256` lines in the training/upload step logs —
then verify them against the manifest in the HF repo.

The HF upload is the artifact of record. Local releases under
`artifacts/tokenizers/` are gitignored (regenerate with the same CLI);
no `tokenizer.json` is ever committed to this repository.

## Binding to checkpoints

A published release is bound to a checkpoint by SHA-256, never by name:

```python
from ml.tokenizer.artifacts import load_tokenizer_release
from ml.tokenizer.soren_tokenizer import check_tokenizer_matches_config

tokenizer, manifest = load_tokenizer_release(
    release_dir, expected_fingerprint="<tokenizer_sha256 from the workflow log>"
)
# Raises ValueError unless tokenizer vocab == config vocab_size:
check_tokenizer_matches_config(release_dir, {"vocab_size": manifest["vocabulary_size"]})
```

- `load_tokenizer_release(..., expected_fingerprint=...)` re-hashes
  `tokenizer.json` and refuses on mismatch, so a checkpoint trained
  against a different tokenizer cannot silently load this release.
- `check_tokenizer_matches_config` refuses unless the actual vocab
  equals the model config's `vocab_size`. Against the stock
  `soren_125m_config()` (32768) it passes **only if the measured actual
  is 32768**. If actual is smaller, set the training config's
  `vocab_size` to the manifest's `vocabulary_size` (the release already
  guarantees special-token IDs 0..9, so smaller-actual tokenizers are
  safe to train with — the embedding is simply sized to actual).
- Record `tokenizer_sha256`, the manifest's `corpus_sha256`, source
  dataset/revision, and `license_review_ref` alongside any checkpoint
  trained with this tokenizer; that tuple is the reproducibility record.

## Tests

`tests/unit/test_soren_prod_tokenizer.py` covers streamed
chunking/hashing to the temp file, the cap stopping consumption (counting
iterable), empty/too-small refusal, specials 0..9 and round-trip
verification on the reloaded release, actual ≤ requested honesty,
dry-run executing nothing (recording `load_dataset` stub), the
license-review gate, a full `--execute` run against the stub, and the
workflow/gitignore guards. No test downloads anything.
