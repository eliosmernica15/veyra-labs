# Soren production training runbook (WP50)

**Date:** 2026-12-27
**Status:** production streaming path implemented (`scripts/free_remote_train.py` with `--stream-corpus`, workflow inputs, loop passthrough). **No production run was performed by the WP50 author** — the integration agent dispatches and records results. Inference stays independent of all of this: a finished checkpoint is the usual `model.safetensors` + `tokenizer.json` + metadata in `eliosmernica15/soren-models`; nothing at inference needs `datasets`, the corpus, or the network.

## Preconditions (all hard requirements, enforced in code)

1. **License review ref per source.** Every catalog entry is `license_verified=False` (`ml/data/corpus_sources.py`) — the Hub license tag is the publisher's claim, not sign-off. A human review must be recorded first; its reference (issue/PR/doc id) is passed as `license_review_ref` / env `SOREN_LICENSE_REVIEW_REF` and stamped into checkpoint metadata + NOTICE. Dispatching `--stream-corpus` without tokenizer path or review ref is refused (exit 2, before any clone/download). Note: `workflow_dispatch` inputs are visible in GitHub logs — the review ref is not a secret, so an input is fine; `HF_TOKEN` remains a repo secret and is never an input.
2. **Pinned tokenizer release.** Streaming runs never retrain a tokenizer. `tokenizer_path` must name a published tokenizer release's `tokenizer.json`: a local dir/file, or an HF repo subpath / release-dir name in `eliosmernica15/soren-models` (e.g. `soren-bpe-32768-tok0.22-<hash12>`). If no suitable pinned release exists yet, publishing one (WP41 pipeline, trained on licensed text) is a prerequisite step — do not dispatch corpus runs against a repo-corpus 4096 tokenizer and call the vocab whatever you pass: in streaming mode the workflow's `vocab_size` input is ignored for config purposes, the pinned tokenizer's *actual* vocab governs (`actual_vocab` in metadata).

## Dispatch examples (exact)

Fresh capped slice, FineMath-4plus (ODC-By; attribution required — see NOTICE):

```bash
gh workflow run free-remote-train.yml --repo eliosmernica15/veyra-labs \
  -f corpus_source=finemath-4plus \
  -f corpus_max_mb=50 \
  -f corpus_offset=0 \
  -f tokenizer_path=<pinned-tokenizer-release-subpath> \
  -f license_review_ref=<review-ref> \
  -f steps=300 -f seq_len=256 -f vocab_size=32768 \
  -f resume_from= -f target_steps=0 -f save_interval=60
```

Fresh capped slice, SmolLM-Corpus cosmopedia-v2 (ODC-By):

```bash
gh workflow run free-remote-train.yml --repo eliosmernica15/veyra-labs \
  -f corpus_source=smollm-cosmopedia-v2 \
  -f corpus_max_mb=50 \
  -f corpus_offset=0 \
  -f tokenizer_path=<pinned-tokenizer-release-subpath> \
  -f license_review_ref=<review-ref> \
  -f steps=300 -f seq_len=256 -f vocab_size=32768 \
  -f resume_from= -f target_steps=0 -f save_interval=60
```

Replace `<pinned-tokenizer-release-subpath>` with the real release subpath in `eliosmernica15/soren-models` and `<review-ref>` with the recorded review reference for that source. Omitting `corpus_source` entirely keeps the old repo-corpus behaviour (`docs/soren/SOREN_CORPUS_PLAN.md`); the workflow only wires streaming flags when `corpus_source` is non-empty.

The loop driver passes the same fields through (dry-run default):

```bash
python scripts/free_training_loop.py \
  --corpus-source finemath-4plus --corpus-max-mb 50 --corpus-offset 0 \
  --tokenizer-path <pinned-tokenizer-release-subpath> \
  --license-review-ref <review-ref> --steps 300 --seq-len 256
```

## Cursor chaining (resumable slices)

Each run persists, in `metadata.json` (top level and under `training`) and in `training_history.json`:

| Field | Meaning |
|---|---|
| `corpus_source`, `hf_dataset_id`, `revision`, `license` | pinned catalog source actually streamed |
| `license_review_ref` | operator review ref for that run |
| `corpus_cursor_records` | **next run's `--corpus-offset`**: stream records fully processed |
| `corpus_bytes_kept` | cumulative kept bytes across chained runs (`..._this_run` also recorded) |
| `actual_vocab`, `tokenizer_sha256` | pinned tokenizer actually used |
| `attribution` / `data_attribution` | ODC-By attribution string (dataset id@revision + license) |

`NOTICE` and `data-attribution.txt` (identical) are written into the checkpoint dir and uploaded with it, listing source, revision, license, review ref, cursor and the catalog redistribution notes.

After a run completes, read the new cursor:

```bash
hf download eliosmernica15/soren-models soren-125m-v0.1/metadata.json --local-dir ./ckpt-out
python -c "import json; m=json.load(open('./ckpt-out/soren-125m-v0.1/metadata.json')); print(m['training']['corpus_cursor_records'], m['training']['corpus_bytes_kept'])"
```

Next slice — resume weights + optimizer *and* continue the stream (explicit offset, or omit/`0` and the checkpoint cursor is used automatically; a resume whose checkpoint `corpus_source` differs from the requested one is refused):

```bash
gh workflow run free-remote-train.yml --repo eliosmernica15/veyra-labs \
  -f corpus_source=finemath-4plus \
  -f corpus_max_mb=50 \
  -f corpus_offset=<corpus_cursor_records from previous metadata> \
  -f tokenizer_path=<pinned-tokenizer-release-subpath> \
  -f license_review_ref=<review-ref> \
  -f steps=300 -f seq_len=256 -f vocab_size=32768 \
  -f resume_from=soren-125m-v0.1 -f target_steps=<prior cumulative steps + 300> -f save_interval=60
```

Cursor semantics, precisely: `corpus_max_mb` caps bytes **kept** this run. Records are counted in the cursor once they receive a keep/drop decision (kept, `short` <200 chars, within-run duplicate, withdrawn). The record that would exceed the byte cap stops the run *unconsumed* — the next slice re-reads and keeps it, so nothing is lost at a cap boundary. Dedup is within-run only (the seen-set is not persisted); slices are normally disjoint because the stream order at a pinned revision is deterministic, but cross-run duplicate documents at slice boundaries are not guaranteed-deduped — this is a known limitation, not a silent property. Assumes HF streaming order for the pinned revision is stable between runs.

Withdrawal filtering: `--withdrawal-ledger <path>` (or env `SOREN_WITHDRAWAL_LEDGER`) on direct `free_remote_train.py` runs filters records whose normalized hash is on the ledger denylist. The GitHub workflow currently passes no ledger file, so workflow runs filter by min-chars + dedup only — do not claim withdrawal filtering for a workflow run unless a ledger is wired in.

## Loss / capability expectations (honest)

- An untrained model's loss is ≈ ln(vocab): ~8.3 at 4096, ~10.4 at 32768. A few hundred CPU steps on a fresh 50 MiB slice moves loss only modestly below that starting point — exact values are whatever the run logs show (`training_history.json`); do not quote a target loss in advance.
- 50 MiB of English text is roughly 12M tokens (planning estimate, ~4 bytes/token). Chinchilla-style guidance for 125M params is ~2.5B tokens. One capped slice is ~0.5% of that scale: it proves the production loop end-to-end (stream → filter → pinned tokenizer → train → attributed, cursor-resumable checkpoint) but the resulting model will still be weak. Capability needs many chained slices and, eventually, GPU time — free-runner CPU runs are the proof/bridge, not the destination.
- The whole job (install + stream + train) must fit the workflow's 330-minute timeout. If streaming is slow, lower `corpus_max_mb` rather than raising it.

## Refusals to expect (by design)

- `--stream-corpus` without `--corpus-source`, without `--tokenizer-path`, or without a license review ref → exit 2 before cloning.
- `--corpus-source` without `--stream-corpus` → refused (no false corpus labels on repo runs).
- Unknown catalog key, or a non-streamable catalog entry (e.g. `pile`) → refused.
- Resuming a streaming run from a checkpoint of a different/no corpus → refused.
- Stream yields zero kept records at/after the cursor → refused (check offset/cap; the cursor may be past the end or the cap below one document).
