# Dataset Directory

## `datasets/raw/`
- User-provided or downloaded raw text files.
- All sources must be documented with license/provenance.
- Do not include private, restricted, or proprietary data.

## `datasets/processed/`
- Processed outputs (`tokenizer.json`, `train.pt`, etc.).
- New dataset outputs use PyTorch's weights-only-compatible format and `.pt`
  extension. Legacy `.pkl` artifacts are retained but are not loaded by general
  training or evaluation code.
- A legacy five-sample `train.pkl`, when present, is a smoke-test fixture, not a training corpus.
- The CPython corpus and tokenizer are pinned in the private hosted release and are not checked into this repository.

## Current contents (`sample.txt`)
- Synthetic smoke-test text (author's original sentences).
- Not a real large-scale training corpus.
- See `docs/DATASETS.md` for provenance and limitations.

`source_research_manifest.json` records source decisions; it is not the document-level build manifest consumed by `ml/data/prepare_licensed_corpus.py`. Rebuild the CPython document manifest with `ml/data/collect_cpython_docs.py`, then build disjoint splits with `ml/data/prepare_licensed_corpus.py`. See `docs/STAGE_C_CORPUS_READINESS.md` for the pinned source hashes and verification results.
