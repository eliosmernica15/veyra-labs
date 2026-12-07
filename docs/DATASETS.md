# Veyra Datasets, Governance & Provenance (`ml/data/`)

## 1. Strict Licensing & Provenance Policy

Every document ingested by `ml/data/prepare_licensed_corpus.py` or `ml/data/corpus_registry.py::ModularCorpusRegistry` must carry:
- `doc_id`, `domain`, `title`, `origin`, `source_url`
- Explicit `license` in `PERMITTED_LICENSES` (`CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `PSF-2.0`, `MIT`, `Apache-2.0`, `BSD-3-Clause`, `0BSD`, `Public-Domain`)
- `rights_verified = True`, `acquisition_method`, `acquisition_date`, `attribution`, and `dataset_version`

Unverified or unlicensed documents raise `ValueError` immediately. Silent synthetic training-data fallbacks are disabled across all production scripts (`ml/data/prepare.py`, `ml/tokenizer/train_tokenizer.py`, `ml/evaluation/evaluate.py`).

## 2. Quality, PII, Language & Contamination Pipeline (`ml/data/filters.py`)

1. **Corruption Filter (`detect_corruption`)**: Rejects empty documents, NUL bytes, UTF-8 replacement characters (`\ufffd`), and abnormal control-character ratios.
2. **PII Scrubber (`scan_and_redact_pii`)**: Redacts emails, SSNs, phone numbers, Luhn-validated payment card sequences, and API secret keys (`sk-*`, `ghp_*`, `AKIA*`).
3. **Language & Modality Identifier (`identify_language`)**: Classifies `code`, `en`, `es`, `fr`, `de`, `sq`, Cyrillic, Arabic, CJK, and Greek distributions.
4. **Deduplication & Disjoint Splitting**: Exact SHA-256 normalized-content deduplication + shingle Jaccard near-deduplication, followed by document-level disjoint `train` / `val` / `test` splits (`exact_document_overlaps == 0`).
5. **Held-Out Benchmark Contamination Gate (`detect_benchmark_contamination`)**: 6-to-8-gram SHA-256 overlap check verifying training corpora do not contain `HELD_OUT_BENCHMARK_SUITE` items.

## 3. Sequence Packing & Reproducible Domain Mixtures

`ModularCorpusRegistry` packs tokenized documents with `</s>` document boundaries into exact `(context_length,)` causal `(x, y)` tensors and builds deterministic seed-controlled multi-domain mixtures (`build_mixture_dataset`), emitting JSON dataset provenance reports (`corpus_registry.json`).
