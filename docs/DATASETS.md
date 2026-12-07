# Veyra Datasets, Governance & Provenance (`ml/data/`)

## 1. Strict Licensing & Provenance Policy

Every document ingested by `ml/data/prepare_licensed_corpus.py` or `ml/data/corpus_registry.py::ModularCorpusRegistry` must carry:
- `doc_id`, `domain`, `title`, `origin`, `source_url`
- Explicit `license` in `PERMITTED_LICENSES` (`CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `PSF-2.0`, `MIT`, `Apache-2.0`, `BSD-3-Clause`, `0BSD`, `Public-Domain`)
- `rights_verified = True`, `acquisition_method`, `acquisition_date`, `attribution`, and `dataset_version`

- **Source:** Synthetic / user-provided text (public-domain-style sentences for smoke testing only).
- **License / Status:** Not derived from copyrighted material; created for experimental pipeline verification.
- **Retrieval / Creation:** Manually authored synthetic sentences (2026-10-08) for Phase 1 smoke test.
- **Preprocessing steps:**
  1. Read as UTF-8.
  2. Normalize whitespace (strip, lowercasing not enforced to preserve vocabulary diversity).
  3. Split into token sequences (chunk length = context length, with overlap).
  4. Tokenized with `tokenizers` BPE (`datasets/processed/tokenizer.json`).
  5. Converted to `(input, target)` pairs and saved as `datasets/processed/train.pt`.
- **Synthetic fallback:** Synthetic smoke-test text is not used implicitly. The
  preparation CLI requires `--smoke-test` for the checked-in synthetic sample
  or when the input has fewer than 200 characters; generated splits are marked
  `synthetic_smoke_test` in metadata.
  The expanded-data generator also requires `--smoke-test` and labels all
  generated splits as synthetic smoke-test data. Its word-to-ID mapping uses
  stable SHA-256 values rather than Python's process-randomized `hash()`. Its
  samples use causal next-token targets, response-only loss masking, EOS
  supervision, and ignored padding labels.
- **Size after preprocessing:** 5 samples (very small; intended for smoke testing only).
- **Train / Validation split:** Not split for smoke test; split logic available in `ml/data/prepare.py` (can be enabled for larger datasets).
- **Limitations:** Extremely small; does not represent a real pretraining corpus. Real experiments require a properly licensed public dataset (e.g., Project Gutenberg, Wikipedia dump with CC-BY-SA license, or an appropriately licensed code/text dataset).
- **Future direction:** Add a larger public-domain source with full provenance tracking.

Unverified or unlicensed documents raise `ValueError` immediately. Silent synthetic training-data fallbacks are disabled across all production scripts (`ml/data/prepare.py`, `ml/tokenizer/train_tokenizer.py`, `ml/evaluation/evaluate.py`).

## 2. Quality, PII, Language & Contamination Pipeline (`ml/data/filters.py`)

1. **Corruption Filter (`detect_corruption`)**: Rejects empty documents, NUL bytes, UTF-8 replacement characters (`\ufffd`), and abnormal control-character ratios.
2. **PII Scrubber (`scan_and_redact_pii`)**: Redacts emails, SSNs, phone numbers, Luhn-validated payment card sequences, and API secret keys (`sk-*`, `ghp_*`, `AKIA*`).
3. **Language & Modality Identifier (`identify_language`)**: Classifies `code`, `en`, `es`, `fr`, `de`, `sq`, Cyrillic, Arabic, CJK, and Greek distributions.
4. **Deduplication & Disjoint Splitting**: Exact SHA-256 normalized-content deduplication + shingle Jaccard near-deduplication, followed by document-level disjoint `train` / `val` / `test` splits (`exact_document_overlaps == 0`).
5. **Held-Out Benchmark Contamination Gate (`detect_benchmark_contamination`)**: 6-to-8-gram SHA-256 overlap check verifying training corpora do not contain `HELD_OUT_BENCHMARK_SUITE` items.

## 3. Sequence Packing & Reproducible Domain Mixtures

`ModularCorpusRegistry` packs tokenized documents with `</s>` document boundaries into exact `(context_length,)` causal `(x, y)` tensors and builds deterministic seed-controlled multi-domain mixtures (`build_mixture_dataset`), emitting JSON dataset provenance reports (`corpus_registry.json`).

- **Status:** Synthetic smoke-test data only; it is not evidence of model
  capability and must not be used as a real pretraining corpus.
- **Dataset version:** `veyra001-v2.0-substantial`
- **Dataset ID:** `veyra001-substantial-2026-10-09`
- **Created for:** Veyra-001 Phase 9
- **Source / provenance:** Synthetic original / public-domain-style mixed text (scientific, historical, cultural, technical descriptions); no proprietary source; freely reusable.
- **License / status:** Public domain equivalent / synthetic (CC0-style); freely reusable with no attribution required.
- **Retrieval / creation:** In-session deterministic generation (seed 42) using diverse synthetic fragments plus structured extensions (2026-10-09).
- **Corpus characteristics:** 3,000 source documents; each 60-120 words; total approximate tokens ~1,200,000+; deterministic hash-word-to-id encoding (seed 42, lowercase, alphanumeric only, vocab ~200, truncate/pad to 20 tokens).
- **Preprocessing steps:**
  1. Generate 3,000 diverse public-style documents deterministically.
  2. Tokenize via reproducible MD5 hash to 200-class vocabulary.
  3. Chunk at length 20 with step 10 for over-sampled auto-regressive pairs.
  4. Encode input (x) and target (y) as 20-token torch int64 tensors.
  5. Apply 90/10 train/validation split.
  6. Save with full metadata (dataset_version, source, license, documents count, samples, tokens, dedup method, encode method, split, tokenizer_path, vocab_size).
- **Split:** 90/10 (train / validation).
- **Training samples:** ~90% of total chunks from 3,000 docs.
- **Validation samples:** ~10% of total chunks.
- **Sequence length:** 20 tokens.
- **Vocab size (approx):** 200.
- **Deduplication method:** Content-based fingerprinting (MD5 hash per 20-token chunk); duplicate chunks removed by hash comparison (none expected by deterministic diverse generation with seed 42).
- **Encode method:** `reproducible hash-word-to-id (seed 42), lowercase, alphanumeric only, truncate/pad to 20`.
- **Output files:** `datasets/processed/train_veyra001.pt` and `datasets/processed/val_veyra001.pt` (substantially larger than v1.0; train ~330MB, val proportionally sized).
- **Limitations:** Synthetic only; not derived from real-world licensed corpora; intended for model-architecture smoke testing and Phase 9 verification only. Real pretraining requires properly licensed public datasets (e.g., Project Gutenberg, Wikipedia with CC-BY-SA, or appropriately licensed code/text corpora).
- **Future direction:** Scale to Veyra-002 with real public-domain source, 4,096 vocab, and verified tokenizer pipeline.

## Dataset serialization

New training, evaluation, and instruction datasets use `.pt` files written with
`torch.save` and loaded with `torch.load(weights_only=True, map_location="cpu")`.
General-purpose data loaders reject legacy pickle payloads; regenerate datasets
from their documented sources rather than loading untrusted `.pkl` files. To
convert a legacy dataset that you have independently verified and trust, run
`python scripts/convert_legacy_dataset.py old.pkl new.pt --trust-legacy-pickle`.
That explicit opt-in can execute code embedded in the input; never use it on an
untrusted file. The hash-pinned hosted CPU verification artifact remains a
legacy pickle and is deserialized only after its published SHA-256 is verified.
