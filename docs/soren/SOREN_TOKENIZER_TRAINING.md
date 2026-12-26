# Soren Tokenizer Training (WP41, master-plan section 7.4)

## Pipeline

`scripts/train_soren_tokenizer.py` trains a lossless ByteLevel BPE tokenizer
via the existing WP20 trainer (`ml/tokenizer/train_tokenizer.py`, extended
with an optional `special_tokens` argument whose default preserves the
legacy `</s>`/`<pad>`/`<unk>` behaviour), publishes a versioned release with
a SHA-256 manifest through `ml/tokenizer/artifacts.py`, and then verifies
the reloaded artifact. The orchestration lives in
`ml/tokenizer/soren_tokenizer.py`, including
`check_tokenizer_matches_config(tokenizer_path, config)`, which raises
`ValueError` when a tokenizer's actual `vocab_size` disagrees with a model
config (e.g. the Soren-125M config's `vocab_size=32768` in
`ml/models/soren.py`).

```text
python scripts/train_soren_tokenizer.py \
    --corpus <file-or-dir>            # .txt/.md/.py, repo-local only
    --vocab-size 32768 \
    --release-root artifacts/tokenizers \
    --release-version <optional>
```

Properties:

- All ten chat specials from `ml/tokenizer/schema.py` are registered at the
  stable schema IDs: `</s>=0`, `<pad>=1`, `<unk>=2`, `<s>=3`,
  `<|system|>=4`, `<|user|>=5`, `<|assistant|>=6`, `<|tool_call|>=7`,
  `<|tool_result|>=8`, `<|eot|>=9`. The manifest pins every ID.
- No Unicode normalizer is applied and the full ByteLevel alphabet is the
  initial alphabet, so encoding then decoding is an exact identity
  (whitespace, newlines/tabs, code, math, multilingual text, emoji, and
  literal special-token spellings all round-trip).
- An empty corpus is refused; the synthetic smoke fallback of the legacy
  trainer is never used here.
- Honesty: BPE with `min_frequency=2` can only use merges the corpus
  supports. The CLI prints requested vs. actual vocab sizes, warns when the
  request is not achievable, and records both in the manifest. A 32768
  vocabulary is never fabricated.

## Proof run (2026-12-26, pipeline proof -- NOT the production tokenizer)

Run once on a repo-local corpus with `--vocab-size 4096`:

- Corpus: `README.md` + all 161 files matching `docs/*.md` + the full source
  (incl. docstrings) of `ml/tokenizer/train_tokenizer.py`,
  `ml/tokenizer/artifacts.py`, `ml/models/soren.py`, and
  `ml/tokenizer/schema.py`, concatenated (in that order, newline-joined)
  into a temporary UTF-8 file. 165 source files, 709,823 chars.
  License: the repository's own files (this repo); nothing external, no
  network. Eleven legacy docs are cp1252-encoded and were transcoded to
  UTF-8 while concatenating: `docs/ITERATION_B_EVALUATION_COMPARE.md`,
  `docs/PHASE11_ITERATION_B_REPORT.md`, `docs/PHASE11_REPORT.md`,
  `docs/PHASE9_CODING_EVAL.md`, `docs/PHASE9_FINAL_FREE_GPU_REPORT.md`,
  `docs/PHASE9_REPORT.md`, `docs/PHASE9_STUDIO_RESULTS.md`,
  `docs/STEP_C_REGULARIZATION_PLAN.md`, `docs/VEYRA002_EVALUATION.md`,
  `docs/VEYRA002_STEP_A_EVALUATION.md`,
  `docs/VEYRA002_STEP_A_EVALUATION_CORRECTED.md`.
- Combined-corpus SHA-256:
  `1da9ab274ece06c01b8518e164819074c20c060bfe92801b2b5231b00b7319f0`
- Requested vocab size: **4096**
- Actual vocab size achieved: **4096** (the corpus had enough repeated
  merges for 4096, but 32768 is unreachable on this corpus)
- Round-trip validation: **passed** -- 20 built-in samples (whitespace/
  newline extremes, code, math/numbers, multilingual incl. Arabic, Hebrew,
  Greek, CJK and emoji, literal chat specials) plus the corpus sample;
  21 samples checked in the published manifest, before and after reload.
- Special-token IDs verified at the stable schema IDs 0..9 listed above.
- Tokenizer SHA-256:
  `e0ebb5c4ffb2ccc652b2683541cbf203a053bb24a08fd0ab9ea6e02f07d9bb09`
- Release version: `soren-bpe-4096-tok0.21.0-1da9ab274ece`
  (`tokenizer.json`, 265,344 bytes; deliberately not committed --
  `artifacts/tokenizers/` is gitignored. Regenerate with the command above
  from the corpus described here.)

Captured CLI output:

```text
Corpus: 1 file(s), 709823 chars, corpus_sha256=1da9ab274ece06c01b8518e164819074c20c060bfe92801b2b5231b00b7319f0
Requested vocab size: 4096
Actual vocab size: 4096
Round-trip validation: passed (20 samples, 4096 vocab)
Special token IDs: {'</s>': 0, '<pad>': 1, '<unk>': 2, '<s>': 3, '<|system|>': 4, '<|user|>': 5, '<|assistant|>': 6, '<|tool_call|>': 7, '<|tool_result|>': 8, '<|eot|>': 9}
tokenizer_sha256: e0ebb5c4ffb2ccc652b2683541cbf203a053bb24a08fd0ab9ea6e02f07d9bb09
Tokenizer-only release saved to .../soren-bpe-4096-tok0.21.0-1da9ab274ece
```

## Production 32k tokenizer

**This run is a pipeline proof, NOT the production tokenizer.** The
production 32k tokenizer requires the licensed corpus (Phase 6 rights
gate) with enough diverse text for 32,768 merges; training must then be
re-run with `--vocab-size 32768` on that corpus and the resulting artifact
bound to the Soren checkpoints by SHA-256, with
`check_tokenizer_matches_config` confirming `vocab_size == 32768` against
`soren_125m_config()` before any training or inference use.

## Tests

`tests/unit/test_soren_tokenizer32k.py` trains a small (512) tokenizer on a
synthetic corpus in `tmp_path` through the CLI path and asserts lossless
round-trip, all ten special IDs in the manifest, manifest SHA-256
verification, `check_tokenizer_matches_config` mismatch detection against
the real 32768 Soren config, corpus-too-small honesty (4096 requested,
actual smaller, warning printed, no crash), and empty-corpus refusal.
