# Soren WP20 - Tokenizer Artifact/Tooling Triage

Work package: **WP20 (tokenizer artifact/tooling repair)**
Worktree: `C:\Users\Admin\AppData\Local\Temp\opencode\wt-tok`
Branch: `feature/soren-wp20-tokenizer-repair`
Interpreter: `C:\Users\Admin\AppData\Local\Temp\opencode\soren-venv\Scripts\python`
Environment: `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, Windows 11 (win32), no network in tests,
`tokenizers 0.21.0`.

## Commands and before/after results

```powershell
$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'
python -m pytest tests/unit/test_tokenizer_artifacts.py tests/unit/test_tokenizer_integrity.py `
  tests/unit/test_tokenizer_v2.py tests/unit/test_tokenizer_and_data_v5.py -q
```

`tests/unit/test_tokenizer_and_data.py` does not exist on this branch; the four files above
are the complete tokenizer test set.

| Run | Result |
|---|---|
| Before | **8 failed, 6 passed** |
| After | **14 passed** |

Adjacent suites that call `train_tokenizer`/`save_tokenizer`:
`tests/unit/test_soren_dataset_manifests.py` and `tests/unit/test_model.py` - together with the
four files above: **58 passed** after the repair (see "Test adjustments" below).

## Root cause

`ml/tokenizer/train_tokenizer.py` had been regressed by a later merge. The baseline commit
`b17a9b1` ("Complete Veyra platform hardening and baseline") already contained the intended
implementation: full ByteLevel initial alphabet, `ByteLevel(add_prefix_space=False)`,
`TemplateProcessing` EOS post-processor, `FileExistsError` on overwrite, the minimum
vocabulary check, and the `--release-root` / `--release-version` release CLI. The current file
had lost all of that, so every failure below was a symptom of the same regression.

Observed defects before the repair (reproduced directly):

- `ByteLevel(add_prefix_space=True)` pre/post-processing prepended a space, so
  `"ordinary English text"` decoded as `" ordinary English text"`.
- No `initial_alphabet`, so bytes absent (or below `min_frequency`) in the corpus were
  silently dropped: `"several"` -> `"seeral"`, `"0123456789"` -> `"1"`, `"Prime"` -> `"rime"`.
- The EOS template was assigned to `tokenizer.processor`, which is not a `tokenizers`
  attribute (the real one is `post_processor`), so `encode()` never appended `</s>`.
- `save_tokenizer` overwrote existing files instead of refusing.
- Missing corpora were treated as empty text (`ValueError` instead of `FileNotFoundError`).
- The CLI had no `--release-root` / `--release-version` and always wrote an unmanifested file,
  contradicting `docs/tokenizer_architecture.md`.

## Repair

`ml/tokenizer/train_tokenizer.py` was rewritten to the `b17a9b1` design merged with the
synthetic-corpus guard that the current branch added:

- full sorted ByteLevel `initial_alphabet` and `BPE(unk_token="<unk>")` - every UTF-8 byte is
  representable, so round-trips are exact;
- `ByteLevel(add_prefix_space=False)` pre-tokenizer and ByteLevel decoder, no space injection;
- `TemplateProcessing(single="$A </s>", ...)` set on `post_processor`;
- `vocab_size` must be at least `256 + 3` (ByteLevel alphabet + special tokens), checked before
  corpus checks;
- `FileNotFoundError` for a missing corpus, `ValueError` ("empty") for an empty/whitespace
  corpus, `ValueError` ("synthetic") for a too-short corpus unless the synthetic smoke fallback
  is explicitly enabled;
- `save_tokenizer` refuses to overwrite;
- CLI publishes an immutable versioned release by default (`--release-root`,
  `--release-version`, manifest with SHA-256 and training config); an explicit `--output`
  keeps the legacy unmanifested layout;
- `allow_synthetic_for_testing` is accepted as the documented test-facing alias of
  `allow_synthetic` (docs/TOKENIZER.md). When supplied it takes precedence; both enable the
  smoke-test fallback only.

## Test adjustments (documented, not silent)

| Test | Change | Why |
|---|---|---|
| `tests/unit/test_model.py::test_tokenizer_train_encode_decode` | `vocab_size=32` -> `vocab_size=512` | 32 is below the required 259 (ByteLevel alphabet + 3 special tokens). At `b17a9b1` this smoke test used 512; the 32 came from the same regressed merge. Assertions are unchanged. |
| `tests/unit/test_soren_dataset_manifests.py::test_tokenizer_round_trip_reports_legacy_trainer_limits` | Builds a legacy `ByteLevel(add_prefix_space=True)` tokenizer explicitly instead of calling `train_tokenizer` | The test guards that `tokenizer_round_trip` reports legacy defects instead of silently passing. Since the trainer is now lossless, the legacy configuration is constructed in-test so the checker invariant is still exercised. |

No assertion was weakened or removed.

## Historical artifacts

`datasets/processed/*` was not modified (verified with `git status`). All existing tokenizer
files still load. They remain non-lossless where they always were: for example
`datasets/processed/tokenizer_veyra004.json` decodes `"hello world"` as `" hello world"`
(leading space), which `tokenizer_round_trip` correctly reports. Newly trained tokenizers do
not inherit that defect, and no historical artifact was rewritten or re-bound to new weights.

## Files changed

- `ml/tokenizer/train_tokenizer.py`
- `tests/unit/test_model.py`
- `tests/unit/test_soren_dataset_manifests.py`
- `docs/SOREN_TOKENIZER_TRIAGE.md` (this file)
