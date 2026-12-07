# GENESIS-3 & GENESIS-4: Corpus Engineering, Decontamination Fixes & Tokenizer v5.0

## 1. Two Baseline Corpus Pipeline Defects Fixed
During `GENESIS-0`, forensic inspection of `datasets/processed/veyra005_bounded_v1/` uncovered two silent data defects, both now fixed and regression-tested:
1. **Code Language Misclassification Fixed (`ml/data/filters.py`)**:
   - *Before*: `identify_language()` scored English prose stopwords in Python docstrings above code keywords, mislabeling 8 of 9 `.py` files as `"en"`.
   - *Fix*: Added structural code-line syntax detection (`def `, `class `, `import `, `from `, `async def `, `pub fn `, `export `) alongside expanded keyword density.
   - *Verified Result*: `genesis_code_v1` reports `language_distribution = {"code": 9}` (9/9 Python modules accurately tagged `"code"`), while `genesis_math_v1` reports `{"en": 9}`.
2. **Strict Held-Out Benchmark Decontamination Gate (`ml/data/corpus_registry.py`)**:
   - *Before*: `ingest_domain_corpus` only raised on exact whole-document SHA-256 matches, allowing partial n-gram span leaks to pass silently.
   - *Fix*: Enforced 8-gram external benchmark decontamination raising `ValueError` on any held-out benchmark span leak. Indeed, during `GENESIS` pipeline execution, this gate caught and blocked two 6-gram phrasing overlaps (`indices [28, 29]`) before training could start, which were immediately rewritten with disjoint vocabulary (`clean: True`, `0` exact overlaps, `0` 6-gram overlaps across all 40 training documents & curriculum pairs).

## 2. Tokenizer v5.0 (`datasets/processed/veyra007_genesis_v1/tokenizer_veyra007.json`)
- **Schema**: `veyra-tok-v5.0` / `veyra-chat-v5.0` (`ByteLevel-BPE-Digits`, NFC Unicode normalization, individual digit splitting `0-9` for exact multi-digit arithmetic compositionality).
- **Special Control Tokens**: `</s>` (0), `<pad>` (1), `<unk>` (2), `<s>` (3), `<|system|>` (4), `<|user|>` (5), `<|assistant|>` (6), `<|tool_call|>` (7), `<|tool_result|>` (8), `<|eot|>` (9).
- **Vocabulary & Provenance**: `vocab_size = 768`, `source_bytes = 45,169`, SHA-256 `b40abc8834b4537be5173e032124db1cdd766726692f51aec535eb1fba6b0357`, `tokenizer_roundtrip_ok = True`.
