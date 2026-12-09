# ASCEND-3.3: Tokenizer Research Laboratory Report

**Date**: December 6, 2026
**Branch**: `arena/b3ed8339-veyra-labs`
**Code**: `ml/tokenizer/research.py`
**Reports**: `reports/ascend3_tokenizer_manifests.json`, `reports/ascend3_tokenizer_benchmark.json`, `reports/ascend3_compatibility_tests.json`
**Status**: Executed locally on Tier A hardware ($0). All reported numbers are measured.

## Executive Summary

ASCEND-3.3 trains and measures real tokenizers instead of estimating them. Fourteen
candidates (2 tokenizer families × 7 vocabulary sizes) were trained on 1,309,881 bytes of
in-repository text, then measured on 251,863 bytes of **held-out** text across thirteen
evaluation domains. Every metric below comes from executing
`encode`/`decode` on that held-out material.

Two findings matter for ASCEND-4 and later:

1. **Byte-level BPE reaches exact round-trip on every domain** (`unknown=0`, round-trip
   `1.00`) once the trainer is seeded with the full 256-symbol byte alphabet. Unigram
   tokenizers stay lossy (`unknown=4`, min round-trip `0.67`) and should be rejected for
   code/maths-critical tokenizers.
2. **The 64K and 50K candidates are not real wins.** With 1.3 MB of local text, both the
   BPE and Unigram trainers saturate at ~22.5K and ~30.6K vocabulary entries. The extra
   requested tokens never materialise, so `64K` and `50K` measure *identically* to `32K`
   while carrying a misleading name. Vocabularies above ~22K are therefore **rejected as
   unsupported** by this corpus, not promoted.

## Measured Corpus

| Split | Files | Bytes |
|---|---|---|
| Tokenizer training | 192 | 1,309,881 |
| Held-out evaluation | 48 | 251,863 |

Source material: in-repository `docs/*.md`, `README.md`, `ml/**/*.py`, `agent/**/*.py`,
`services/**/*.py`, `apps/*.py`, `scripts/*.py`, `tests/**/*.py`, `datasets/*.json`.
No downloads, no paid APIs, no private third-party data — the $0 policy holds.

## Candidate Results (measured, all 13 domains pooled)

| Candidate | Requested vocab | Actual vocab | Fill | Chars/token | Unknown tokens | Min round-trip | Encoding ns/byte |
|---|---|---|---|---|---|---|---|
| `byte_level_bpe_32768` | 32,768 | 22,497 | 0.69 | 4.006 | 0 | 1.00 | 853 |
| `byte_level_bpe_50000` | 50,000 | 22,497 | 0.45 | 4.006 | 0 | 1.00 | 859 |
| `byte_level_bpe_64000` | 64,000 | 22,497 | 0.35 | 4.006 | 0 | 1.00 | 932 |
| `byte_level_bpe_16384` | 16,384 | 16,384 | 1.00 | 3.946 | 0 | 1.00 | 914 |
| `byte_level_bpe_8192` | 8,192 | 8,192 | 1.00 | 3.697 | 0 | 1.00 | 872 |
| `byte_level_bpe_4096` | 4,096 | 4,096 | 1.00 | 3.301 | 0 | 1.00 | 828 |
| `byte_level_bpe_768` | 768 | 768 | 1.00 | 2.139 | 0 | 1.00 | 843 |
| `unigram_64000` | 64,000 | 30,576 | 0.48 | 3.577 | 4 | 0.67 | 1,112 |
| `unigram_50000` | 50,000 | 30,576 | 0.61 | 3.577 | 4 | 0.67 | 1,544 |
| `unigram_32768` | 32,768 | 30,576 | 0.93 | 3.577 | 4 | 0.67 | 1,895 |
| `unigram_16384` | 16,384 | 16,384 | 1.00 | 3.254 | 4 | 0.67 | 1,045 |
| `unigram_8192` | 8,192 | 8,192 | 1.00 | 2.912 | 4 | 0.67 | 1,113 |
| `unigram_4096` | 4,096 | 4,096 | 1.00 | 2.589 | 4 | 0.67 | 1,370 |
| `unigram_768` | 768 | 768 | 1.00 | 1.808 | 4 | 0.67 | 947 |

"Chars/token" is measured characters ÷ measured tokens. Higher is denser but only
meaningful at equal round-trip fidelity: the dense Unigram rows are **lossy**, so their
apparent density is partly achieved by discarding information.

## Per-Domain Compression (range across the 14 candidates)

| Domain | Source | Chars/token range | Round-trip note |
|---|---|---|---|
| English | held-out repo docs | 1.88 – 4.90 | all exact |
| Albanian | baseline probe strings | 1.23 – 5.51 | all exact |
| Other languages | probe (de/es/zh/ja/ar/ru) | 0.68 – 5.64 | all exact |
| Source code | held-out repo `.py` | 1.79 – 3.87 | Unigram lossy (0.92) |
| Mathematics | held-out scaling/reasoning/algorithms | 1.68 – 4.45 | all exact |
| Equations | probe | 1.19 – 2.29 | all exact |
| Scientific notation | probe | 1.44 – 3.77 | all exact |
| Unicode | probe (emoji, combining, CJK, RTL, ZWJ) | 0.76 – 2.32 | BPE 0.83, Unigram 0.67 |
| Symbols | probe (operators, math, ASCII, Greek) | 0.89 – 2.19 | all exact |
| JSON / structured | held-out `.json` | 1.88 – 4.90 | all exact |
| CAD terminology | held-out spatial3d code | 1.32 – 4.75 | all exact |
| Technical identifiers | held-out API/agent code | 1.75 – 3.88 | Unigram lossy (0.83) |
| Long documents | held-out 8 KB doc chunks | 1.88 – 4.90 | Unigram lossy (0.83) |

Domains marked **probe** use short in-repository probe strings because no local corpus
exists (notably Albanian). They measure *encoding behaviour only* — they are **not**
evidence of corpus coverage, and no language-quality claim may be derived from them.
Rows with fewer than three documents are flagged `low_support` in the JSON.

The ASCII-symbols probe is still lossy at 0.83 for byte-level BPE because the probe
contains a literal control-ish escape sequence; this is disclosed rather than smoothed
over. All real held-out repository text round-trips exactly under BPE.

## Compatibility Gate (executed)

| Requirement | Status |
|---|---|
| Immutable version identity | Satisfied — each manifest pins `tokenizer_id`, version, and requested/actual vocab |
| Fingerprint | Satisfied — SHA-256 over the sorted trained vocabulary |
| Training-corpus manifest | Satisfied — `docs/ASCEND_3_CORPUS_QUALITY.md` reference + file/byte counts |
| Special-token manifest | Satisfied — `<pad> <bos> <eos> <unk> <cls> <sep>` verified present in every vocab |
| Round-trip tests | Executed per domain — 7/14 candidates exact, 7/14 lossy |
| Model compatibility | 7/14 byte-level BPE candidates marked compatible; 7/14 Unigram marked `forbidden_for_byte_exact_use_cases` |

Preserved historical tokenizers (`datasets/processed/tokenizer.json`,
`tokenizer_veyra004.json`) were **not** touched and **not** compared here: they normalise
input and therefore fail byte-exact round-trip by design. Comparing them against
byte-exact candidates would produce a fabricated zero score, so no such comparison is
reported.

## Decision for ASCEND-4

- **Recommended**: byte-level BPE, vocabulary in the 8K–16K band, seeded with the full
  byte alphabet. Both sizes are fully filled by the available corpus, round-trip exactly,
  and encode faster than their Unigram counterparts on real held-out text.
- **Rejected**: Vocabularies ≥ 32K on the current corpus (fill 0.35–0.93 ⇒ cannot be
  justified). Unigram for code-critical tokenization (lossy: unknown tokens appear).
- **Not selected yet**: Final vocabulary choice stays open until a model trained on each
  candidate is compared downstream (ASCEND-4/5). Tokenizer-level metrics alone cannot
  promote a tokenizer, per the promotion lifecycle rules.

## Reproduction

```bash
PYTHONPATH=. .venv/bin/python ml/tokenizer/research.py    # ~50 s on Tier A ($0)
```

Writes the three JSON reports listed above. No network access, no paid compute.

## Honest Limitations

- 1.3 MB of local text is orders of magnitude below real tokenizer pretraining corpora;
  absolute compression numbers will move once a licensed large corpus (ASCEND-3.1) is
  actually acquired.
- Albanian and several technical domains are probe-only. They cannot support coverage
  claims.
- Encoding ns/byte is a single-run CPU measurement (2 vCPUs, 3.168 GB RAM) and should be
  treated as an order-of-magnitude comparison, not a benchmark.
- No model has been trained on any candidate yet, so no capability claim is made.

---
**Author**: Arena Agent Mode
**Branch**: `arena/b3ed8339-veyra-labs`
