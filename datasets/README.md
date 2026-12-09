# Dataset Directory

## `datasets/raw/`
- User-provided or downloaded raw text files.
- All sources must be documented with license/provenance.
- Do not include private, restricted, or proprietary data.

## `datasets/processed/`
- Processed outputs (`tokenizer.json`, `train.pkl`, etc.).
- Reproducible from licensed manifests via `ml/data/prepare_licensed_corpus.py`.
- Veyra-005 coherent-chat target: `licensed_ctx2048_seed42/` at **context_length=2048**.

## Tokenizer policy
- Prefer existing `tokenizer_veyra004.json` (vocab 4096) for continuity.
- Retrain only when saturation metrics force it (`ml/tokenizer/train_tokenizer.py`).
- Synthetic tokenizer text requires `--allow-synthetic` and is **smoke-only**.

## Veyra-005 corpus rebuild

```bash
# After CPython (or other licensed) sources + manifest are on disk:
python3 scripts/prepare_veyra005_corpus.py \
  --manifest path/to/licensed_manifest.json \
  --tokenizer datasets/processed/tokenizer_veyra004.json \
  --output-dir datasets/processed/licensed_ctx2048_seed42 \
  --context-length 2048
```

Production mode enforces a minimum train token floor (default 100k) and sets `synthetic_fallback=false`. Use `--smoke` only for fixtures.

## Current checkout contents
- `sample.txt` — synthetic smoke text only.
- Large CPython corpora / Veyra-004 pkl trees may be local-only (gitignored). See `docs/DATASETS.md` and `datasets/source_research_manifest.json`.

## Veyra-005 chat seed: unverified smoke fixture

The 30 records in `raw/chat_sft_seed.jsonl` are preserved as committed in
master for provenance. Their `example.org` address is a reserved placeholder,
**not an upstream source**. The stated human authorship, CC0 grant, attribution,
and `rights_verified` flags have not been independently established. The
three committed `chat_sft_*.pkl` files inherit those unverified claims and must
not be treated as approved external data or a representative training corpus.
Instruction training requires an explicit human review tied to the input source
SHA-256 and non-placeholder provenance, or an explicit non-promotable
`--allow-unverified-smoke` for local tests only. This command-line attestation
is not proof of identity or legal rights. Preserve the historical files; replace
claims only when the actual author and rights holder can be verified.
