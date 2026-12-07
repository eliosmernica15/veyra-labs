# Veyra Reproducibility Specification

## 1. Determinism Guarantees

1. **Tokenizer Determinism**: `build_versioned_bpe_tokenizer` records `tokenizer_sha256` and locks special token IDs `0..9` (`</s>=0, <pad>=1, <unk>=2, <s>=3, <|system|>=4, <|user|>=5, <|assistant|>=6, <|tool_call|>=7, <|tool_result|>=8, <|eot|>=9`).
2. **Dataset Split Determinism**: Both `prepare_licensed_corpus.py` and `ModularCorpusRegistry` group normalized SHA-256 deduplicated documents under a fixed `seed`, producing zero-overlap `train`/`val`/`test` splits with portable POSIX path strings (`ml/path_utils.py`).
3. **Training & Mid-Run Resume Determinism**: `ml/training/train_loop.py` seeds Python `random` and `torch.manual_seed` and persists `python_rng_state`, `torch_rng_state`, `cuda_rng_state`, `optimizer_state_dict`, `scheduler_state_dict`, and `scaler_state_dict`. Resuming mid-run reproduces identical step losses and model weights (`test_veyra005_train_safetensors_tracker_and_deterministic_resume`).
4. **KV-Cache Decode Equivalence**: `Veyra005ForCausalLM.generate(..., use_cache=True)` produces identical greedy token sequences to full-sequence uncached recomputation (`test_kv_cache_prefill_decode_matches_uncached_exactly`).

## 2. Exact Reproduction Steps ($0 Local CPU)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt tokenizers safetensors pypdf python-docx psutil
PYTHONPATH=. .venv/bin/pytest tests/ agent/tests/
PYTHONPATH=. .venv/bin/python3 scripts/run_bounded_veyra005_pipeline.py
```

## 3. Preserved Historical Artifact Digests

- `checkpoints/checkpoint_final.pt` (Veyra-000, 564,992 params, step 35): SHA-256 `69f4a114c1a12d879ec52761a8fa02e809dd9fb7be8a8a67f7cf1c358d60afec`
- `datasets/processed/tokenizer.json` (WordLevel, vocab 155): SHA-256 `c6a6bef165cf2d68eb76787acfc564ddef7a1b44011d32718089baa5112800b8`
- `datasets/processed/tokenizer_veyra004.json` (BPE, vocab 4096): SHA-256 `47ccdfb870d203c002c65c64e199aeb0ec7b36fc9a91e2826fd2c7d9f0456c4d`
- Remote Release `veyra004-v5-cpython-v3.14.7-ctx512-20261010/checkpoint_final.pt` (60.2M params): SHA-256 `7aaee496c5adff3f652a30d67b3bf12dc5438505364ea5a7582a869b43b2110b`
