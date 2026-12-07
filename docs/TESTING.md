# Veyra Testing & Verification Guide

## 1. Test Suites Overview

| Suite | Path | Coverage |
|---|---|---|
| Agent Core & Security | `agent/tests/` (124 tests) | `WorkspaceSandbox` symlink/race defense, `ApprovalSystem` HMAC tokens, `TerminalCommandEnforcer` `shell=False` allowlists, `SafeguardProtector`, `AuditLogger` HMAC hash chain, `AgentLoop` & adversarial red-team suite |
| Veyra-005 / 006 Architecture | `tests/unit/test_veyra005.py`, `tests/unit/test_model.py` | Exact dense/untied/MoE parameter counts, RMSNorm FP32 stability, RoPE norm/shift invariance, causal leakage prevention, KV-cache prefill/decode exact equivalence, Safetensors round-trip, legacy Veyra-000 `.pt` loading |
| Tokenizer & Data Governance | `tests/unit/test_tokenizer_and_data_v5.py`, `test_data.py`, `test_stage_b_c_data.py` | `veyra-tok-v5.0` lossless multilingual/code/math/JSON round-trip, digit splitting, chat template response-only masking, SHA-256 checkpoint-tokenizer binding, PII/corruption/contamination filters, `ModularCorpusRegistry` |
| Training Engine & Resume | `tests/unit/test_training_engine_v5.py`, `test_training_validation.py` | `HardwareInspector` feasibility gate, `WarmupCosineScheduler`, `AnomalyMonitor`, `EarlyStoppingController`, SQLite `ExperimentTracker`, bit-equivalent mid-run deterministic checkpoint resume |
| Post-Training, Reasoning & Eval | `tests/unit/test_post_training_and_eval_v5.py` | Multi-turn tool-aware SFT, empty-target rejection, EOS-collapse detector, DPO & ORPO alignment, 8-stage `VeyraReasoningEngine`, isolated `python -I` coding sandbox, `ModelBenchmarkHarness` & `PromotionGateEngine` |
| Runtime, Veyra Code, RAG & Multimodal | `tests/unit/test_intelligence_rag_multimodal_v5.py` | 6-layer SQLite memory + immutable audit chain, `TypedToolRouter`, `VeyraCodeAnalyzer` AST/dep/vuln/SWE workflow, multi-format `HybridRAGEngine` + prompt-injection quarantine, Vision/Voice/Spatial encoders |
| FastAPI Integration | `tests/integration/test_api.py` | `/api/health`, `/api/system`, `/api/checkpoints`, `/api/generate`, SSE `/api/generate/stream`, `/api/reasoning/verify`, Bearer auth `401` & rate limit `429` |
| End-to-End Smoke | `tests/smoke/test_end_to_end.py` | Full data -> train -> checkpoint -> evaluate verification |

## 2. Commands

```bash
# Run complete Python test suite (197+ tests)
PYTHONPATH=. .venv/bin/pytest tests/ agent/tests/ -v

# Run bounded Veyra-005 pretrain -> SFT -> ORPO -> benchmark pipeline (~6s on CPU)
PYTHONPATH=. .venv/bin/python3 scripts/run_bounded_veyra005_pipeline.py

# Typecheck & build 3D Veyra Studio
cd apps/studio-3d && npm run build
```

## Integration tests (requires backend running)
```bash
# Start backend first
python -m services.api.main
# In another terminal
python -m pytest tests/integration/test_api.py -v
```

## Manual smoke test
```bash
# 1. Dataset
python ml/tokenizer/train_tokenizer.py --raw datasets/raw/sample.txt --vocab-size 4096 --output datasets/processed/tokenizer.json

# 2. Data prep
python ml/data/prepare.py --raw datasets/raw/sample.txt --tokenizer datasets/processed/tokenizer.json --output datasets/processed/train.pt --smoke-test

# 3. Train
python ml/training/train_loop.py --data datasets/processed/train.pt --steps 50 --batch-size 4 --lr 1e-3

# 4. Load and generate
python ml/inference/generate.py --checkpoint checkpoints/checkpoint_final.pt --tokenizer datasets/processed/tokenizer.json --prompt "The quick brown fox" --max-new-tokens 20

# 5. Evaluate
python ml/evaluation/evaluate.py --checkpoint checkpoints/checkpoint_final.pt --tokenizer datasets/processed/tokenizer.json
```

All tests must pass; failures must be reported honestly.
