# GENESIS-14G: Master Verification & Reproducibility Report

## 1. One-Command Reproducibility
```bash
# 1. Run full 208-test unit, security, integration & Genesis verification suite:
PYTHONPATH=. .venv/bin/pytest tests/ agent/tests/ -q

# 2. Run linter verification across all Python modules:
.venv/bin/ruff check --select E9,F63,F7,F82 ml/ agent/ services/ scripts/ tests/

# 3. Reproduce full Genesis corpus, Dense & MoE training, GRPO, Multimodal, 3D glTF/GLB & Benchmark suite (~84s on CPU):
.venv/bin/python scripts/run_genesis_pipeline.py

# 4. Build production TypeScript + Three.js 3D Studio bundle:
cd apps/studio-3d && npm run build
```

## 2. Preserved Historical Artifact Checksums (Verified Untouched)
- `checkpoints/checkpoint_final.pt`: `69f4a114c1a12d879ec52761a8fa02e809dd9fb7be8a8a67f7cf1c358d60afec` (`564,992` params)
- `datasets/processed/tokenizer.json`: `c6a6bef165cf2d68eb76787acfc564ddef7a1b44011d32718089baa5112800b8`
- `datasets/processed/tokenizer_veyra004.json`: `47ccdfb870d203c002c65c64e199aeb0ec7b36fc9a91e2826fd2c7d9f0456c4d`
- `checkpoints/veyra005_nano_v1/`: Preserved intact for direct baseline comparison.

## 3. Summary of Verified GENESIS Deliverables (`17` Reports in `docs/GENESIS_*.md`)
1. `docs/GENESIS_BASELINE_AUDIT.md` (`GENESIS-0`)
2. `docs/GENESIS_COGNITIVE_ARCHITECTURE.md` (`GENESIS-1`)
3. `docs/GENESIS_FOUNDATION_ARCHITECTURES.md` (`GENESIS-2`)
4. `docs/GENESIS_SCALING_AND_ABLATIONS.md` (`GENESIS-2B`)
5. `docs/GENESIS_DATA_AND_TOKENIZER.md` (`GENESIS-3 & 4`)
6. `docs/GENESIS_POST_TRAINING_AND_RL.md` (`GENESIS-5`)
7. `docs/GENESIS_REASONING_AND_MATH_SCIENCE.md` (`GENESIS-6`)
8. `docs/GENESIS_ALGORITHM_LAB.md` (`GENESIS-7`)
9. `docs/GENESIS_VEYRA_CODE_AND_BUILD_ENGINE.md` (`GENESIS-8 & 9`)
10. `docs/GENESIS_AGENTIC_AND_TOOL_INTELLIGENCE.md` (`GENESIS-10`)
11. `docs/GENESIS_MEMORY_AND_RESEARCH_RAG.md` (`GENESIS-11`)
12. `docs/GENESIS_MULTIMODAL_TRAINING.md` (`GENESIS-12`)
13. `docs/GENESIS_SPATIAL_3D_ENGINE.md` (`GENESIS-13`)
14. `docs/GENESIS_INFERENCE_AND_QUANTIZATION.md` (`GENESIS-14A`)
15. `docs/GENESIS_3D_STUDIO_LABS.md` (`GENESIS-14B`)
16. `docs/GENESIS_FRONTIER_BENCHMARK_REPORT.md` (`GENESIS-14C`)
17. `docs/GENESIS_EXPERIMENT_LAB_LEDGER.md`, `docs/GENESIS_SECURITY_AND_GOVERNANCE.md`, `docs/GENESIS_SCALING_ROADMAP_TIERS.md`, and `docs/GENESIS_MASTER_REPORT.md`.
