# VEYRA GENESIS — Phase 0 Reality Verification & Capability Baseline Audit

**Date**: 2026-12-07 (UTC)  
**Repository**: `https://github.com/eliosmernica15/veyra-labs`  
**Active Branch**: `arena/b3ed8339-veyra-labs` (status: `active`, branched from `6f611a687776e3785fcfa90ec97d7f9d86963f85`)  
**Current HEAD prior to Genesis commits**: `9f005bc` (`feat(runtime-studio-docs): add 6-layer memory, Veyra Code, Hybrid RAG, multimodal encoders, 3D Studio & docs`)

---

## 1. Git Worktree, Structured Commits & Service Health Inspection

- **Structured Commit Lineage on `arena/b3ed8339-veyra-labs`** (preserved untouched):
  1. `6f611a6` — `Merge pull request #6: harden Veyra security and API baseline` (`master` base)
  2. `ecbbbb7` — `feat(security): complete Phase 0 baseline audit and Phase 1 API/sandbox/approval hardening`
  3. `3e5c838` — `feat(model-data): add Veyra-005/006-MoE, Safetensors loader, veyra-tok-v5.0 & corpus registry`
  4. `9f37beb` — `feat(training-eval): add hardware-aware training, SFT/DPO/ORPO, verifiable reasoning & promotion gates`
  5. `9f005bc` — `feat(runtime-studio-docs): add 6-layer memory, Veyra Code, Hybrid RAG, multimodal encoders, 3D Studio & docs`
- **Uncommitted Changes at Start of Genesis**: Clean working tree (`git status -s` shows only runtime-touched `runs/evaluation_result.json`).
- **Live Background Services**:
  - `Veyra API Server` (`uvicorn` PID `3197` on `0.0.0.0:8000`): Healthy (`/api/health` -> `200 OK`, `/api/studio/overview` -> `200 OK`).
  - `3D Veyra Studio` (`vite` PID `2782` on `0.0.0.0:5173`): Healthy (`npm run build` clean; proxying `/api` and `/ws`).
- **Test Baseline**: `196 passed in 8.64s` across `tests/` and `agent/tests/`.

---

## 2. Verified Hardware, Compute & $0 Resource Limits

| Resource | Verified Value | Genesis Tier Classification |
|---|---|---|
| CPU | Intel Xeon @ 2.60 GHz (`1` physical core / `2` logical threads, AVX2 + AVX-512 + AVX512-VNNI) | **Tier A** (Local CPU) |
| Memory (RAM) | `3,939 MiB` total / `~3,119 MiB` available (`0 MiB` swap) | Strict cap: keep peak RSS `< 2,200 MiB` |
| Disk | `20.34 GiB` total / `13.53 GiB` free (`128 MB` Arena turn-end patchset cap) | Keep binary `.pt`/`.safetensors` git-ignored |
| GPU / CUDA | `cuda_available = False` (`0` GPUs, `0 MiB` VRAM) | No GPU hardware in sandbox |
| Python / Torch | Python `3.11.2`, PyTorch `2.15.0`, `sympy 1.14.0`, `networkx 3.6.1`, `numpy 2.4.6`, `safetensors 0.8.0`, `tokenizers 0.23.3` | Zero-cost local toolchain |

---

## 3. Forensic Critique of the Phases 0–11 `veyra-005-nano` Experiment (`853,120` Params)

Direct inspection of `checkpoints/veyra005_nano_v1/`, `datasets/processed/veyra005_bounded_v1/`, and `runs/benchmark_comparison.json` reveals **six concrete scientific limitations and defects** that Genesis must address honestly rather than glossing over:

1. **Zero Raw Task Competence on Held-Out Reasoning, Math & Code**:
   - In `runs/benchmark_comparison.json`, all three `veyra-005-nano` checkpoints (`pretrain`, `sft`, `orpo`) scored **`0.0` raw model accuracy** on mathematics (`0/4`), **`0.0`** on logical reasoning (`0/2`), and **`0.0` syntax validity / `0.0` pass@1** on programming (`0/2`). Only the external `SafeMathVerifier` achieved `1.0`.
   - **Conclusion**: Phases 0–11 proved pipeline mechanics (loss decreased `6.2915 -> 5.1208`, SFT val loss `5.1701 -> 3.2198`), *not* learned native reasoning or coding competence.
2. **Under-Trained Token-to-Parameter Ratio**:
   - `veyra-005-nano` (`853,120` params) saw only `12,288` tokens (`24` steps $\times 4 \times 128`) — **0.014 tokens/parameter** vs the Chinchilla compute-optimal ~20 tokens/parameter (`~17M` tokens for 853K params).
3. **Statistically Trivial SFT & ORPO Sample Sizes**:
   - SFT used only `6` templated conversations (`1` val, `1` test).
   - ORPO used only `4` preference pairs (`3` train, `1` val), and `pre_val_preference_accuracy` was **already `1.0` before step 1** (`post_val_preference_accuracy = 1.0`), meaning the 1-sample validation accuracy had zero statistical power (`p = 0.5`).
4. **Silent Intra-Corpus Train/Test 10-gram Span Overlap**:
   - `datasets/processed/veyra005_bounded_v1/code_splits/dataset_report.json` recorded `"contamination_check": {"clean": false, "ngram_span_overlaps": 1}` between `train` doc index `1` and `val`/`test` (shared boilerplate copyright/import header across two repo Python files), which `ModularCorpusRegistry` logged to JSON without raising or stripping shared boilerplate.
5. **Language Heuristic Misclassified Python Files as English**:
   - `dataset_report.json` reported `"language_distribution": {"code": 1, "en": 8}` on 9 `.py` files because English docstrings/comments triggered `en` stopword counts ahead of Python AST/keyword density.
6. **Untrained Random-Weight Multimodal & MoE Components**:
   - `Veyra-006-MoE` was unit-tested (`test_veyra005.py`) but had **no trained corpus checkpoint**.
   - `VeyraVisionEncoder`, `VeyraVoiceEncoder`, and `VeyraSpatialMotionEncoder` (`ml/multimodal/encoders.py`) executed with **randomly initialized weights** — validating tensor shapes, VAD energy thresholds, and PointNet permutation symmetry, *not* learned visual/audio/spatial representations.

---

## 4. Complete Capability Verification Matrix (Starting Point for Veyra Genesis)

Classification key required by Directive 1:
- `Implemented and tested` | `Implemented but incompletely tested` | `Architecture scaffold only` | `Prototype` | `Demonstrated on real data` | `Demonstrated on independently held-out data` | `Not implemented` | `Not accessible in the current environment`

| Subsystem / Feature | Phase 11 Claim | Verified Genesis Classification | Evidence & Honest Gap Analysis |
|---|---|---|---|
| `Veyra-000` local `.pt` (`564,992` params) | Preserved baseline | **Demonstrated on real data** | Intact (`69f4a114...`), loads & generates; tiny `1.1 KB` corpus (`vocab=155`). |
| `Veyra-004 v5` (`60.2M` params, CPython 3.14.7) | Remote release baseline | **Not accessible in the current environment** (kept remote due to `722.7 MB` vs `128 MB` snapshot cap) | Verified SHA-256 `7aaee496...` on GitHub Release; cannot download into local git snapshot without exceeding cap. |
| `Veyra-005` Dense (`RMSNorm`, `RoPE`, `SwiGLU`, `GQA`, `SDPA`, `KV-Cache`) | Validated architecture + Nano run | **Implemented and tested** + **Demonstrated on real data** (loss drop only) | `853K` Nano checkpoint lowered held-out perplexity, but `0%` raw math/logic/code accuracy at 24 steps. |
| `Veyra-006-MoE` Sparse Top-$k$ Router | Implemented & round-trip tested | **Implemented and tested** (no trained corpus checkpoint yet) | Forward/backward + Safetensors verified in unit tests; zero real-corpus training run yet. |
| `Veyra-007` (Shared-Expert + QK-Norm + Multi-Token Prediction) & `Veyra-008` (Gated Delta/Linear Hybrid Long-Context) | — | **Not implemented** | Core Genesis Section 3.1 target. |
| `veyra-tok-v5.0` Byte-Level BPE + Digit Splitting + Chat Masking | Implemented & tested | **Implemented and tested** | Lossless UTF-8/code/math round-trip & token-exact SFT masking verified. |
| `ModularCorpusRegistry` + Filters (`ml/data/`) | Multi-domain governance | **Implemented and tested** (with 2 defects found above) | Fix `identify_language` code priority and enforce strict train/test boilerplate/span decontamination. |
| Hardware-Aware Training Loop & Deterministic Resume | Implemented & tested | **Implemented and tested** | Exact RNG/optimizer/scheduler resume verified; needs activation/router collapse telemetry & INT8/quantized inference profiler. |
| Multi-turn SFT & DPO / ORPO (`sft_pipeline.py`) | Candidate checkpoints produced | **Prototype** (tiny 4–6 sample sets) | Needs larger verified multi-domain SFT/preference/GRPO-verifier datasets where raw held-out task accuracy measurably improves. |
| `VeyraReasoningEngine` (`ml/reasoning/engine.py`) | 8-stage verifier | **Implemented and tested** (regex-triggered, arithmetic + basic CSP) | Needs **Veyra Reasoning 2.0**: SymPy symbolic algebra/calculus/ODEs/proofs, SAT/DPLL propositional verifier, adaptive budget controller, Best-of-$N$/tree search, and failure-driven learning store. |
| `Veyra Algorithm Lab` (`ml/algorithms/`) | — | **Not implemented** | Core Genesis Section 7 target (graph/flow/DP/geometry/string/数据结构 synthesis, complexity analyzer, property-based & reference differential verifier, held-out challenge engine). |
| `Veyra Code` (`agent/core/veyra_code.py`) | AST index + vuln scan + SWE | **Implemented and tested** (file-level full rescan) | Needs **Veyra Code 2.0**: SHA-256 incremental symbol cache, call-graph & control-flow complexity analyzer, stack-trace root-cause debugger, and **Veyra Build Engine** (`agent/core/build_engine.py`). |
| `HybridRAGEngine` (`ml/rag/engine.py`) | Multi-format BM25 + FeatureHasher + RRF | **Demonstrated on real data** | Needs query decomposition/rewriting, source authority tiers, evidence/contradiction graph, and incremental chunk indexing. |
| Multimodal (`Vision`, `Voice`, `Spatial`) (`ml/multimodal/`) | Encoders & shape/VAD/kinematic checks | **Prototype** (untrained random weights; no video) | Needs **trained & held-out-evaluated** Vision/Audio/Video/3D encoders on real programmatic/synthetic-verified multimodal datasets with measurable held-out classification/retrieval accuracy. |
| 3D & Spatial Creation (`apps/studio-3d/`, geometry engine) | 3D Transformer Observatory | **Architecture scaffold only** (for 3D asset creation) | Studio visualizes Transformers, *not* 3D asset generation. Needs deterministic **3D Procedural Geometry, CSG/Mesh Repair, Raycast/BVH Collision & Validated glTF 2.0 / GLB Exporter** + 3D Studio Creation & Algorithm Labs. |
| Inference & Quantization Engine (`INT8`, prefix cache, TTFT/p95 telemetry) | Basic KV-cache + FastAPI | **Implemented but incompletely tested** | Needs dynamic INT8 weight-only/activation quantization, prefix KV-cache reuse, continuous batch scheduler, and TTFT/p50/p95/RAM profiler. |
| Frontier Comparison vs Claude Opus 5.5 / Claude Fable 5.2 | — | **Not accessible in the current environment** ($0/no external paid APIs) | Must benchmark native Veyra + Verifier-Augmented Veyra honestly on reproducible held-out suites (`GSM-Symbolic`, `MATH-Symbolic`, `CodeEval+`, `AlgoBench`, `3DBench`, `SecurityBench`) without fabricating external model scores. |

---

## 5. Genesis Execution Plan (GENESIS-0 through GENESIS-14)

1. **GENESIS-0 (Completed here)**: Forensic audit & capability matrix (`docs/GENESIS_BASELINE_AUDIT.md`).
2. **GENESIS-1 & 2 (`ml/cognitive/`, `ml/models/veyra007_008.py`, `ml/models/diagnostics.py`)**:
   - Typed 6-pillar **Veyra Cognitive Architecture** (`Foundation`, `Reasoning`, `Engineering`, `Agentic`, `Multimodal`, `Knowledge` interfaces).
   - **`Veyra-007`** (Dense/MoE with QK-RMSNorm, YaRN/NTK RoPE context scaling, Multi-Token Prediction `MTP` auxiliary heads, and DeepSeek-style Shared + Routed Sparse Experts with capacity/utilization diagnostics) and **`Veyra-008`** (Hybrid Gated Linear Recurrent Delta-Memory + Sliding-Window GQA long-context architecture).
   - Live forward/backward neural diagnostics (`Activation/Gradient/Entropy/Router-Imbalance/Representation-Collapse` inspector) + Empirical Scaling Lab comparing `Veyra-005`, `Veyra-006-MoE`, `Veyra-007-MTP`, and `Veyra-008-Hybrid` on real controlled budgets.
3. **GENESIS-3, 4 & 5 (`ml/data/`, `ml/training/`, `ml/post_training/`)**:
   - Fix the 2 corpus defects (`identify_language` code priority + strict span decontamination).
   - Build a rich, verified multi-domain corpus + curriculum & post-training pipeline (SFT + DPO/ORPO/KTO + **GRPO Verifiable-Reward RL**) and train native checkpoints (`veyra-007-genesis` dense & `veyra-007-moe-genesis`) until **measurable non-zero held-out generalization** is demonstrated on unseen structured completion, arithmetic/symbolic patterns, and tool-call formatting within Tier-A CPU budgets.
4. **GENESIS-6 & 7 (`ml/reasoning/v2.py`, `ml/science/`, `ml/algorithms/`, `agent/core/veyra_code_v2.py`, `agent/core/build_engine.py`)**:
   - **Veyra Reasoning 2.0 + Math/Science Lab**: SymPy exact algebra/calculus/ODE/linear-algebra/number-theory solver, DPLL SAT & propositional proof verifier, adaptive compute controller (Best-of-$N$ / beam search), and failure-driven learning store.
   - **Veyra Algorithm Lab (`ml/algorithms/`)**: Reference + optimized implementations, asymptotic empirical complexity fitter, property-based & differential verifier, and held-out **Algorithm Challenge Engine** across graphs (Dijkstra, Dinic max-flow, Kruskal MST, Tarjan SCC), DP, computational geometry (convex hull, KD-tree), strings (KMP, suffix array), compression (Huffman/LZ77), and scheduling.
   - **Veyra Code 2.0 & Veyra Build Engine**: Incremental SHA-256 AST/call-graph/CFG indexer, stack-trace root-cause debugger, quality scorer, and resumable end-to-end project builder (`requirements -> spec -> architecture -> implementation -> pytest verification -> packaging`).
5. **GENESIS-8, 9, 10 & 11 (`ml/spatial3d/`, `ml/multimodal/genesis_multimodal.py`, `ml/inference/engine.py`, `ml/rag/research_engine.py`)**:
   - **Veyra 3D & Spatial Intelligence 2.0 (`ml/spatial3d/`)**: Procedural/parametric mesh generator (box, UV-sphere, cylinder, torus, extrude, terrain heightfield), manifold/watertight/winding/normal validators, mesh repair & quadric-style decimation, BVH AABB ray-tracing, A* 3D pathfinding, CCD 2-link/multi-joint inverse kinematics, rigid-body Euler/Verlet physics step, and **spec-compliant binary `.glb` & `.gltf` 2.0 import/export**.
   - **Trained Multimodal Subsystems**: Trainable Vision, Voice, **Video temporal encoder**, and 3D Spatial encoders **actually trained and evaluated on held-out multi-class visual/audio/video/3D geometric recognition & cross-modal alignment tasks** on CPU (moving from untrained random weights to verified >85% held-out accuracy on structured geometric/spectral/temporal tasks, clearly scoped).
   - **Inference & Performance Engine**: Dynamic INT8 weight quantization (`torch.ao.quantization` / symmetric per-channel INT8), prefix KV-cache manager, continuous batching queue, and TTFT/p50/p95/RAM benchmark suite.
6. **GENESIS-12, 13 & 14 (`ml/evaluation/genesis_benchmarks.py`, `apps/studio-3d/`, `docs/GENESIS_*.md`)**:
   - Reproducible **Genesis Frontier Benchmark Suite**, **3D Veyra Genesis Studio** (adding the interactive **Algorithm Laboratory**, **3D Creation & GLB Export Laboratory**, and **Model Intelligence Laboratory**), all **17 required `docs/GENESIS_*.md` deliverables**, updated `README.md`, full test verification, and clean structured commits on `arena/b3ed8339-veyra-labs`.
