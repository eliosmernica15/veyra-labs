# Veyra Labs — Research-Grade Foundation Model & Verifiable Intelligence Platform

Veyra Labs is an open, auditable, $0-local-cost foundation-model engineering and verifiable intelligence platform built in PyTorch, FastAPI, React/TypeScript, and Three.js. Every model checkpoint, tokenizer SHA-256 digest, parameter count, evaluation score, and security invariant in this repository is backed by executable code and automated tests — never fabricated claims.

---

## Key Platform Capabilities (Phases 0–11 + VEYRA GENESIS)

1. **Versioned Transformer & Hybrid Architectures (`ml/models/`, `ml/cognitive/`)**
   - **`Veyra-007` (`veyra-007` Dense & `veyra-007-moe` Shared+Routed MoE in `ml/models/veyra007_008.py`)**: Per-head `QK-RMSNorm`, NTK-scaled `RoPE`, Grouped-Query Attention (`GQA`), Multi-Token Prediction (`mtp_num_heads >= 1`) auxiliary lookahead heads, DeepSeek-style always-on Shared Expert + Top-$k$ Routed SwiGLU Experts with Router Z-Loss + capacity telemetry, and live `NeuralDiagnosticsInspector` (SVD effective-rank collapse, Shannon entropy, MoE routing CV, grad norms).
   - **`Veyra-008-Hybrid` (`veyra-008-hybrid`)**: Interleaves $O(T d_h^2)$ Gated Delta-Rule associative linear attention layers with periodic exact GQA global-anchor layers.
   - **`Veyra-005` & `Veyra-006-MoE` (`ml/models/veyra005.py`)** + **6-Pillar Typed Cognitive Architecture (`ml/cognitive/interfaces.py`)**: Versioned `CognitiveEnvelope` strictly separating native model weights from retrieved evidence and deterministic verifiers.
   - **Backward-Compatible Unified Loader (`ml/models/loader.py`)**: Seamlessly loads `Veyra-000` (`564,992` params, preserved `.pt`), `Veyra-004`, `Veyra-005`, `Veyra-006`, `Veyra-007`, and `Veyra-008` in `.safetensors` or `.pt`.

2. **Decontaminated Multi-Domain Corpus, Replay SFT & Verifiable-Reward GRPO (`ml/data/`, `ml/post_training/`)**
   - **`veyra-tok-v5.0`**: NFC + individual digit splitting + Byte-Level BPE (`vocab=768` in Genesis run), strict 6-to-8-gram held-out benchmark decontamination gate, and structural code-priority language identification (`9/9` Python files classified `"code"`).
   - **Post-Training & RL (`ml/post_training/grpo.py`)**: Multi-turn tool-aware SFT + DPO/ORPO/KTO + 50/50 pretraining-replay curriculum mixing + Group Relative Policy Optimization (**GRPO**) driven strictly by deterministic verifiers on separate Dense (`820,736` params) and Sparse MoE (`1,560,064` params) lineages.

3. **Reasoning 2.0, SymPy Math/Science Lab & Veyra Algorithm Lab (`ml/reasoning/v2.py`, `ml/algorithms/`)**
   - `AdaptiveReasoningController`, `SymPyMathLab` (symbolic identity proofs, root-verified equations, calculus, `dsolve` ODEs, exact rational linear algebra, number theory), `PropositionalLogicVerifier` (exact DPLL CNF refutation), `ScientificWorkflowEngine`, and `FailureDrivenLearningStore`.
   - `ml/algorithms/`: Certified Dijkstra, Dinic Max-Flow == Min-Cut duality, Tarjan SCC, $O(N \log N)$ LIS, KMP, Andrew 2D Convex Hull, Count-Min Sketch, plus `AlgorithmLabEngine` (16-step synthesis, 40/40 differential fuzzing against brute-force oracles, and empirical asymptotic $O(N)$ curve fitting).

4. **Veyra Code 2.0, Build Engine, 16 Typed Tools & Research Hybrid RAG (`agent/core/veyra_code_v2.py`, `ml/rag/research_engine.py`)**
   - Incremental SHA-256 cached polyglot AST/CFG/DFG indexer, `ReproductionFirstDebugger` (enforcing pre-patch failure & automatic rollback on failed fix), `VeyraBuildEngine` (5-stage persistent multi-file project synthesis), 16 typed schema-checked tools + `LongHorizonTaskDAG` (`AGENT_AUTONOMOUS_EXECUTION = False`), `HybridEvidenceRetriever` + `EvidenceGraphBuilder` (inter-document contradiction detection), and `TokenAwareContextCompressor`.

5. **Trained Multimodal Hub, Spatial 3D glTF/GLB Engine, Quantization & 26-Section 3D Studio**
   - `GenesisMultimodalHub` (`ml/multimodal/genesis_multimodal.py`): Trained & evaluated on disjoint held-out splits across Vision, Log-Mel Audio, Temporal Video, and 3D Point Clouds (`100%` held-out accuracy vs `0–25%` random-init baseline).
   - `ml/spatial3d/`: Watertight procedural 3D primitives (Euler $V-E+F$ & half-edge manifold validator, mesh repair, voxel LOD simplification), Möller–Trumbore ray-casting, $SE(3)$ forward kinematics, and lossless Khronos **glTF 2.0 / `.glb` binary** round-trip codec.
   - `ml/inference/`: Prefix-hash KV-cache store (`424 tok/s` warm CPU decode) + Dynamic INT8 & Symmetric Groupwise INT4 (`7.11x` linear compression) quality audit.
   - `apps/studio-3d/`: 26-section React 18 + TypeScript + Three.js studio adding **Genesis Algorithm Lab**, **Genesis 3D Creation Lab**, and **Model Intelligence Lab**.

---

## Quickstart ($0 Local CPU)

```bash
# 1. Set up Python environment & run full verification suite (197+ tests)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt tokenizers safetensors pypdf python-docx psutil
PYTHONPATH=. .venv/bin/pytest tests/ agent/tests/ -v

# 2. Execute full VEYRA GENESIS pipeline (Dense + MoE pretrain, SFT, ORPO, GRPO, Multimodal, glTF/GLB & Benchmarks)
PYTHONPATH=. .venv/bin/python3 scripts/run_genesis_pipeline.py

# 3. Start FastAPI backend & 3D Veyra Studio
PYTHONPATH=. .venv/bin/python3 -m services.api.main
cd apps/studio-3d && npm install && npm run dev
```

---

## Documentation Index (`docs/`)

- [`PHASE0_BASELINE_AUDIT.md`](docs/PHASE0_BASELINE_AUDIT.md) — Forensic baseline audit, SHA-256 artifact inventory & discrepancy reconciliation
- [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) — `Veyra-004`, `Veyra-005` & `Veyra-006-MoE` architecture & exact parameter formulas
- [`MODEL_REGISTRY.md`](docs/MODEL_REGISTRY.md) — Promotion lifecycle (`Research` → `Accepted`/`Rejected`) & verified checkpoints
- [`TOKENIZER.md`](docs/TOKENIZER.md) — `veyra-tok-v5.0` Byte-Level BPE + digit splitting, special tokens & chat template masking
- [`DATASETS.md`](docs/DATASETS.md) — Licensing governance, PII/corruption/contamination filters & `ModularCorpusRegistry`
- [`TRAINING.md`](docs/TRAINING.md) — Hardware feasibility, deterministic resume, SFT & DPO/ORPO alignment
- [`EVALUATION.md`](docs/EVALUATION.md) — 6-track benchmark harness, 8-stage verifiable reasoning & bounded run metrics
- [`AGENT_RUNTIME.md`](docs/AGENT_RUNTIME.md) — 12-specialist orchestrator, 6-layer SQLite memory & typed JSON-schema tool router
- [`CODING_INTELLIGENCE.md`](docs/CODING_INTELLIGENCE.md) — `VeyraCodeAnalyzer` AST indexing, dependency graph, vuln scanner & SWE loop
- [`RAG_SYSTEM.md`](docs/RAG_SYSTEM.md) — Multi-format ingestion, BM25 + dense vector RRF & untrusted-content quarantine
- [`MULTIMODAL.md`](docs/MULTIMODAL.md) — Vision ViT, Voice STFT/VAD & Spatial 3D point-cloud / 6-DoF kinematic encoders
- [`STUDIO_3D.md`](docs/STUDIO_3D.md) — React + Three.js 3D Veyra Studio architecture & 23 research views
- [`SECURITY.md`](docs/SECURITY.md) — Threat model, symlink-safe sandbox, HMAC approvals, shell-free terminal & API hardening
- [`API.md`](docs/API.md) — FastAPI REST, SSE & WebSocket endpoint reference
- [`TESTING.md`](docs/TESTING.md) — Unit, integration, adversarial security & smoke test matrix
- [`REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) — Deterministic seeds, RNG resume & preserved SHA-256 digests
- [`ROADMAP.md`](docs/ROADMAP.md) — Completed Phases 0–11 & next multi-GPU scaling milestones
- [`GENESIS_MASTER_REPORT.md`](docs/GENESIS_MASTER_REPORT.md) — **VEYRA GENESIS** master index linking all 17 `GENESIS_*.md` architecture, ablation, RL, algorithm, 3D spatial, quantization & frontier benchmark reports
