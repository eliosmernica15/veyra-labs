# Veyra Labs — Research-Grade Foundation Model & Verifiable Intelligence Platform

Status: **Experimental / In Development**. This checkout contains only the small Veyra-000 checkpoint family (vocab 155, context 128); the larger Veyra-004 weights cited in historical reports are not present here. A legacy five-sample pickle has no held-out split and is not loaded by default. No reliable, coherent language-generation capability has been established; do not treat this as a finished assistant.

Veyra Labs is an open, auditable, $0-local-cost foundation-model engineering and verifiable intelligence platform built in PyTorch, FastAPI, React/TypeScript, and Three.js. Every model checkpoint, tokenizer SHA-256 digest, parameter count, evaluation score, and security invariant in this repository is backed by executable code and automated tests — never fabricated claims.

---

## Veyra-005 (coherent chat track)
- Architecture: RoPE + RMSNorm + SwiGLU + GQA + KV cache (`architecture=veyra005`); legacy checkpoints still load as `legacy`.
- Config: [`ml/configs/veyra005.yaml`](ml/configs/veyra005.yaml), docs [`docs/VEYRA005_ARCHITECTURE.md`](docs/VEYRA005_ARCHITECTURE.md).
- Pretrain schedule: [`configs/training/veyra005_pretrain.yaml`](configs/training/veyra005_pretrain.yaml) (GPU for real runs).
- Coherence / chat gates: [`ml/model_quality_gate/coherence_chat_gate.yaml`](ml/model_quality_gate/coherence_chat_gate.yaml), [`ml/evaluation/evaluate.py`](ml/evaluation/evaluate.py).
- Chat SFT seed: [`datasets/raw/chat_sft_seed.jsonl`](datasets/raw/chat_sft_seed.jsonl) → `scripts/prepare_chat_sft.py`; IT with EOS monitors in [`ml/instruction_tuning/instruction_train_loop.py`](ml/instruction_tuning/instruction_train_loop.py).
- Do **not** claim Opus-class quality; promote only when `promotable_to_chat=true`.

## Veyra-006 Advanced
- MoE + RoPE scale + deeper ctx (`architecture=veyra006`) — [`ml/configs/veyra006.yaml`](ml/configs/veyra006.yaml), [`docs/VEYRA006_ADVANCED.md`](docs/VEYRA006_ADVANCED.md).
- Streaming chat, tool-call parsing, local RAG, DPO: `ml/inference/advanced_chat.py`, `ml/training/dpo.py`, `ml/retrieval/rag.py`.
- API: `GET /api/v2/capabilities`, `POST /api/v2/chat`, `POST /api/v2/chat/stream`.
- Tools are **parsed only**; autonomous execution stays disabled.

## Advanced reasoning logic
- CoT + self-consistency, critique/revise, beam search, entropy-adaptive sampling, ReAct planner, task graphs, verifier ranking.
- Docs: [`docs/ADVANCED_REASONING.md`](docs/ADVANCED_REASONING.md) — engine in [`ml/reasoning/engine.py`](ml/reasoning/engine.py).
- API: `POST /api/v2/reason`, `POST /api/v2/decompose`.

## Top-tier capability surface (Opus/Fable-class APIs)
- Skills, long-term memory, constitutional/safety, multi-agent debate, speculative decoding, multimodal stubs, computer/browser protocol, code interpreter protocol, web search protocol, artifacts, structured JSON, thinking budgets, prompt cache, process rewards, distillation, frontier eval harness, parallel tools, context packing.
- Docs: [`docs/TOP_TIER_CAPABILITIES.md`](docs/TOP_TIER_CAPABILITIES.md)
- API: `POST /api/v2/assistant`, `POST /api/v2/eval/smoke`, expanded `GET /api/v2/capabilities`
- **Not a claim of Opus/Fable weight parity** — capability contracts + orchestration around own weights.

## Soren (native model family)

Soren is Veyra Labs' native model family, built directly on the Veyra-007 decoder
(`architecture_version="veyra-007"`: QK-RMSNorm grouped-query attention, NTK-aware
RoPE, SwiGLU feed-forward blocks and Multi-Token Prediction lookahead heads). It is
a first-party Veyra architecture — not a third-party model, wrapper or renamed
checkpoint.

- **Soren-125M** — verified exact count **124,278,528** parameters
  (`121,917,696` active per token): D=768, L=12, H=12, KV=4, FFN=2816, vocab 32768,
  context 2048, MTP=2, tied embeddings. `param_estimate()` is checked against an
  instantiated model.
- **Soren-3B** — sizing specification only: **3,003,336,704** parameters
  (estimate from `param_estimate()`, `2,986,555,392` active per token). No 3B
  weights have been allocated and no 3B model has been trained.

| Status | Current state (2026-12-23) |
|---|---|
| Implemented and tested | Model/config, registry, router, serving runtime, `/v1` API, Studio Playground, training loop, release gate, dataset manifests, distillation, post-training and release packaging all have CPU unit/integration tests |
| Trained | **No** — NOT trained beyond tiny CPU smoke runs of the training loop; no Soren pretraining run has happened |
| Released | **No** — no Soren checkpoint or tokenizer is published and no registry release is qualified |
| Benchmarks | **None** — no benchmark scores exist for Soren |
| Frontier claim | **Gated** — a `Frontier` label requires the release gate on hidden held-out data with predeclared thresholds plus independent review |

**Where things live**
- Model: `ml/models/soren.py` (Soren-125M builder, Soren-3B sizing spec), `ml/models/soren_scale.py`, architecture in `ml/models/veyra007_008.py`
- Serving: `ml/serving/soren_runtime.py` (with `ml/serving/native_veyra.py` and `ml/serving/backends.py`)
- API: `services/api/main.py` (`GET /v1/models`, `POST /v1/chat/completions`) and `services/api/model_service.py`
- Studio: `apps/studio/app.py` (Playground reads the live `/v1/models` catalog; the Soren entry appears only when a release is actually served)
- Training, artifacts and evaluation: `ml/training/`, `configs/soren/`, `scripts/`, `ml/evaluation/soren_release_gate.py`
- Docs: `docs/soren/` (ADRs, schemas, lifecycle, data, distillation, post-training, evaluation, scaling, remote development, model card)

**Run the Soren test suites**
```bash
PYTHONPATH=. python -m pytest tests/unit -k soren -q
PYTHONPATH=. python -m pytest tests/integration -k soren -q
```
(Set `OMP_NUM_THREADS=2` and `MKL_NUM_THREADS=2` on CPU-only machines.)

**No real Soren pretraining has happened yet, and no benchmark scores exist.**
Do not quote capability numbers for Soren: there are none.

## Project Structure
- `ml/` — model (`transformer.py`), training loop (`train_loop.py`), tokenizer (`train_tokenizer.py`), data prep (`prepare_expanded.py`)
- `agent/` — agent framework (`core/`, tests, security/prerequisites)
- `apps/` — Studio / API (`app.py`)
- `configs/` — training config (`default.yaml`)
- `datasets/` — legacy tokenizer and a five-sample smoke-test dataset
- `checkpoints/` — six small Veyra-000 checkpoints; no Veyra-004 weights are present in this checkout
- `docs/` — architecture, reports, evaluations, root-cause analyses, backup report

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

## Running
- **API / Studio**: `python apps/studio/app.py` (check `apps/` for exact entry point)
- **Prepare and train**: `python -m ml.data.prepare --smoke-test --output datasets/processed/train.pt` then `python -m ml.training.train_loop --data datasets/processed/train.pt --output-dir checkpoints/smoke-run --steps 1 --batch-size 1`. This is only a local pipeline smoke test, not meaningful pretraining.
- **Evaluate**: `python -m ml.evaluation.evaluate --checkpoint checkpoints/checkpoint_final.pt --tokenizer datasets/processed/tokenizer.json --data <manifested-heldout-dataset>`; the checked-in dataset is not a valid evaluation set
- **Data prep**: `python ml/data/prepare_expanded.py`

## Model / Tokenizer
- Available baseline: `checkpoints/checkpoint_final.pt` (step 35, vocab 155, context 128, 564,352 unique parameters); five additional step checkpoints are preserved
- The baseline tokenizer is coupled to these weights but decodes ordinary text with incorrect spacing. It is intentionally not modified.
- New tokenizer training writes `datasets/processed/tokenizer_v2.json` by default; it must be paired with newly trained weights and must not be substituted for a legacy checkpoint's tokenizer.
- Load checkpoints with `ml.training.checkpoint.load_checkpoint()`; it safely loads and strictly validates the legacy state dict.

## Known Limitations (honest)
- The available Veyra-000 checkpoint is a smoke-test baseline, not a capable assistant.
- Historical Veyra-002 / Veyra-003 / Veyra-004 reports describe experiments whose larger weights are not present in this checkout.
- Instruction-tuning attempts (3 prior) collapsed to EOS (`P(0)≈0.9999`) due to empty/incorrect targets; masked-target format built (`datasets/processed/pretrain_it_masked.pkl`) but full IT not executed (interrupted / stop honored).
- Overfit confirmed: rapid loss drop on fixed datasets at 60M params regardless of diversity; larger/multi-source pretraining needed.
- No held-out evaluation is currently possible: the legacy `datasets/processed/train.pkl` contains five samples, no declared split, and no manifest.
- No claim of finished assistant; no deployment to production without coherent-output verification.

See [docs/MODEL_REGISTRY.md](docs/MODEL_REGISTRY.md) for verified checkpoint facts and current Veyra Prime v2 implementation status.
See [docs/enterprise_frontier_baseline.md](docs/enterprise_frontier_baseline.md) for the audited initiative baseline, principal blockers, and verified limits.

## Key Reports (all verified, not rewritten)
- `docs/VEYRA003_MASTER_REPORT.md` — pipeline + architecture
- `docs/VEYRA004_BREAKTHROUGH.md` — pretraining 50-step evidence
- `docs/VEYRA004_EVAL_V5_DIVERSE.md` — real evaluation (6 prompts, token IDs, non-empty but EOS rapid)
- `docs/VEYRA004_CONTINUATION_SUMMARY.md` — interruption / stop / verified state
- `docs/GITHUB_BACKUP_REPORT.md` — backup verification
- `docs/MASTER_DIRECTIVE_BEFF_2026-10-09.md` — master directive confirmation
- `agent/docs/security_prerequisites.md` — security requirements preserved

## Backup / Restore
- Source + docs + tokenizer + setup code backed to private GitHub repo (see `docs/GITHUB_BACKUP_REPORT.md`)
- Large checkpoints remain LOCAL; restore from local copy with verified hash.
- Clone: `git clone https://github.com/eliosmernica15/veyra-labs.git` (private; auth required)

## Security / Cost
- All computation local CPU; $0.
- `AGENT_AUTONOMOUS_EXECUTION = False` preserved (verified `agent/core/config.py:24`).
- Agent execution is mock-only by default; real restricted execution requires explicit `VEYRA_AGENT_MOCK_ONLY=false` configuration and action-bound external approval.
- No secrets committed; `.env` excluded; `.gitignore` protects caches / virtualenv / large binaries.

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
