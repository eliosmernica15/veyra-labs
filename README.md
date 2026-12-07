# Veyra Labs — Research-Grade Foundation Model & Verifiable Intelligence Platform

Veyra Labs is an open, auditable, $0-local-cost foundation-model engineering and verifiable intelligence platform built in PyTorch, FastAPI, React/TypeScript, and Three.js. Every model checkpoint, tokenizer SHA-256 digest, parameter count, evaluation score, and security invariant in this repository is backed by executable code and automated tests — never fabricated claims.

---

## Key Platform Capabilities

1. **Versioned Transformer Architectures (`ml/models/`)**
   - **`Veyra-005` (`ml/models/veyra005.py`)**: Pre-`RMSNorm` (FP32 variance), Rotary Positional Embeddings (`RoPE`) in Q/K, `SwiGLU` feed-forward networks, Grouped-Query Attention (`GQA`), PyTorch `scaled_dot_product_attention` (`SDPA`), exact `VeyraKVCache` prefill/decode separation, and repetition/frequency/presence sampling penalties.
   - **`Veyra-006-MoE`**: Top-$k$ Sparse Mixture-of-Experts with differentiable load-balancing auxiliary loss.
   - **Backward-Compatible Unified Loader (`ml/models/loader.py`)**: Prioritizes `.safetensors` + `metadata.json` and `torch.load(..., weights_only=True)` while preserving full compatibility with historical `Veyra-000` (564,992 params, local `checkpoints/*.pt`) and `Veyra-004 v5` (60.2M params, GitHub Release `veyra004-v5-cpython-v3.14.7-ctx512-20261010`).

2. **Versioned Tokenizer & Licensed Multi-Domain Data Pipeline (`ml/tokenizer/`, `ml/data/`)**
   - **`veyra-tok-v5.0` (`ml/tokenizer/schema.py`)**: NFC + individual digit splitting + Byte-Level BPE, deterministic special tokens (`0..9` preserving `</s>=0, <pad>=1, <unk>=2`), `VeyraChatTemplate` with response-only SFT loss masking, and SHA-256 checkpoint-tokenizer binding.
   - **Governance & Filters (`ml/data/filters.py`, `ml/data/corpus_registry.py`)**: Mandatory license/provenance verification, PII scrubbing (email/SSN/phone/Luhn card/API keys), corruption & language identification, 6-to-8-gram benchmark contamination detection, sequence packing, and zero-synthetic-fallback enforcement.

3. **Hardware-Aware Training, SFT, DPO/ORPO & Verifiable Reasoning (`ml/training/`, `ml/instruction_tuning/`, `ml/reasoning/`)**
   - `HardwareInspector` pre-flight feasibility gate, `WarmupCosineScheduler`, `AnomalyMonitor`, `EarlyStoppingController`, SQLite + JSON `ExperimentTracker`, and bit-equivalent RNG/optimizer/scheduler deterministic checkpoint resume.
   - Multi-turn tool-aware SFT with EOS-collapse detection, plus **DPO** and reference-free **ORPO** alignment.
   - 8-stage `VeyraReasoningEngine` with deterministic `SafeMathVerifier`, `ConstraintSatisfactionVerifier`, isolated `python -I` `SandboxedCodeVerifier`, and `FactualIntegrityVerifier`.

4. **Intelligence Runtime, Veyra Code, Hybrid RAG & Multimodal (`agent/core/`, `ml/rag/`, `ml/multimodal/`)**
   - `VeyraOrchestrator` (12 specialist roles), `SixLayerMemorySystem` (SQLite-backed with hash-chained immutable `execution_audit` layer), and Pydantic JSON-schema `TypedToolRouter` enforcing `AGENT_AUTONOMOUS_EXECUTION = False` and HMAC-SHA256 human approvals.
   - `VeyraCodeAnalyzer`: Python AST + TS/JS/Rust/Go/C++ symbol indexing, dependency graphs, static bug/vulnerability scanning, and controlled `inspect -> plan -> diff -> sandbox_test -> verify -> summarize` SWE workflows.
   - `HybridRAGEngine`: Multi-format ingestion (`PDF`, `DOCX`, `HTML`, `MD`, `TXT`, `JSON`, `CSV`, code), Okapi BM25 + dense vector embeddings + RRF reranking + prompt-injection quarantine.
   - `ml/multimodal/encoders.py`: `VeyraVisionEncoder` (ViT + MLP projector), `VeyraVoiceEncoder` (STFT log-Mel + VAD), and `VeyraSpatialMotionEncoder` (permutation-invariant 3D point cloud + 6-DoF kinematic safety verifier).

5. **3D Veyra Studio (`apps/studio-3d/`) & Hardened FastAPI Backend (`services/api/main.py`)**
   - Interactive **React 18 + TypeScript + Three.js** 3D observatory covering all 23 research & governance sections, clearly distinguishing structural config geometry from live PyTorch forward-pass tensor norms and head entropies.
   - Hardened FastAPI server (`Depends(verify_api_key)`, rate limiting, singleton model lifecycle, SSE `/api/generate/stream`, WebSocket `/ws/studio`, default `127.0.0.1` bind).

---

## Quickstart ($0 Local CPU)

```bash
# 1. Set up Python environment & run full verification suite (197+ tests)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt tokenizers safetensors pypdf python-docx psutil
PYTHONPATH=. .venv/bin/pytest tests/ agent/tests/ -v

# 2. Execute bounded Veyra-005 pretrain + SFT + ORPO + benchmark pipeline (~6s on CPU)
PYTHONPATH=. .venv/bin/python3 scripts/run_bounded_veyra005_pipeline.py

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
