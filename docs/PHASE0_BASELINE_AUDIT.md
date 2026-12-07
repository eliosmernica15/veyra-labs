# Veyra Labs — Phase 0 Baseline, Hardware, Security & Discrepancy Audit

**Date:** 2026-12-06 (UTC)  
**Branch:** `arena/b3ed8339-veyra-labs` (branched from `master` commit `6f611a687776e3785fcfa90ec97d7f9d86963f85`)  
**Principal Architect & Integration Owner:** Veyra Principal Engineering Workstream  
**Status:** Verified against live filesystem, checkpoint tensors, tokenizers, and test suites.

---

## 1. Specialist Workstream Charter & File Ownership

To maintain strict module boundaries without overlapping writes on critical model, security, or training files, the platform transformation is partitioned across twelve specialist engineering workstreams:

| # | Workstream | Primary Scope & Exclusive File Ownership |
|---|------------|------------------------------------------|
| 1 | **Foundation Model Research Agent** | `docs/VEYRA_005_RESEARCH.md`, `docs/MODEL_SCALING.md`, `ml/models/scaling.py` |
| 2 | **Transformer Architecture Agent** | `ml/models/veyra005.py`, `ml/models/loader.py`, `ml/models/transformer.py` (legacy compatibility), `docs/VEYRA_005_ARCHITECTURE.md` |
| 3 | **Training Infrastructure Agent** | `ml/training/hardware.py`, `ml/training/schedulers.py`, `ml/training/anomaly.py`, `ml/training/trainer.py`, `ml/training/train_loop.py`, `ml/training/checkpoint.py`, `ml/training/experiment_tracker.py`, `docs/TRAINING_GUIDE.md` |
| 4 | **Dataset & Tokenizer Engineering Agent** | `ml/tokenizer/schema.py`, `ml/tokenizer/chat_template.py`, `ml/tokenizer/train_tokenizer.py`, `ml/data/prepare_licensed_corpus.py`, `ml/data/corpus_registry.py`, `ml/data/filters.py`, `docs/DATASET_PROVENANCE.md` |
| 5 | **Post-Training & Reasoning Agent** | `ml/instruction_tuning/sft_pipeline.py`, `ml/instruction_tuning/preference.py`, `ml/reasoning/engine.py`, `ml/reasoning/verifiers.py`, `docs/INSTRUCTION_TUNING.md`, `docs/REASONING_ARCHITECTURE.md` |
| 6 | **Evaluation & Benchmarking Agent** | `ml/evaluation/framework.py`, `ml/evaluation/benchmarks.py`, `ml/evaluation/promotion_gate.py`, `ml/registry/registry_manager.py`, `docs/EVALUATION_METHODOLOGY.md`, `docs/BENCHMARK_RESULTS.md` |
| 7 | **Agentic Intelligence Agent** | `agent/orchestration/`, `agent/memory/`, `agent/coding/` (Veyra Code), `agent/retrieval/` (RAG), `docs/AGENT_ARCHITECTURE.md` |
| 8 | **Security Engineering Agent** | `agent/core/` security modules (`approval_system.py`, `workspace_sandbox.py`, `terminal_security.py`, `loop.py`, `safeguard_protection.py`, `secret_redaction.py`, `prompt_injection.py`), `docs/SECURITY_AUDIT.md` |
| 9 | **API & Runtime Agent** | `services/api/main.py`, `services/api/runtime.py`, `services/api/security.py`, `services/api/ws.py`, `docs/DEPLOYMENT.md` |
| 10 | **Multimodal & 3D Engineering Agent** | `ml/multimodal/vision.py`, `ml/multimodal/voice.py`, `ml/multimodal/motion_spatial.py`, `docs/MULTIMODAL_ARCHITECTURE.md` |
| 11 | **Studio UI/UX Agent** | `apps/studio_web/` (React + TypeScript + Three.js / React Three Fiber 23-section 3D Studio), `apps/studio/app.py` (Streamlit legacy preserved & fixed) |
| 12 | **Independent QA & Code Review Agent** | `tests/unit/`, `tests/integration/`, `agent/tests/`, `.github/workflows/`, `docs/EXPERIMENT_LOG.md`, `docs/PHASE0_BASELINE_AUDIT.md` |

---

## 2. Verified Hardware & Runtime Environment Report

All measurements below were captured directly from the live Linux sandbox environment (`uname -a`, `lscpu`, `free -h`, `df -h`, `nvidia-smi`, and Python `torch`):

| Resource | Verified Specification | Practical Implication |
|----------|------------------------|-----------------------|
| **OS / Kernel** | Linux `6.1.158+` x86_64 (KVM virtualized) | Standard POSIX isolation available; no Linux user-namespace elevation required for subprocess allowlists |
| **CPU** | Intel(R) Xeon(R) @ 2.60GHz — 1 physical core, 2 hardware threads (`AVX2`, `AVX-512F`, `AVX512_VNNI`) | Suitable for architecture validation, unit/integration testing, and micro-scale (<10M param) bounded CPU experiments |
| **System RAM** | 3.8 GiB total (~3.6 GiB available, **0 B swap**) | Strict OOM boundary at ~3.5 GiB RSS; large checkpoints (>700 MB) must not be loaded multiple times concurrently |
| **Disk Storage** | 21 GiB root filesystem (~14 GiB free after `.venv` setup) | Sufficient for code, datasets, React build, and small Safetensors checkpoints; avoid multi-GB artifacts |
| **GPU / CUDA** | **None (`No NVIDIA GPU detected`, `torch.cuda.is_available() == False`)** | Zero local GPU compute. BF16/FP16 CUDA paths must be guarded; CPU `bfloat16` autocast supported via AVX-512 |
| **Python / PyTorch** | Python `3.11.2`, PyTorch `2.15.0`, `tokenizers 0.23.3`, `safetensors 0.8.0`, `fastapi 0.165.2` | Supports `F.scaled_dot_product_attention`, `torch.amp.autocast("cpu", dtype=torch.bfloat16)`, `safetensors` |
| **Node.js / npm** | Node `v22.22.3`, npm `10.9.8` | Full local build toolchain available for React + TypeScript + Three.js 3D Veyra Studio |
| **Cost / Billing** | **$0.00** (no paid APIs, cloud GPUs, or billable external services configured) | Strict $0 budget enforced |

---

## 3. Verified Checkpoint & Artifact Inventory (Reconciled Against Docs)

Direct binary inspection (`torch.load(..., map_location="cpu")` + `sha256sum` + `md5sum`) revealed important discrepancies between `ARCHITECTURE_AUDIT.md` / `ml/registry/identities/Veyra-000.md` and actual files on disk:

### 3.1 Local `checkpoints/` Directory

| File | Size (bytes) | Actual Step | Actual Config | Actual SHA-256 | Actual MD5 | Notes & Discrepancy Reconciliation |
|------|--------------|-------------|---------------|----------------|------------|------------------------------------|
| `checkpoints/checkpoint_final.pt` | `6,826,181` | `35` | `vocab=155, ctx=128, dim=128, layers=4, heads=4, ffn=256` | `69f4a114c1a12d879ec52761a8fa02e809dd9fb7be8a8a67f7cf1c358d60afec` | `0532d002c497fa532d06d5bf5e100c2a` | **Veyra-000 Baseline (PRESERVED)**. Note: `Veyra-000.md` and `ARCHITECTURE_AUDIT.md` cite MD5 `c75c446f5bed615059565cf27aaea566`, whereas the committed Git blob has MD5 `0532d002c497fa532d06d5bf5e100c2a` (exact byte size `6,826,181` matches). Recorded `tokenizer_path` uses Windows backslashes (`datasets\processed\tokenizer.json`). |
| `checkpoints/checkpoint_step_10.pt` | `6,826,481` | `10` | `vocab=155, ctx=128, dim=128, layers=4, heads=4, ffn=256` | `17aa5fd123ad86f873b988c7a039ab8e3d1fcf044c90506dc55b5b546c95a451` | `31863b2dfdc5b7617128e3b3a30c7182` | **Discrepancy found**: `ARCHITECTURE_AUDIT.md` §2.10 claimed `checkpoint_step_10..50.pt` were ~60M param Veyra-004 checkpoints (`vocab=4096`). Direct tensor inspection proves all 5 files are `vocab=155`, `564,992`-param Veyra-000 smoke checkpoints! |
| `checkpoints/checkpoint_step_20.pt` | `6,826,481` | `20` | Same (`vocab=155`) | `ec6ee920ddb8f76af9ce35b8f0ff6ce0ba238eaaaf10937fd432fc3f9de16249` | `88f85461d801541154d3262607ad7eb9` | Veyra-000 intermediate |
| `checkpoints/checkpoint_step_30.pt` | `6,826,481` | `30` | Same (`vocab=155`) | `ec7b5b92b77a50bece5c1a990ae716008f2aeb5f57fdf2259e77543de0ed060b` | `91fde2a5156dfb91c9ff11d377ec4085` | Veyra-000 intermediate |
| `checkpoints/checkpoint_step_40.pt` | `6,826,481` | `40` | Same (`vocab=155`) | `5521016393c04e71e12f8a51eefde95c6429c6d5abd041ffc9104a2904abdc92` | `3eddaa586fc250ad66a4b653064bfac1` | Veyra-000 intermediate |
| `checkpoints/checkpoint_step_50.pt` | `6,826,481` | `50` | Same (`vocab=155`) | `4eb6124636a1db43323565ea065efb505e84aeec765dec2a11dcae1801bef16e` | `4fee7cd2e0f527ecee7b989ddcf094ef` | Veyra-000 step 50 |

### 3.2 Remote Private GitHub Release Artifacts (Verified via `gh release view`)

Release tag `veyra004-v5-cpython-v3.14.7-ctx512-20261010` holds the actual **Veyra-004 v5** (`~60.2M` params, `vocab=4096`, `embed=768, layers=8, heads=12, hidden=3072, ctx=512`) and CPython 3.14.7 dataset splits:
- `checkpoint_final.pt`: `722,729,765` bytes (~690 MB), SHA-256 `7aaee496c5adff3f652a30d67b3bf12dc5438505364ea5a7582a869b43b2110b` (preserved in GitHub release; not downloaded into Git working tree due to 128 MB patchset / `.gitignore` policy).
- `tokenizer_veyra004.json`: `269,842` bytes, SHA-256 `47ccdfb870d203c002c65c64e199aeb0ec7b36fc9a91e2826fd2c7d9f0456c4d` (also present locally in `datasets/processed/tokenizer_veyra004.json` with identical SHA-256!).
- `train.pkl` (88.8 MB), `val.pkl` (7.8 MB), `test.pkl` (10.6 MB), `provenance.json`, `cpython-doc-license-v3.14.7.rst`: CPython v3.14.7 PSF-2.0 corpus splits (`537` eligible documents, `6,089,345` total tokens).

---

## 4. Dataset & Tokenizer Inventory & Discrepancies

1. `datasets/processed/tokenizer.json`: Vocab size `155`, SHA-256 `c6a6bef165cf2d68eb76787acfc564ddef7a1b44011d32718089baa5112800b8`. Special tokens: `</s>=0, <pad>=1, <unk>=2`.
2. `datasets/processed/tokenizer_veyra004.json`: Vocab size `4096`, SHA-256 `47ccdfb870d203c002c65c64e199aeb0ec7b36fc9a91e2826fd2c7d9f0456c4d`. Special tokens: `</s>=0, <pad>=1, <unk>=2`.
   - **Discrepancy reconciled**: `ARCHITECTURE_AUDIT.md` §2.6 claimed `train_tokenizer.py` had a corrupted `"ER"` token at line 34; actual `train_tokenizer.py` line 34 has `("<unk>", 3)`, though its `TemplateProcessing` assigns IDs `1, 2, 3` while `BpeTrainer` assigns `0, 1, 2`! This mismatch in `train_tokenizer.py` is a real bug that we will fix in the versioned tokenizer subsystem (`ml/tokenizer/`).
   - **Synthetic fallback bug**: `train_tokenizer.py` and `ml/data/prepare.py` silently fall back to `"The quick brown fox..."` synthetic text if input < 200 chars. Production workflows must reject missing/tiny inputs unless `allow_synthetic_for_testing=True` is explicitly passed.
3. `datasets/processed/train.pkl`: `13,277` bytes, SHA-256 `0e68e3765fef20539dd8a6bbf8c1fd2c92831d28d87147a02e46bbb84af3ed3d`. Contains Windows path `datasets\processed\tokenizer.json`, causing `test_data_preparation_reproducible` to fail on Linux!

---

## 5. Baseline Test Suite Audit

Executed prior to any code modifications:
- `agent/tests/`: **114 passed, 0 failed** (`0.86s`).
- `tests/` (`unit` + `integration`): **43 passed, 2 failed** (`6.34s`).
  - **Failure 1 (`tests/integration/test_api.py::test_generate_needs_checkpoint`)**: Returns `404 Not Found` because `services/api/main.py` reads `recorded_tokenizer = "datasets\\processed\\tokenizer.json"` from `checkpoint_final.pt` without calling `resolve_portable_path()`, so `Path("datasets\\processed\\tokenizer.json").exists()` evaluates to `False` on Linux!
  - **Failure 2 (`tests/unit/test_data.py::test_data_preparation_reproducible`)**: Calls `load_tokenizer(Path(original.get("tokenizer_path")))` directly on `"datasets\\processed\\tokenizer.json"` without `resolve_portable_path()`.

---

## 6. Critical Architectural, Model & Security Findings

### 6.1 Model Architecture (`ml/models/transformer.py`)
1. `RotaryPositionalEmbedding` is dead code — defined at lines 36–55, never instantiated or called in `CausalSelfAttention` or `VeyraPrime`.
2. `VeyraPrime.__init__` creates `tok_embed`, overwrites `tok_embed.weight` with a fresh `nn.Parameter`, runs `apply(_init_weights)`, and ties `lm_head.weight = tok_embed.weight`. `Config.param_estimate()` double-counts `emb` and `head` even though weights are tied, and omits `pos_embed` and biases!
3. Uses `LayerNorm` and `GELU` instead of `RMSNorm` and `SwiGLU`; lacks Grouped Query Attention (GQA), PyTorch `F.scaled_dot_product_attention`, and KV caching.

### 6.2 API & Serving (`services/api/main.py`)
1. **Unprotected Routes**: `verify_api_key` and `check_rate_limit` are defined (lines 71–119) **but never wired via `Depends(verify_api_key)` to ANY endpoint**! Every route (`/api/generate`, `/api/evaluate`, etc.) is completely unauthenticated and un-rate-limited.
2. **Per-Request Weight Reloading**: `get_model()` is defined (lines 122–159) **but never called in `/api/generate`**! `/api/generate` reloads the `.pt` checkpoint and tokenizer from disk on every single HTTP request, and `/api/checkpoints` loads every `.pt` file into memory on every call.
3. **Host Binding**: `__main__` runs `uvicorn.run(app, host="0.0.0.0", port=8000)` instead of `API_HOST` (`127.0.0.1` default).
4. **Unsafe Deserialization**: `ml/training/checkpoint.py::load_checkpoint` uses `torch.load(..., weights_only=False)`.

### 6.3 Agent Security & Execution (`agent/core/`)
1. **Unauthenticated Approval Strings**: `ApprovalSystem.approve_action(action_id, approved_by="user")` accepts any arbitrary free-form string without cryptographic HMAC token verification or principal authentication, and `AgentLoop.step()` + `apps/studio/app.py` self-authorize programmatically (`authorize_action(approval=True, approved_by="studio-user")`).
2. **Symlink Check Gap**: `WorkspaceSandbox.resolve_path` calls `target = (base / file_path).resolve()` *before* `_check_symlink_traversal(target)`. Because `.resolve()` dereferences symlinks, `target.is_symlink()` on the resolved target is always `False`! Symlink checks must inspect the **unresolved** lexical path components (`base / file_path`) before `.resolve()`.
3. **Safeguard Coverage Incomplete**: `SafeguardProtection` omits `agent/core/audit_crypto.py`, `agent/core/audit.py`, `agent/core/loop.py`, `agent/core/resource_limits.py`, and `services/api/`.
4. **Secret Redaction Coverage**: `CryptographicAuditLogger.log()` writes `details` directly without passing through `SecretRedactor.redact_dict()`, risking secret leakage into `audit_crypto.jsonl`.
5. **Terminal Command Validation**: `TerminalCommandEnforcer` parses string commands and relies on substring blacklists (`dangerous_patterns`) for `python -c` rather than structured argument vectors and strict module/flag schemas without arbitrary `-c` code execution.

---

## 7. Prioritized Execution Roadmap (Phases 1–11)

1. **Phase 1 — Security & Infrastructure Hardening**: Fix symlink pre-resolution traversal, HMAC-authenticated human approval tokens, audit log redaction, expanded `SafeguardProtection`, structured `TerminalCommandEnforcer`, portable path resolution, API route authentication & rate limiting, and CI workflow expansion.
2. **Phase 2 — Veyra-005 / Veyra-006 Foundation Model Architecture**: Implement RMSNorm, RoPE in Q/K attention, SwiGLU, Grouped Query Attention (GQA), `F.scaled_dot_product_attention`, KV cache (prefill + incremental decode), repetition/frequency/presence penalties, MoE research layer (`Veyra-006-MoE` experimental option), exact parameter/memory estimator, and backward-compatible loader preserving Veyra-000 & Veyra-004.
3. **Phase 3 — Versioned Tokenizer & Provenance Data Pipeline**: Explicit special-token schema (`<s>`, `</s>`, `<pad>`, `<unk>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|tool_call|>`, `<|tool_result|>`, `<|eot|>`), versioned chat templates, SHA-256 checkpoint-tokenizer binding, PII/corruption/language filters, multi-domain licensed corpus registry & mixture sampler (zero silent synthetic fallbacks).
4. **Phase 4 — Hardware-Aware Pretraining Engine**: `HardwareInspector`, warmup + cosine decay scheduler, gradient accumulation, gradient checkpointing, packed causal sequences, NaN/Inf/gradient-spike anomaly detector, early stopping, Safetensors checkpointing + full RNG/scheduler/optimizer resume, SQLite/JSON `ExperimentTracker`.
5. **Phase 5 — Bounded Reproducible Pretraining Experiments**: Train and compare Veyra-004-micro vs Veyra-005-micro on real licensed local technical/general documentation corpus within CPU/RAM budget; measure train/val/test perplexity, throughput, and memory.
6. **Phase 6 — Post-Training (SFT & DPO/ORPO) & Reasoning Engine**: Multi-turn/tool-use response-masked SFT, EOS-collapse detector, DPO & ORPO preference trainer, and `VeyraReasoningEngine` with deterministic math/AST/sandbox/citation verifiers and explicit uncertainty calibration.
7. **Phase 7 — Comprehensive Evaluation & Promotion Gates**: Multi-category benchmark suite (General Language, Math, Logical Reasoning, Coding, Agentic, Multimodal contracts), private held-out evaluation, statistical confidence intervals, comparison harness, and 7-stage `ModelPromotionGate` (`Research` → `Accepted` / `Rejected`).
8. **Phase 8 — Intelligence Runtime, Veyra Code, Agentic Engine & Advanced RAG**: Modular Orchestrator, DAG Planner, Subagent delegation with scoped permissions, 6-layer Memory system, typed JSON-Schema Tool Router/Executor, `VeyraCode` AST/symbol/refactoring/test-runner subsystem, and hybrid dense+BM25 RAG with reranking and strict citation validation.
9. **Phase 9 — Multimodal Research Track**: Modular `VeyraVision` (patch/CNN encoder + multimodal projector + chart/OCR/VQA pipeline), `VeyraVoice` (log-mel spectrogram encoder, VAD, segmentation, acoustic synthesizer), and `VeyraMotionSpatial` (spatiotemporal frame tubelets + 3D point-cloud PointNet-style encoder & spatial relationship analyzer).
10. **Phase 10 — Genuine 3D Veyra Studio**: React + TypeScript + Vite + Three.js interactive 3D Transformer & activation inspector + 23-section live observability research studio connected via REST + WebSocket to FastAPI runtime.
11. **Phase 11 — Production Quality, Documentation & Verification**: Complete all 15 required technical documents in `docs/`, update `README.md`, run full `pytest`, `ruff`, frontend TypeScript/production build, verify `git diff --check`, commit cleanly, push branch, and open PR.
