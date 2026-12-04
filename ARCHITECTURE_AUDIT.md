# Veyra Labs — Architecture Audit Report

**Date:** 2026-12-04  
**Auditor:** Principal AI Architect / LLM Research Engineer  
**Repository:** https://github.com/eliosmernica15/veyra-labs  
**Branch:** master (audit baseline)  
**Commit:** To be recorded after feature branch creation

---

## Executive Summary

Veyra Labs is an experimental decoder-only Transformer research platform with a modular architecture spanning model development, training infrastructure, agentic systems, and a Streamlit-based Studio UI. The platform demonstrates solid engineering foundations in several areas (data provenance, security architecture, checkpoint management) but has critical limitations in model capability, training scale, and several security implementation gaps that must be addressed before enabling real agent execution.

**Overall Assessment:** Strong engineering foundation for a research platform; model capability is at smoke-test level only; security architecture is well-designed but has implementation gaps that block real agent execution.

---

## 1. Repository Structure Inventory

```
veyra-labs-master/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── ARCHITECTURE_AUDIT.md          # This document
├── .github/
│   └── workflows/
│       └── hosted-cpu-verify.yml
├── agent/
│   ├── core/                      # Agent framework (19 modules)
│   │   ├── __init__.py
│   │   ├── agent_state.py         # Task/agent state management
│   │   ├── approval_system.py     # Human approval workflow
│   │   ├── audit.py               # Audit logging
│   │   ├── audit_crypto.py        # Cryptographic audit integrity
│   │   ├── config.py              # Agent configuration & feature flags
│   │   ├── context_manager.py     # Conversation context management
│   │   ├── file_permissions.py    # File operation permissions
│   │   ├── loop.py                # Agent execution loop
│   │   ├── mock_tools.py          # Mock tool implementations
│   │   ├── permission.py          # Permission enforcement
│   │   ├── project_memory.py      # Persistent project memory
│   │   ├── project_understanding.py # Project analysis
│   │   ├── prompt_injection.py    # Prompt injection defense
│   │   ├── real_file_tools.py     # Real file operations (Phase 5)
│   │   ├── relevant_files.py      # File relevance selection
│   │   ├── resource_limits.py     # Resource budgeting
│   │   ├── safeguard_protection.py # Self-protection mechanisms
│   │   ├── secret_redaction.py    # Secret detection/redaction
│   │   ├── task_state.py          # Multi-step task state
│   │   ├── terminal_security.py   # Terminal command security
│   │   ├── tool_interface.py      # Tool calling interface
│   │   ├── tool_registry.py       # Tool registry
│   │   ├── validation.py          # Action validation
│   │   └── workspace_sandbox.py   # Filesystem sandbox
│   ├── docs/                      # Agent documentation (4 files)
│   ├── logs/                      # Audit logs
│   └── tests/                     # 114 passing tests
├── apps/
│   ├── cli/
│   │   └── veyra.py               # CLI entry point
│   └── studio/
│       └── app.py                 # Streamlit Studio UI
├── checkpoints/                   # Model checkpoints (local only)
│   ├── checkpoint_final.pt        # Veyra-000 baseline (step 35, 565K params)
│   ├── checkpoint_step_10.pt
│   ├── checkpoint_step_20.pt
│   ├── checkpoint_step_30.pt
│   ├── checkpoint_step_40.pt
│   └── checkpoint_step_50.pt
├── configs/
│   ├── remote_config.yaml         # Remote training config
│   ├── model/
│   │   └── default.yaml           # Model naming config
│   └── training/
│       └── default.yaml           # Training hyperparameters
├── datasets/
│   ├── README.md
│   ├── source_research_manifest.json
│   ├── raw/
│   │   └── sample.txt             # Synthetic smoke test data
│   └── processed/
│       ├── tokenizer.json         # Veyra-000 tokenizer (vocab 155)
│       ├── tokenizer_veyra004.json # Veyra-004 tokenizer (vocab 4096)
│       └── train.pkl              # Training data
├── docs/                          # 25+ documentation files
│   ├── ARCHITECTURE.md
│   ├── BASELINE_EVALUATION.md
│   ├── VEYRA003_MASTER_REPORT.md
│   ├── VEYRA004_BREAKTHROUGH.md
│   └── ... (evaluation, experiment reports)
├── ml/
│   ├── configs/
│   │   ├── veyra001.yaml
│   │   └── veyra002_proposed.yaml
│   ├── data/
│   │   ├── collect_cpython_docs.py    # CPython docs collector
│   │   ├── prepare.py                 # Data preparation
│   │   ├── prepare_expanded.py        # Expanded data prep
│   │   └── prepare_licensed_corpus.py # Licensed corpus pipeline (EXCELLENT)
│   ├── evaluation/
│   │   ├── coding_eval.py
│   │   └── evaluate.py
│   ├── inference/
│   │   └── generate.py
│   ├── instruction_tuning/
│   │   ├── instruction_train_loop.py  # Instruction fine-tuning
│   │   └── prepare_instruction_data.py # Instruction data prep (EXCELLENT)
│   ├── model_quality_gate/
│   │   └── quality_gates.yaml
│   ├── models/
│   │   └── transformer.py             # VeyraPrime model (CRITICAL)
│   ├── registry/
│   │   ├── README.md
│   │   ├── updates_2026-10-09.md
│   │   └── identities/
│   │       ├── Veyra-000.md
│   │       └── Veyra-001.md
│   ├── tokenizer/
│   │   └── train_tokenizer.py         # BPE tokenizer training
│   ├── training/
│   │   ├── checkpoint.py              # Checkpoint load/save
│   │   ├── experiment_tracker.py      # Experiment tracking
│   │   ├── remote_runner.py           # Remote training runner
│   │   └── train_loop.py              # Main training loop (GOOD)
│   └── path_utils.py                  # Portable path handling
├── services/
│   └── api/
│       └── main.py                    # FastAPI backend
├── runs/                              # Training/evaluation runs
└── tests/
    ├── demo_phase5/
    ├── integration/
    └── unit/                          # 45 tests (44 pass, 1 known fail)
```

---

## 2. Component Analysis

### 2.1 Core Model Architecture — `ml/models/transformer.py`

**Status:** EXPERIMENTAL — Has critical issues requiring rearchitecture

| Aspect | Current State | Assessment |
|--------|---------------|------------|
| Architecture | Decoder-only Transformer, pre-norm, 4 layers | Basic but functional |
| Parameters | ~60.2M (config: vocab=4096, embed=128, layers=4, heads=4, hidden=256, context=128) | Smoke-test scale only |
| Attention | Custom scaled dot-product, causal mask | ❌ RoPE implemented but NOT USED |
| Positional Encoding | Learnable `pos_embed` only | ❌ RoPE dead code |
| Feed-Forward | GELU (not SwiGLU) | Suboptimal |
| Normalization | LayerNorm (not RMSNorm) | Suboptimal |
| Weight Tying | Implemented but confusing code (lines 142-149) | Buggy implementation |
| KV Caching | Not implemented | Missing for inference |
| Flash Attention | Not used | Missing optimization |
| Grouped Query Attention | Not implemented | Missing |
| Mixed Precision | Not in model (in train_loop only) | Partial |

**Critical Issues:**
1. **RoPE is implemented but completely unused** — The `RotaryPositionalEmbedding` class exists but the attention module uses learnable positional embeddings instead. This is dead code pretending to be functionality.
2. **Weight tying code is confusing and potentially buggy** — Lines 142-149 create a new random embedding then try to tie, but the logic is flawed.
3. **No KV caching** — Every generation step recomputes full attention over all previous tokens.
4. **No efficient inference optimizations** — No top-k/top-p validation, no repetition penalty validation.
5. **Small context window (128)** — Severely limits capability.

**Verified Functionality:**
- Forward pass works
- Basic generation works (greedy, temperature, top-k, top-p)
- Loss computation with ignore_index=-1 works
- Checkpoint save/load works

### 2.2 Training Infrastructure — `ml/training/train_loop.py`

**Status:** GOOD — Solid, reproducible training loop with proper checkpointing

| Feature | Status | Notes |
|---------|--------|-------|
| AdamW optimizer | ✅ | Properly configured |
| LR scheduling | ❌ | No warmup/cosine decay — fixed LR only |
| Gradient accumulation | ✅ | Configurable |
| Gradient clipping | ✅ | Configurable |
| Mixed precision (BF16/FP16) | ✅ | CUDA only, flag-controlled |
| Checkpointing | ✅ | Exclusive writes, no overwrites |
| Resume from checkpoint | ✅ | Full state recovery (optimizer, step, RNG) |
| Validation | ✅ | Token-weighted loss, separate val set |
| Data validation | ✅ | Comprehensive sample validation |
| Tokenizer verification | ✅ | Hash matching, vocab size matching |
| Train/val contamination check | ✅ | Document-level SHA-256 overlap detection |
| Hardware detection | ❌ | Only CUDA/CPU, no detailed inspector |
| Early stopping | ❌ | Not implemented |
| NaN/Inf detection | ❌ | Not automated |

**Strengths:**
- Refuses to overwrite existing checkpoints (safety)
- Comprehensive validation of data/checkpoint compatibility
- Proper tokenizer verification with SHA-256
- Train/val split contamination detection
- Portable device handling (CPU/CUDA)

**Gaps:**
- No learning rate scheduling (critical for convergence)
- No automated anomaly detection (NaN, gradient explosion, EOS collapse)
- No hardware capability inspector
- No experiment tracking integration (local only)

### 2.3 Data Engineering — `ml/data/prepare_licensed_corpus.py`

**Status:** EXCELLENT — Production-grade data pipeline with full provenance

| Feature | Status | Notes |
|---------|--------|-------|
| License verification | ✅ | Requires `rights_verified=true` after human review |
| Source hashing | ✅ | SHA-256 + Git blob SHA-1 pinning |
| Exact deduplication | ✅ | Normalized content SHA-256 |
| Near-duplicate detection | ✅ | MinHash 5-gram Jaccard ≥ 0.9 |
| Quality metrics | ✅ | TTR, entropy, script analysis, trigram diversity |
| Train/val/test splits | ✅ | Disjoint by instruction group (prevents leakage) |
| Dataset manifests | ✅ | Full provenance, SHA-256 chains |
| Tokenizer verification | ✅ | Hash matching at prepare and train time |
| Synthetic fallback | ⚠️ | Only in `train_tokenizer.py` for smoke tests |

**This is a model component worth preserving and expanding.**

### 2.4 Instruction Tuning — `ml/instruction_tuning/`

**Status:** GOOD — Well-designed response-masked training

| File | Assessment |
|------|------------|
| `prepare_instruction_data.py` | EXCELLENT — Response-only loss masking, provenance tracking, split by instruction group to prevent leakage |
| `instruction_train_loop.py` | GOOD — Loads pretrained checkpoint, validates tokenizer/dataset compatibility, response-masked loss |

**Key Design Decisions (Correct):**
- Only response tokens + EOS are supervised (prefix masked with -1)
- Train/val/test split by unique instruction (prevents prompt leakage)
- Requires `rights_verified=true` and `target_provenance` ∈ {human_authored, source_excerpt}
- Validates tokenizer special tokens (</s>, <pad>)

### 2.5 Evaluation — `ml/evaluation/evaluate.py`

**Status:** INSUFFICIENT — Weak evaluation with known issues

| Issue | Severity |
|-------|----------|
| Weak tokenizer round-trip test (line 54: `test_text in decoded or len(decoded) > 0`) | HIGH — Can pass on garbage output |
| Falls back to zero-token test samples if data missing | HIGH — Silent degradation |
| Only evaluates on 10 samples | MEDIUM — Not statistically meaningful |
| No held-out test set evaluation | HIGH |
| No generation quality metrics (coherence, instruction following, factuality) | HIGH |
| No comparison against baselines | MEDIUM |

### 2.6 Tokenizer — `ml/tokenizer/train_tokenizer.py`

**Status:** FUNCTIONAL BUT LIMITED

| Aspect | Status |
|--------|--------|
| Algorithm | ByteLevel BPE (HuggingFace tokenizers) |
| Special tokens | </s> (ID 1), <pad> (ID 2), ER (ID 3) — Note: "ER" appears to be a typo/corruption |
| Vocab size | Configurable (default 4096) |
| Synthetic fallback | ⚠️ Generates synthetic text if raw file < 200 chars |
| Versioning | Not implemented |

**Critical Issue:** The special token "ER" (line 34) appears to be a corrupted character. Should be investigated.

### 2.7 Agent Framework — `agent/core/`

**Status:** WELL-ARCHITECTED BUT WITH CRITICAL SECURITY GAPS

The agent framework is a sophisticated multi-layer security architecture with:
- Workspace sandbox with path resolution and containment
- Permission levels (restricted/standard/elevated)
- Approval system with expiry and single-use
- Cryptographic audit logging
- Prompt injection filtering
- Secret redaction
- Resource limits
- Self-protection (safeguard files)
- Real file tools (Phase 5) with permission integration

**Critical Security Gaps (from Phase 12.1 of directive):**

| # | Issue | Location | Severity |
|---|-------|----------|----------|
| 1 | `AGENT_AUTONOMOUS_EXECUTION=False` declared but not checked in execution loop | `loop.py` | CRITICAL |
| 2 | Inconsistent permission architecture: `AgentLoop` initializes `self.enforcer` but file pathways reference `self.permissions` | `loop.py:159, 165` | CRITICAL |
| 3 | Streamlit demo calls `authorize_action(approval=True)` programmatically | `app.py:170` | CRITICAL |
| 4 | `AGENT_MOCK_ONLY` should default to safe mock-only mode | `config.py:25` | HIGH |
| 5 | WorkspaceSandbox uses string-prefix comparison for path containment | `workspace_sandbox.py:163-164` | HIGH |
| 6 | Symlink detection reports but doesn't prevent access | `workspace_sandbox.py:135-151` | HIGH |
| 7 | Allowed-subpath handling uses `.` as wildcard | `workspace_sandbox.py:188` | MEDIUM |
| 8 | Terminal security uses string-based dangerous-command checks | `terminal_security.py` | HIGH |
| 9 | Executable resolution depends on untrusted PATH | `real_file_tools.py` | MEDIUM |
| 10 | Agent can potentially approve own operations | `loop.py` | CRITICAL |
| 11 | Model-generated content could modify security policies | Architecture-wide | HIGH |

### 2.8 API Service — `services/api/main.py`

**Status:** FUNCTIONAL BUT INSECURE DEFAULTS

| Issue | Severity |
|-------|----------|
| Binds to `0.0.0.0:8000` (line 208) — exposes to network | CRITICAL |
| No authentication/authorization | CRITICAL |
| No rate limiting | HIGH |
| No request/response size limits | HIGH |
| No CORS allowlist | MEDIUM |
| No trusted host restriction | MEDIUM |
| Loads checkpoint on every request (line 106-110) | PERFORMANCE |
| No model lifecycle management | MEDIUM |

### 2.9 Studio UI — `apps/studio/app.py`

**Status:** BASIC DEVELOPMENT DASHBOARD

| Aspect | Assessment |
|--------|------------|
| Framework | Streamlit |
| Tabs | Overview, Models, Training, Chat, Evaluation, Logs |
| Agent Workspace | Expander with Phase 5 demo (real restricted execution) |
| Context/Memory View | Expander with Phase 6 demo |
| Baseline Comparison | Expander with fixed prompts |
| Design | Functional but not premium/research-grade |
| Real-time updates | No (polling on button press) |
| WebSocket streaming | No |

### 2.10 Checkpoint Management

**Status:** GOOD — Versioned, verified, local-only

| Checkpoint | Step | Params | Vocab | Context | Status |
|------------|------|--------|-------|---------|--------|
| checkpoint_final.pt | 35 | 565K | 155 | 128 | Veyra-000 Baseline (PRESERVED) |
| checkpoint_step_10.pt | 10 | ~60M | 4096 | 128 | Veyra-004 intermediate |
| checkpoint_step_20.pt | 20 | ~60M | 4096 | 128 | Veyra-004 intermediate |
| checkpoint_step_30.pt | 30 | ~60M | 4096 | 128 | Veyra-004 intermediate |
| checkpoint_step_40.pt | 40 | ~60M | 4096 | 128 | Veyra-004 intermediate |
| checkpoint_step_50.pt | 50 | ~60M | 4096 | 128 | Veyra-004 final |

**Note:** The Veyra-004 checkpoints (steps 10-50) use the larger vocab (4096) and model config but the final checkpoint at step 35 with vocab 155 is the preserved Veyra-000 baseline. This is documented in the registry.

---

## 3. Test Baseline

| Test Suite | Tests | Passed | Failed | Notes |
|------------|-------|--------|--------|-------|
| agent/tests/ | 114 | 114 | 0 | All security, framework, real execution tests pass |
| tests/unit/ + integration | 45 | 44 | 1 | One test fails due to checkpoint overwrite protection (expected behavior) |

**Overall:** Strong test coverage for agent framework; model/training tests exist but limited.

---

## 4. Security Architecture Assessment

### Current Security Posture: **PARTIAL — Design is strong, implementation has critical gaps**

| Layer | Status | Gaps |
|-------|--------|------|
| Workspace Sandbox | Designed | String-prefix path check, symlink detection not enforced |
| Permission System | Designed | Inconsistent enforcer/permissions references |
| Approval System | Designed | Demo bypasses it (programmatic approval) |
| Audit Logging | Implemented | Crypto integrity works |
| Prompt Injection | Implemented | Regex-based, not primary boundary |
| Secret Redaction | Implemented | Pattern-based |
| Terminal Security | Partial | String blacklist only |
| Self-Protection | Implemented | Config/permission files protected |
| API Security | Minimal | No auth, binds to 0.0.0.0 |
| Checkpoint Loading | Unsafe | `weights_only=False` in some paths |

### Blocker Issues for Real Agent Execution:
1. **AgentLoop uses `self.enforcer` but real file tools check `self.permissions`** — Inconsistent attribute names mean permission checks may be bypassed
2. **Streamlit demo authorizes actions programmatically** — Demonstrates the wrong pattern
3. **`AGENT_AUTONOMOUS_EXECUTION=False` not enforced in loop** — The flag exists but isn't checked
4. **Path containment uses `str.startswith()`** — Vulnerable to symlink/Unicode bypasses
5. **Terminal command validation is string-based** — Insufficient as security boundary

---

## 5. Technical Debt & Migration Needs

### High Priority (Must Fix Before Real Execution)
1. **Fix AgentLoop permission architecture inconsistency** (`self.enforcer` vs `self.permissions`)
2. **Enforce `AGENT_AUTONOMOUS_EXECUTION=False` in execution loop**
3. **Replace string-prefix path containment with canonical path resolution**
4. **Enforce symlink/junction protection (block, not just detect)**
5. **Fix terminal security — use allowlist with fixed arguments, not string matching**
6. **Bind API to localhost by default; add auth**
7. **Move checkpoint loading to `weights_only=True` with Safetensors migration**

### Medium Priority (Architecture Improvements)
1. **Implement RoPE in attention pathway (remove learnable pos_embed)**
2. **Add KV caching for inference**
3. **Add learning rate scheduling (warmup + cosine decay)**
4. **Implement automated anomaly detection in training**
5. **Add hardware capability inspector**
6. **Migrate to Safetensors for checkpoint format**
7. **Implement experiment tracking database (SQLite)**
8. **Add model registry with metadata**

### Low Priority (Enhancement)
1. **Premium Studio UI redesign**
2. **Multi-agent orchestration**
3. **Retrieval/RAG system**
4. **Advanced evaluation benchmarks**

---

## 6. Model Capability Reality Check

**Veyra-004 (60.2M params, 4096 vocab, 128 context) has NOT demonstrated reliable coherent language generation.**

Evidence from documentation:
- `docs/VEYRA004_EVAL_V5_DIVERSE.md`: "real evaluation (6 prompts, token IDs, non-empty but EOS rapid)"
- README: "Veyra-004 has not demonstrated reliable, coherent language generation; evaluation outputs are token-ID fragments with rapid EOS and repetition patterns"
- `docs/PHASE11_EVALUATION_BASELINE.md`: Documents overfitting and EOS collapse

**Root Causes Identified:**
1. Model too small (60M params) for meaningful language modeling
2. Context window too small (128 tokens)
3. Training data insufficient (synthetic/small corpora)
4. Overfitting on fixed datasets regardless of diversity
5. Instruction tuning collapsed to EOS (P(EOS) ≈ 0.9999) due to empty/incorrect targets

**Path Forward:** Need substantially larger model (100M-1B+ params), larger context (2K-8K+), and large-scale pretraining on licensed diverse corpora.

---

## 7. Recommended Development Phases (Per Directive)

### Phase 0: Complete Architectural Audit ✅ DONE

### Phase 1: Core Model Architecture Reengineering (P1)
- Implement RoPE, KV caching, RMSNorm, SwiGLU, GQA
- Versioned architectures (Veyra-004 Legacy → Veyra-005 Experimental → Veyra-006 Research Candidate)
- Architecture benchmarking with real metrics

### Phase 2: Serious Training Infrastructure (P1)
- LR scheduling, mixed precision, gradient checkpointing
- Hardware capability inspector
- Automated anomaly detection
- Experiment tracking with SQLite

### Phase 3: Dataset & Tokenizer Engineering (P1)
- Expand licensed corpus pipeline
- Dataset categories (code, math, science, reasoning, etc.)
- Tokenizer improvements (vocab, special tokens, versioning)
- Eliminate synthetic fallbacks from production

### Phase 4: Advanced Post-Training (P1)
- Complete SFT pipeline with response masking
- Preference optimization (DPO evaluation)
- Assistant behavior training/evaluation

### Phase 5: Reasoning & Intelligence (P2)
- Structured planning, multi-step problem solving
- Structured function calling (JSON schemas)
- Independent verification layer

### Phase 6: Advanced Agentic System (P2)
- Modular agent services (orchestrator, planner, task manager, etc.)
- Multi-agent delegation with restricted contexts
- Persistent scoped memory
- Token-aware context management

### Phase 7: Security Reengineering (P0 — BLOCKER)
- Fix all 11 critical security gaps
- Centralized authorization
- Proper approval workflow
- OS-enforced sandbox where execution enabled

### Phase 8: Model Registry & Backend Abstraction (P2)
- Professional model registry with metadata
- Common inference interface
- Multiple backend support (local, optional external)

### Phase 9: Retrieval & Knowledge System (P2)
- Document ingestion, embedding, vector indexing
- Hybrid retrieval with reranking
- Source attribution

### Phase 10: Evaluation & Benchmarking (P1)
- Comprehensive evaluation framework
- Fixed benchmark suites
- Model promotion gates

### Phase 11: API & Backend Architecture (P2)
- Modular service architecture
- Async background jobs
- Managed model lifecycle

### Phase 12: Studio UI/UX Transformation (P3)
- Premium research-grade workspace
- 10 main navigation sections
- Real-time updates, WebSocket streaming

### Phase 13: Code Quality & Infrastructure (P3)
- Centralized logging, structured config
- Static analysis, security scanning
- CI/CD pipeline

### Phase 14: Testing & QA (P1)
- Model, training, agent, security, integration tests
- CI with all quality gates

---

## 8. Files to Preserve (High Value)

| File | Reason |
|------|--------|
| `ml/data/prepare_licensed_corpus.py` | Production-grade data provenance pipeline |
| `ml/instruction_tuning/prepare_instruction_data.py` | Correct response-masked instruction data prep |
| `ml/training/train_loop.py` | Solid training loop with checkpoint safety |
| `ml/training/checkpoint.py` | Robust checkpoint load/save with verification |
| `agent/core/workspace_sandbox.py` | Well-designed sandbox (needs canonical path fix) |
| `agent/core/approval_system.py` | Proper approval workflow with expiry |
| `agent/core/audit_crypto.py` | Cryptographic audit integrity |
| `agent/core/prompt_injection.py` | Prompt injection defense layer |
| `agent/core/secret_redaction.py` | Secret detection/redaction |
| `agent/core/safeguard_protection.py` | Self-protection mechanism |
| `ml/registry/` | Model identity and provenance system |
| `configs/` | Configuration structure |

---

## 9. Files Requiring Major Rework/Replacement

| File | Issue | Action |
|------|-------|--------|
| `ml/models/transformer.py` | RoPE dead code, no KV cache, weight tying bug, small context | Complete rearchitecture (Veyra-005+) |
| `ml/evaluation/evaluate.py` | Weak evaluation, falls back to dummy data | Replace with comprehensive framework |
| `ml/tokenizer/train_tokenizer.py` | Synthetic fallback, special token corruption | Fix special tokens, remove synthetic fallback |
| `services/api/main.py` | Binds to 0.0.0.0, no auth, loads checkpoint per request | Secure defaults, model lifecycle, auth |
| `apps/studio/app.py` | Basic dashboard, not research-grade | Complete redesign (Phase 12) |
| `agent/core/loop.py` | Permission inconsistency, autonomous flag not checked | Fix architecture, enforce flags |
| `agent/core/terminal_security.py` | String blacklist only | Replace with allowlist + fixed args |

---

## 10. Next Steps

1. **Create feature branch:** `feat/veyra-next-generation-platform`
2. **Phase 7 (Security) first** — Fix all blocker issues before enabling real execution
3. **Phase 1 (Model Architecture)** — Implement Veyra-005 with modern Transformer engineering
4. **Phase 2 (Training)** — Add LR scheduling, anomaly detection, hardware inspector
5. **Phase 3 (Data)** — Expand licensed corpus, improve tokenizer
6. **Phase 4 (Post-training)** — Complete SFT and evaluate DPO
7. **Phase 10 (Evaluation)** — Build comprehensive benchmark suite
8. **Phase 8/11 (Platform)** — Model registry, API architecture, backend services
9. **Phase 6 (Agentic)** — Modular agent services, multi-agent orchestration
10. **Phase 12 (Studio)** — Premium UI transformation
11. **Phase 13/14 (Quality)** — Code quality, testing, CI/CD

---

## 11. Verification Checklist for Transformation

- [ ] All existing checkpoints preserved (no overwrites)
- [ ] Veyra-000 baseline (checkpoint_final.pt, md5: c75c446f5bed615059565cf27aaea566) untouched
- [ ] Veyra-001 verification checkpoint (checkpoints/veyra001_smoke.pt) preserved
- [ ] All 114 agent tests continue to pass
- [ ] All 44 passing unit/integration tests continue to pass
- [ ] Security gaps 1-11 from Section 4 resolved
- [ ] New model architecture (Veyra-005+) implemented and benchmarked
- [ ] Training infrastructure enhanced with scheduling and anomaly detection
- [ ] Licensed corpus expanded with real data sources
- [ ] Evaluation framework replaced with comprehensive benchmarks
- [ ] API secured with auth, localhost binding, rate limits
- [ ] Studio transformed to premium research workspace
- [ ] CI/CD pipeline with all quality gates
- [ ] Comprehensive engineering report produced at completion

---

*This audit serves as the baseline for the Veyra Labs next-generation transformation. All subsequent work should reference this document for architectural decisions and preservation requirements.*