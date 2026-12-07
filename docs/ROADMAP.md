# Veyra Research & Scaling Roadmap

## Completed Foundation Platform (Phases 0–11)
- **Phase 0**: Full forensic repository audit, SHA-256 artifact reconciliation, hardware baseline (`docs/PHASE0_BASELINE_AUDIT.md`).
- **Phase 1**: Hardened FastAPI auth/rate-limiting/SSE/singleton lifecycle, symlink-safe `WorkspaceSandbox`, HMAC `ApprovalTokenAuthority`, shell-free `TerminalCommandEnforcer`, immutable safeguards, and broadened GitHub Actions CI.
- **Phase 2**: `Veyra-005` (Pre-RMSNorm, RoPE, SwiGLU, GQA, PyTorch SDPA, KV-cache prefill/decode) + `Veyra-006` (Sparse Top-$k$ MoE with load-balance auxiliary loss) + unified Safetensors/PyTorch loader preserving `Veyra-000`/`Veyra-004`.
- **Phase 3**: `veyra-tok-v5.0` Byte-Level BPE + digit splitting, `VeyraChatTemplate` with response-only SFT masking, PII/corruption/language/contamination filters, and `ModularCorpusRegistry`.
- **Phase 4 & 5**: `HardwareInspector` feasibility gate, `WarmupCosineScheduler`, `AnomalyMonitor`, SQLite `ExperimentTracker`, deterministic RNG/optimizer/scheduler resume, and verified bounded `veyra-005-nano` pretraining.
- **Phase 6 & 7**: Multi-turn tool-aware SFT, EOS-collapse gate, DPO & ORPO preference optimization, 8-stage `VeyraReasoningEngine`, isolated `python -I` code evaluation, and `PromotionGateEngine`.
- **Phase 8–10**: 6-layer SQLite memory, `VeyraOrchestrator`, `TypedToolRouter`, `VeyraCodeAnalyzer`, multi-format `HybridRAGEngine`, Vision/Voice/Spatial encoders, and React + Three.js **3D Veyra Studio** (`apps/studio-3d/`).

## Next Compute-Scaled Milestones (Requires Dedicated Multi-GPU Compute Approval)
1. **Stage E (`veyra-005-small` ~40M & `veyra-005-base` ~121M)**: Multi-billion-token BF16 pretraining on curated permissively licensed code, math, and technical corpora on dedicated A100/H100 nodes (`context_length = 4096..8192` with RoPE NTK-by-parts scaling).
2. **Stage F (`veyra-006-moe` 8xTop2)**: Distributed expert-parallel pretraining and router z-loss stabilization.
3. **Stage G (Multimodal Alignment)**: Joint visual-instruction tuning (`VeyraVisionEncoder` + `Veyra-005`) and streaming speech-to-speech alignment (`VeyraVoiceEncoder`).
