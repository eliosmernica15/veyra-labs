# GENESIS-1: Veyra Cognitive Architecture (`veyra-cognitive-v2.0`)

## 1. Architectural Separation Principle
Implemented in `ml/cognitive/interfaces.py` (`COGNITIVE_SCHEMA_VERSION = "veyra-cognitive-v2.0"`), Veyra GENESIS enforces a strict, typed boundary between **what native Veyra neural weights learned** and **what deterministic symbolic/sandbox/retrieval subsystems verified**.

## 2. Six Runtime-Checkable Cognitive Protocols
1. **`FoundationIntelligenceProtocol`**: Native token generation, exact log-probability evaluation, KV-cached incremental decoding, and live activation/gradient telemetry (`Veyra005ForCausalLM`, `Veyra007ForCausalLM`). Never backed by silent external APIs.
2. **`ReasoningIntelligenceProtocol`**: Adaptive compute allocation (`AdaptiveReasoningController`), Best-of-$N$ verifier-ranked candidate search, SymPy symbolic algebra/calculus/ODE proving, DPLL propositional logic refutation, and failure-driven recovery (`ml/reasoning/v2.py`).
3. **`EngineeringIntelligenceProtocol`**: Incremental SHA-256 cached polyglot repository intelligence (`PolyglotRepositoryIndexer`), reproduction-first debugging (`ReproductionFirstDebugger`), 16-step algorithmic synthesis (`ml/algorithms/`), and persistent project building (`VeyraBuildEngine`).
4. **`AgenticIntelligenceProtocol`**: 16 schema-validated typed tools (`TypedToolRegistry`), acyclic dependency execution (`LongHorizonTaskDAG`), and strict non-autonomous HMAC human-approval enforcement (`AGENT_AUTONOMOUS_EXECUTION = False`).
5. **`MultimodalIntelligenceProtocol`**: Trained Vision, Log-Mel Audio, Temporal Video, and 3D Point-Cloud encoders (`GenesisMultimodalHub`) with explicit per-modality `trained_modalities` status flags.
6. **`KnowledgeIntelligenceProtocol`**: 6-layer SQLite persistent memory (`agent/core/memory_layers.py`), BM25 + dense ngram Reciprocal Rank Fusion (`HybridEvidenceRetriever`), inter-document contradiction graphs (`EvidenceGraphBuilder`), and budget-enforced `TokenAwareContextCompressor`.

## 3. Provenance Envelope (`CognitiveEnvelope`)
Every cross-pillar message carries:
- `origin`: `KnowledgeOrigin` (`native_model_weights`, `dynamically_retrieved_evidence`, `independent_deterministic_verifier`, `trained_multimodal_encoder`, or `insufficient_verified_evidence`)
- `model_id`, `checkpoint_sha256`, `tokenizer_sha256`
- `verified: bool`, `confidence: float`, and `provenance_notes: list[str]`.
