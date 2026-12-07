# Veyra Intelligence Runtime, 6-Layer Memory & Orchestration (`agent/core/`)

## 1. Multi-Agent Specialist Architecture (`agent/core/orchestrator.py`)

`VeyraOrchestrator` coordinates task decomposition, tool routing, independent reasoning verification, and audit logging across 12 specialist roles:
1. Program Director / Principal Research Architect
2. Repository Forensics & Baseline Verification Engineer
3. Security & Infrastructure Hardening Engineer
4. Core Transformer & Scaling Systems Engineer
5. Tokenizer, Corpus & Data Curation Engineer
6. Training Systems & Post-Training Alignment Engineer
7. Reasoning, Verification & Evaluation Lead
8. Agentic Systems, Memory & Tooling Engineer
9. Veyra Code & Software Engineering Intelligence Lead
10. RAG & Knowledge Systems Engineer
11. Multimodal & 3D Studio Experience Engineer
12. Independent QA, Red-Team & Documentation Reviewer

## 2. Six-Layer Memory Architecture (`agent/core/memory_layers.py`)

`SixLayerMemorySystem` separates state across six explicit layers with SQLite persistence:
1. **`immediate_conversation`**: Bounded rolling turn window with automatic compaction.
2. **`task_working`**: Active subgoals, tool outputs, and prompt-injection scan tags.
3. **`episodic_project`**: Completed task plans, reasoning verification reports, and latency records.
4. **`semantic_knowledge`**: Verified domain facts with source provenance and keyword/importance retrieval.
5. **`user_preference`**: Explicit operator formatting and workflow settings.
6. **`execution_audit`**: Immutable SHA-256 hash-chained ledger (`prune_layer` and `compact_layer` raise `PermissionError`; `verify_audit_chain()` validates end-to-end cryptographic integrity).

## 3. Typed JSON-Schema Tool Router (`TypedToolRouter`)

- Validates every tool call against a Pydantic v2 schema (`model_validate`) and exports standard JSON Schemas (`list_schemas()`).
- Enforces `AGENT_AUTONOMOUS_EXECUTION = False`: any mutating or `requires_human_approval=True` tool call is blocked unless accompanied by an unconsumed, non-expired, HMAC-signed human approval (`ApprovalSystem.consume_approval(..., action_binding=...)`).
- Scans all tool outputs through `PromptInjectionFilter` so untrusted external content is flagged and never treated as system instructions.
