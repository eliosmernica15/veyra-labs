# Top-Tier Capability Surface

Veyra exposes a **frontier-style capability catalog** inspired by assistants such as Claude Opus / Fable.

## Critical honesty

This is **not** a claim that local weights match Opus / Fable / GPT-class quality.
Those models require massive proprietary data + compute. This repository implements the
**capability contracts** (skills, memory, tools, computer-use protocol, multimodal adapters,
reasoning orchestration, safety, eval harness, and ultra search algorithms) so a trained
Veyra checkpoint can grow into them.

**Usable near-frontier chat** in Studio Playground comes from configuring an OpenAI-compatible
backend (`VEYRA_OPENAI_COMPATIBLE_URL` / `MODEL` / `API_KEY`) — hosted frontier APIs or a
local 4-bit open model (e.g. Ollama on loopback). `scripts/run_studio.sh` auto-starts Ollama
and prefers a Veyra Ollama model built **from** `qwen2.5:7b` (`scripts/create_veyra_from_ollama.sh`)
when installed (good default for 16GB Apple Silicon Macs).

**Ollama as a starting point:** Qwen2.5 weights cannot be copied into the tiny VeyraPrime
checkpoint (different architecture / tokenizer). Practical paths:
1. **Runtime base (recommended):** `ollama create veyra -f models/veyra.Modelfile` — Veyra identity on Qwen weights.
2. **Teacher distillation:** `scripts/distill_from_ollama.py` writes teacher→student JSONL for the small checkpoint.
3. **Further training:** LoRA/fine-tune the Qwen/Ollama base on Veyra domain data (keeps quality); do not expect the ~18MB Prime weights to absorb 7B capability.

Quantizing the local VeyraPrime checkpoint does not create GPT-scale quality.

`AGENT_AUTONOMOUS_EXECUTION` remains **False**. Tool/computer/code actions are proposals only.

Launch Studio + API: `scripts/run_studio.sh` → http://127.0.0.1:8501 → Playground.

## Catalog

See `CapabilityRegistry` in `ml/capabilities/registry.py` (**45+** capabilities).

### Core surface
Skills, long-term memory, constitutional checks, multi-agent debate, speculative decoding,
RAG, structured outputs, artifacts, thinking budget, prompt cache, safety, process rewards,
distillation, frontier eval, parallel tools, context packing.

### Ultra / Opus–Fable-class extensions
| Module | Idea |
|--------|------|
| `tree_of_thoughts` | Beam branch / score / prune search |
| `graph_of_thoughts` | Parallel approaches → aggregate → refine |
| `chain_of_verification` | Draft → verify questions → revise |
| `reflexion` | Act → verbal critique → retry |
| `lats` | MCTS-style language agent tree search |
| `least_to_most` | Ordered subproblem solving |
| `model_router` | Draft → standard → deep cascade |
| `calibration` | Agreement, entropy, ECE, abstain |
| `ensemble` | Multi-strategy vote |
| `deliberative_alignment` | Policy reasoning before answering |
| `citations` | Span-grounded claim support |
| `adapters` | LoRA registry / merge protocol |
| `compaction` | Long-session history compression |
| `tool_schema` | Strict function-call validation |
| `provenance` | Hash-chained audit log |
| `entropy_control` | Adaptive temperature / top-p |
| `streaming_tools` | Mid-flight SSE tool events |
| `world_model` | Simulate actions before executing |
| `meta_prompting` | Self-designed system prompts |
| `watermark` | Soft greenlist scoring |
| `continual` | Replay buffer + curriculum + EWC |
| `batch_infer` | Priority batch packing |
| `kv_quant` | KV-cache quantization planner |
| `mcts_self_consistency` | MCTS + leaf self-consistency voting |
| `self_refine` | Critique→revise until score plateaus |
| `htn_planner` | Hierarchical task-network decompose/solve |
| `verification_cascade` | Claim extract → verify → confidence gate |
| `adaptive_compute` | Spend search only when uncertainty is high |
| `ultra_agent` | Safety → adaptive/ensemble → proposal-only tools |

## Key entrypoints

| Surface | Path / API |
|---------|------------|
| Generate (Ollama-first) | `POST /api/generate` prefers OpenAI-compatible/`veyra` |
| Orchestrator | `ml/capabilities/orchestrator.py` → `POST /api/v2/assistant` |
| Ultra agent | `POST /api/v2/agent/think` |
| Ultra reasoning | `POST /api/v2/ultra` (`adaptive`, `mcts_sc`, `self_refine`, `htn`, `verify_cascade`, `ultra_agent`, `tot`, `cove`, `reflexion`, `got`, `ltm`, `ensemble`, `lats`, `router`) |
| Catalog | `GET /api/v2/capabilities` |
| Smoke eval | `POST /api/v2/eval/smoke` |
| Skills | `datasets/skills/*.md` |
| Memory | `.veyra_memory/` via `LongTermMemory` |

## Safety

- Prompt/output safety classifier
- Constitutional heuristic gate
- Deliberative alignment pass
- Code interpreter static banlist
- Provenance hash chain for audits
- Computer/browser/tool actions are **proposals only**
