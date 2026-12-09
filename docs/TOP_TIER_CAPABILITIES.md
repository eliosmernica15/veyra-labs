# Top-Tier Capability Surface

Veyra now exposes a **frontier-style capability catalog** inspired by assistants such as Claude Opus / Fable.

## Critical honesty

This is **not** a claim that local weights match Opus 5.5 / Fable 5.2 quality.
Those models require massive proprietary data + compute. This repository implements the
**capability contracts** (skills, memory, tools, computer-use protocol, multimodal adapters,
reasoning orchestration, safety, eval harness) so a trained Veyra checkpoint can grow into them.

## Catalog

See `CapabilityRegistry` in `ml/capabilities/registry.py` (25+ capabilities).

## Key entrypoints

| Surface | Path / API |
|---------|------------|
| Orchestrator | `ml/capabilities/orchestrator.py` → `POST /api/v2/assistant` |
| Catalog | `GET /api/v2/capabilities` |
| Smoke eval | `POST /api/v2/eval/smoke` |
| Skills | `datasets/skills/*.md` |
| Memory | `.veyra_memory/` via `LongTermMemory` |

## Safety

- Prompt/output safety classifier
- Constitutional heuristic gate
- Code interpreter static banlist
- Computer/browser/tool actions are **proposals only** (`AGENT_AUTONOMOUS_EXECUTION=False`)
