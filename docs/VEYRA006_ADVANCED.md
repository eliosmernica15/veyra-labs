# Veyra-006 Advanced

Status: IMPLEMENTED — research platform upgrade on top of Veyra-005

## What “advanced” means here

Not Claude Opus parity. This tier adds production-shaped **capabilities** around own-weights models:

| Capability | Module |
|------------|--------|
| Deeper modern LM + RoPE scale | `architecture=veyra006` in `ml/models/transformer.py` |
| Optional MoE SwiGLU | `use_moe=true`, `moe_num_experts`, `moe_top_k` |
| Streaming decode | `VeyraPrime.generate_stream` / `POST /api/v2/chat/stream` |
| Tool-call parsing | `ml/inference/tool_calling.py` (parse only; no autonomy) |
| Local RAG | `ml/retrieval/rag.py` |
| DPO preference training | `ml/training/dpo.py` |
| Advanced chat orchestration | `ml/inference/advanced_chat.py` |

## Canonical config

See [`ml/configs/veyra006.yaml`](../ml/configs/veyra006.yaml):

- embed 1024, layers 16, GQA 16/4, ctx 4096, rope_scale 2.0
- MoE 4 experts, top-2 (disable with dense_fallback for smaller GPUs)

## API

- `GET /api/v2/capabilities`
- `POST /api/v2/chat` — RAG + tool parse (JSON)
- `POST /api/v2/chat/stream` — NDJSON token stream

Autonomous tool execution remains **off** (`AGENT_AUTONOMOUS_EXECUTION=False`).

## Training path

1. Pretrain / SFT a modern checkpoint (005 or 006).
2. Pass coherence + chat gates.
3. Optional: `python -m ml.training.dpo --policy-checkpoint ... --data preference.pkl`

## Honesty

- Quality still depends on data + GPU compute.
- MoE increases capacity but needs more tokens to train well.
- Tool calling is a **protocol + parser**, not a finished coding agent brain.
