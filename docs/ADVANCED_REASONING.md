# Advanced Reasoning Logic (Veyra-006+)

## Modules

| Module | Role |
|--------|------|
| `ml/reasoning/cot.py` | Chain-of-thought prompts, parse, self-consistency vote |
| `ml/reasoning/critique.py` | Critique → revise |
| `ml/reasoning/verifier.py` | Heuristic + logprob candidate ranking |
| `ml/reasoning/react.py` | ReAct Thought/Action/Observation planner |
| `ml/reasoning/task_graph.py` | Long-horizon goal decomposition |
| `ml/inference/beam.py` | Beam search + entropy-adaptive temperature |
| `ml/reasoning/engine.py` | Orchestrator (`AdvancedReasoningEngine`) |

## Strategies

1. **cot** — sample N CoT answers → majority vote → optional critique/revise → verifier rank  
2. **beam** — length-normalized beam search → verifier rank  
3. **react** — multi-step tool-aware plan (observations injected; no autonomous exec)  
4. **auto** — ReAct if query looks tool-related, else CoT  

## API

- `POST /api/v2/reason` — `{question, strategy, samples, ...}`
- `POST /api/v2/decompose` — `{goal}` → task graph
- `GET /api/v2/capabilities` — lists reasoning flags

## Safety

Tool actions are **proposed/parsed only**. Execution still goes through the agent approval path; `AGENT_AUTONOMOUS_EXECUTION=False`.
