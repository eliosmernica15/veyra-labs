# 3D Veyra Studio (`apps/studio-3d/`)

## 1. Architecture & Technology Stack

`apps/studio-3d/` is a standalone **React 18 + TypeScript + Three.js + Vite** interactive 3D research observatory cleanly decoupled from core ML/agent Python packages and connected to `services/api/main.py` via REST (`/api/*`), Server-Sent Events (`/api/generate/stream`), and WebSockets (`/ws/studio`).

- **Aesthetic**: Dark graphite & obsidian laboratory palette (`#090b0f` / `#0e121a`) with subtle cyan (`#38bdf8`) and indigo (`#6366f1`) telemetry accents — zero novelty/cartoon clutter.
- **Graceful Degradation**: `Transformer3DCanvas.tsx` wraps WebGL context creation in a fallback guard so headless or non-WebGL clients retain full access to all 23 tabular and JSON telemetry views.

## 2. Honest Live vs Structural 3D Transformer Visualization

`Transformer3DCanvas.tsx` renders the active model's exact layer count, Grouped-Query Attention head rings (highlighting shared KV anchor heads in cyan vs grouped Q heads), RMSNorm rings, SwiGLU / Sparse MoE expert cores, residual spine, and tied input/output embedding slabs:
- **Structural Topology Mode**: Clearly badged in blue when displaying verified config geometry prior to an inference pass.
- **Live Forward Activations Mode**: Clearly badged in green after clicking **Run Live Forward Telemetry**, driving 3D node emissive intensities and layer inspector readouts from **real PyTorch forward-pass tensor L2 norms (`hidden_layer_norms`) and attention head Shannon entropies (`attention_head_entropies`)** returned by `/api/generate` (`inspect_activations=True`). Never fabricates fake weights or activations.

## 3. All 23 Required Studio Views (`STUDIO_SECTIONS` in `src/App.tsx`)

1. System Overview · 2. Model Registry · 3. 3D Architecture Explorer · 4. Tokenizer Lab · 5. Dataset & Provenance · 6. Training Monitor · 7. Checkpoint Manager · 8. Evaluation & Benchmarks · 9. Model Comparison · 10. Chat & Inference Lab · 11. Reasoning & Verification · 12. Coding Workspace · 13. RAG Knowledge Base · 14. Agent Orchestration · 15. Tool Execution Inspector · 16. 6-Layer Memory Inspector · 17. Multimodal Vision Lab · 18. Voice Console · 19. Motion & 3D Spatial Lab · 20. Security & Approvals · 21. Audit Log Viewer · 22. Hardware & Throughput · 23. Settings & Governance.

## 4. Running Locally

```bash
# Terminal 1: Start hardened FastAPI backend (binds to 127.0.0.1:8000 by default)
PYTHONPATH=. .venv/bin/python3 -m services.api.main

# Terminal 2: Start 3D Veyra Studio dev server (proxies /api and /ws to 127.0.0.1:8000)
cd apps/studio-3d && npm run dev
```
