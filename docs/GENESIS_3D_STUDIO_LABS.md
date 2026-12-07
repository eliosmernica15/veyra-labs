# GENESIS-14B: 3D Veyra Studio — Genesis Algorithm, 3D Creation & Model Intelligence Labs

## 1. Full-Stack Live Architecture
- **Frontend (`apps/studio-3d/`)**: React 18 + TypeScript + Vite + Three.js WebGL interactive studio (`0.0.0.0:5173`), expanded from 23 to **26 sections** and verified clean via `tsc -b && vite build`.
- **Backend (`services/api/main.py`)**: FastAPI server (`0.0.0.0:8000`) serving live `Veyra-004`, `Veyra-005`, `Veyra-007`, and `Veyra-008` checkpoints alongside three new Genesis API endpoints:
  - `GET /api/genesis/report` — Streams complete verified `runs/genesis_frontier_benchmark.json` telemetry.
  - `POST /api/genesis/algorithms` — Runs certified Dijkstra, Dinic Max-Flow/Min-Cut, 2D Convex Hull, $O(N \log N)$ LIS, and the 16-Step Differential Challenge Suite live.
  - `POST /api/genesis/spatial3d/generate` — Synthesizes watertight procedural 3D meshes (`sphere`, `torus`, `box`), runs half-edge manifold & Euler validation, executes Möller–Trumbore ray-casting, and exports glTF 2.0.

## 2. Three New Dedicated Studio Labs
- **Section 24 — Genesis Algorithm Lab (`algorithm_lab`)**: Interactive selector for running certified graph/DP/geometry solvers and inspecting 40/40 differential fuzzing & empirical $O(N)$ scaling fits.
- **Section 25 — Genesis 3D Creation Lab (`creation_3d_lab`)**: Parametric primitive generator displaying exact vertex/edge/face topology, Euler characteristic, signed volume, raycast hit telemetry, and glTF 2.0 binary payload size.
- **Section 26 — Model Intelligence Lab (`model_intel_lab`)**: Side-by-side inspector for `Veyra-005` vs `Veyra-007` Dense vs `Veyra-007-MoE` vs `Veyra-008-Hybrid` ablations, trained multimodal held-out accuracy, and INT8/INT4 quantization KL drift.
