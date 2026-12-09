# Veyra Labs — Experimental Decoder-Only Transformer (Local, $0)

Status: **Experimental / In Development**. Veyra-004 has not demonstrated reliable, coherent language generation; evaluation outputs are token-ID fragments with rapid EOS and repetition patterns (see reports below). Do not treat as finished assistant.

## Purpose
Build and evaluate a small decoder-only Transformer (VeyraPrime) locally with $0 cost, preserving security (`AGENT_AUTONOMOUS_EXECUTION=False`), documenting all results honestly, and using real only — no fabricated coherence claims.

## Veyra-005 (coherent chat track)
- Architecture: RoPE + RMSNorm + SwiGLU + GQA + KV cache (`architecture=veyra005`); legacy checkpoints still load as `legacy`.
- Config: [`ml/configs/veyra005.yaml`](ml/configs/veyra005.yaml), docs [`docs/VEYRA005_ARCHITECTURE.md`](docs/VEYRA005_ARCHITECTURE.md).
- Pretrain schedule: [`configs/training/veyra005_pretrain.yaml`](configs/training/veyra005_pretrain.yaml) (GPU for real runs).
- Coherence / chat gates: [`ml/model_quality_gate/coherence_chat_gate.yaml`](ml/model_quality_gate/coherence_chat_gate.yaml), [`ml/evaluation/evaluate.py`](ml/evaluation/evaluate.py).
- Chat SFT seed: [`datasets/raw/chat_sft_seed.jsonl`](datasets/raw/chat_sft_seed.jsonl) → `scripts/prepare_chat_sft.py`; IT with EOS monitors in [`ml/instruction_tuning/instruction_train_loop.py`](ml/instruction_tuning/instruction_train_loop.py).
- Do **not** claim Opus-class quality; promote only when `promotable_to_chat=true`.

## Project Structure
- `ml/` — model (`transformer.py`), training loop (`train_loop.py`), tokenizer (`train_tokenizer.py`), data prep (`prepare_expanded.py`)
- `agent/` — agent framework (`core/`, tests, security/prerequisites)
- `apps/` — Studio / API (`app.py`)
- `configs/` — training config (`default.yaml`)
- `datasets/` — processed tokenizer (`tokenizer_veyra004.json`, 4096 vocab), pretraining corpora, dataset manifests
- `checkpoints/` — versioned model weights (local only; not uploaded — see backup report)
- `docs/` — architecture, reports, evaluations, root-cause analyses, backup report

## Dependencies
- Python 3.11+
- PyTorch (CPU; CUDA preferred when available)
- Required packages: see install instructions below (no remote dependency injection)

## Setup (local only)
```bash
# Verify security preserved
python -c "import agent.core.config; print('AGENT_AUTONOMOUS_EXECUTION =', agent.core.config.AGENT_AUTONOMOUS_EXECUTION)"

# Install dependencies (local environment; no external auth required for execution)
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu  # CPU-only; use a compatible CUDA build if needed
python -m pip install -r requirements.txt  # package versions are not fully locked
```

## Running
- **API**: `python -m uvicorn services.api.main:app --host 127.0.0.1 --port 8000`
- **Studio**: `VEYRA_BACKEND_URL=http://127.0.0.1:8000 streamlit run apps/studio/app.py`
- **Experimental Claude Desktop gateway**: see [`integrations/claude_desktop/README.md`](integrations/claude_desktop/README.md).
  This is a local text-only Messages subset using actual Veyra weights. Desktop requires tool use,
  which is disabled; Desktop connectivity and model selection are not verified.
- **Train**: `python -m ml.training.train_loop --data datasets/processed/pretrain_v5_1500.pkl --steps 50 --batch-size 4 --lr 5e-4`
- **Evaluate**: Use `ml/evaluation/evaluate.py` or manual inference via `VeyraPrime` + tokenizer load
- **Data prep**: `python ml/data/prepare_expanded.py`

## Model / Tokenizer
- Previously reported checkpoint: `checkpoints/veyra004_pretrain_v5/checkpoint_final.pt` (v4 vocab 4096, ~60.2M params, historically reported ~690MB, SHA-256 prefix `7aaee496...`). It is not in this checkout; availability and compatibility must be checked locally.
- Tokenizer: `datasets/processed/tokenizer_veyra004.json` (ByteLevel v4, digit/punct preserved)
- Load trusted-format checkpoints with `ml.training.checkpoint.load_checkpoint(Path(...))`, which uses `weights_only=True`; do not unpickle untrusted weights.

## Known Limitations (honest)
- Veyra-002 / Veyra-003 / early Veyra-004 outputs show token sequences, not coherent text.
- Instruction-tuning attempts (3 prior) collapsed to EOS (`P(0)≈0.9999`) due to empty/incorrect targets; masked-target format built (`datasets/processed/pretrain_it_masked.pkl`) but full IT not executed (interrupted / stop honored).
- Overfit confirmed: rapid loss drop on fixed datasets at 60M params regardless of diversity; larger/multi-source pretraining needed.
- No claim of finished assistant; no deployment to production without coherent-output verification.

## Key Reports (all verified, not rewritten)
- `docs/VEYRA003_MASTER_REPORT.md` — pipeline + architecture
- `docs/VEYRA004_BREAKTHROUGH.md` — pretraining 50-step evidence
- `docs/VEYRA004_EVAL_V5_DIVERSE.md` — real evaluation (6 prompts, token IDs, non-empty but EOS rapid)
- `docs/VEYRA004_CONTINUATION_SUMMARY.md` — interruption / stop / verified state
- `docs/GITHUB_BACKUP_REPORT.md` — backup verification
- `docs/MASTER_DIRECTIVE_BEFF_2026-10-09.md` — master directive confirmation
- `agent/docs/security_prerequisites.md` — security requirements preserved

## Backup / Restore
- Source + docs + tokenizer + setup code are backed up to GitHub; the repository was observed to be public on 2026-12-09. Historical backup reports may describe earlier visibility.
- Large checkpoint files are ignored by Git. A pre-existing public prerelease also contains a checkpoint and processed dataset assets; review its visibility and contents before treating any such artifacts as private. This work did not upload or remove those assets.
- Clone: `git clone https://github.com/eliosmernica15/veyra-labs.git`

## Security / Cost
- All computation local CPU; $0.
- `AGENT_AUTONOMOUS_EXECUTION = False` preserved (verified `agent/core/config.py:24`).
- No secrets committed; `.env` excluded; `.gitignore` protects caches / virtualenv / large binaries.

## ASCEND-5 update (2026-12-09, both master plans)
- **Modern native arch** `VeyraPrimeV2` (RoPE/RMSNorm/SwiGLU/GQA/KV-cache, deterministic seeded
  decoding) alongside the preserved legacy model; versioned + safetensors checkpoints.
- **Deterministic intelligence tools**: exact math engine (the `2×2` consistency fix — tool channel
  measured 20/20 exact vs native smoke model 0/20), sandboxed code execution/debugger, procedural
  3D/spatial math with mesh verification, hybrid retrieval, scoped persistent memory.
- **Platform**: model registry with lifecycle/hashes, foundation catalog + feasibility, model
  router + orchestrator + MCP, distillation (rights/verifier-gated), LoRA/DPO/GRPO, benchmarks
  with native/tool-assisted channels kept separate, 18-section Studio, expanded API (`/api/chat`,
  `/api/math/solve`, `/api/code/run`, `/api/memory`, `/api/retrieval/*`, `/api/registry`,
  `/api/foundations`, `/api/hardware`, `/api/benchmarks/*`, `/api/spatial/*`, `/api/multimodal/*`,
  `/api/orchestrator/*`, `/api/mcp/*`).
- **Honesty boundaries (unchanged)**: native weights still do not demonstrate coherent generation;
  no foundation weights are downloaded in the $0 sandbox (HF unreachable, 4.1 GB RAM) — candidates
  are registered with feasibility, and every answer carries provenance
  (native / third-party / tool-assisted / retrieved-evidence).
- **Security**: `AGENT_AUTONOMOUS_EXECUTION=False` enforced in the loop; weights-only checkpoint
  loading; localhost-default API; Studio approvals are explicit human clicks only.
- Evidence: `docs/ASCEND5_FINAL_REPORT.md`, `docs/ASCEND5_PHASE0_AUDIT.md`,
  `docs/GENERATION_RELIABILITY_AND_MATH.md`, `python scripts/ascend5_verify.py`.
- Full suite: **207 passed** (baseline was 155 passed / 2 failed).

## ASCEND-6 update (2026-12-09)

- Science/unit and bounded symbolic computation, offline interactive 3D/CAD controls, extra
  mesh exports, evidence-gated foundation selection and opt-in plan checkpoints were added.
- Untrusted Python and CAS work require Linux namespace isolation and fail closed when it
  cannot be established. **This is not a security boundary for adversarial multi-tenant use.**
- Memory consent is explicit for persistent user writes. Deletion/expiry are logical, and a
  shared optional API key plus caller-supplied owner IDs do not provide tenant authorization.
- No third-party model was downloaded, loaded or evaluated here; STEP remains pending without
  CadQuery. Do not interpret candidate registration or test doubles as model capability.
- Current evidence, source URLs, reproduction steps and gaps: `docs/ASCEND6_FINAL_REPORT.md`
  and `docs/ASCEND6_RESEARCH_MANIFEST.json`.
