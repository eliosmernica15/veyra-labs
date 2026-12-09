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

## Veyra-006 Advanced
- MoE + RoPE scale + deeper ctx (`architecture=veyra006`) — [`ml/configs/veyra006.yaml`](ml/configs/veyra006.yaml), [`docs/VEYRA006_ADVANCED.md`](docs/VEYRA006_ADVANCED.md).
- Streaming chat, tool-call parsing, local RAG, DPO: `ml/inference/advanced_chat.py`, `ml/training/dpo.py`, `ml/retrieval/rag.py`.
- API: `GET /api/v2/capabilities`, `POST /api/v2/chat`, `POST /api/v2/chat/stream`.
- Tools are **parsed only**; autonomous execution stays disabled.

## Advanced reasoning logic
- CoT + self-consistency, critique/revise, beam search, entropy-adaptive sampling, ReAct planner, task graphs, verifier ranking.
- Docs: [`docs/ADVANCED_REASONING.md`](docs/ADVANCED_REASONING.md) — engine in [`ml/reasoning/engine.py`](ml/reasoning/engine.py).
- API: `POST /api/v2/reason`, `POST /api/v2/decompose`.

## Top-tier capability surface (Opus/Fable-class APIs)
- Skills, long-term memory, constitutional/safety, multi-agent debate, speculative decoding, multimodal stubs, computer/browser protocol, code interpreter protocol, web search protocol, artifacts, structured JSON, thinking budgets, prompt cache, process rewards, distillation, frontier eval harness, parallel tools, context packing.
- Docs: [`docs/TOP_TIER_CAPABILITIES.md`](docs/TOP_TIER_CAPABILITIES.md)
- API: `POST /api/v2/assistant`, `POST /api/v2/eval/smoke`, expanded `GET /api/v2/capabilities`
- **Not a claim of Opus/Fable weight parity** — capability contracts + orchestration around own weights.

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
pip install torch --index-url https://download.pytorch.org/whl/cpu  # or CUDA if available
# (Additional deps: inspect requirements files if present)
```

## Running
- **API / Studio**: `python apps/studio/app.py` (check `apps/` for exact entry point)
- **Train**: `python -m ml.training.train_loop --data datasets/processed/pretrain_v5_1500.pkl --steps 50 --batch-size 4 --lr 5e-4`
- **Evaluate**: Use `ml/evaluation/evaluate.py` or manual inference via `VeyraPrime` + tokenizer load
- **Data prep**: `python ml/data/prepare_expanded.py`

## Model / Tokenizer
- Best current checkpoint: `checkpoints/veyra004_pretrain_v5/checkpoint_final.pt` (v4 vocab 4096, ~60.2M params, local 690MB, SHA-256 `7aaee496...` — verified, NOT uploaded due to $0/LFS safeguard)
- Tokenizer: `datasets/processed/tokenizer_veyra004.json` (ByteLevel v4, digit/punct preserved)
- Load: `torch.load(path, weights_only=False)`; reconstruct `Config` from saved `config`; `model.load_state_dict`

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
- Source + docs + tokenizer + setup code backed to private GitHub repo (see `docs/GITHUB_BACKUP_REPORT.md`)
- Large checkpoints remain LOCAL; restore from local copy with verified hash.
- Clone: `git clone https://github.com/eliosmernica15/veyra-labs.git` (private; auth required)

## Security / Cost
- All computation local CPU; $0.
- `AGENT_AUTONOMOUS_EXECUTION = False` preserved (verified `agent/core/config.py:24`).
- No secrets committed; `.env` excluded; `.gitignore` protects caches / virtualenv / large binaries.
