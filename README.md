# Veyra Labs — Experimental Decoder-Only Transformer (Local, $0)

Status: **Experimental / In Development**. This checkout contains only the small Veyra-000 checkpoint family (vocab 155, context 128); the larger Veyra-004 weights cited in historical reports are not present here. A legacy five-sample pickle has no held-out split and is not loaded by default. No reliable, coherent language-generation capability has been established; do not treat this as a finished assistant.

## Purpose
Build and evaluate a small decoder-only Transformer (VeyraPrime) locally with $0 cost, preserving security (`AGENT_AUTONOMOUS_EXECUTION=False`), documenting all results honestly, and using real only — no fabricated coherence claims.

## Project Structure
- `ml/` — model (`transformer.py`), training loop (`train_loop.py`), tokenizer (`train_tokenizer.py`), data prep (`prepare_expanded.py`)
- `agent/` — agent framework (`core/`, tests, security/prerequisites)
- `apps/` — Studio / API (`app.py`)
- `configs/` — training config (`default.yaml`)
- `datasets/` — legacy tokenizer and a five-sample smoke-test dataset
- `checkpoints/` — six small Veyra-000 checkpoints; no Veyra-004 weights are present in this checkout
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
- **Prepare and train**: `python -m ml.data.prepare --smoke-test --output datasets/processed/train.pt` then `python -m ml.training.train_loop --data datasets/processed/train.pt --output-dir checkpoints/smoke-run --steps 1 --batch-size 1`. This is only a local pipeline smoke test, not meaningful pretraining.
- **Evaluate**: `python -m ml.evaluation.evaluate --checkpoint checkpoints/checkpoint_final.pt --tokenizer datasets/processed/tokenizer.json --data <manifested-heldout-dataset>`; the checked-in dataset is not a valid evaluation set
- **Data prep**: `python ml/data/prepare_expanded.py`

## Model / Tokenizer
- Available baseline: `checkpoints/checkpoint_final.pt` (step 35, vocab 155, context 128, 564,352 unique parameters); five additional step checkpoints are preserved
- The baseline tokenizer is coupled to these weights but decodes ordinary text with incorrect spacing. It is intentionally not modified.
- New tokenizer training writes `datasets/processed/tokenizer_v2.json` by default; it must be paired with newly trained weights and must not be substituted for a legacy checkpoint's tokenizer.
- Load checkpoints with `ml.training.checkpoint.load_checkpoint()`; it safely loads and strictly validates the legacy state dict.

## Known Limitations (honest)
- The available Veyra-000 checkpoint is a smoke-test baseline, not a capable assistant.
- Historical Veyra-002 / Veyra-003 / Veyra-004 reports describe experiments whose larger weights are not present in this checkout.
- Instruction-tuning attempts (3 prior) collapsed to EOS (`P(0)≈0.9999`) due to empty/incorrect targets; masked-target format built (`datasets/processed/pretrain_it_masked.pkl`) but full IT not executed (interrupted / stop honored).
- Overfit confirmed: rapid loss drop on fixed datasets at 60M params regardless of diversity; larger/multi-source pretraining needed.
- No held-out evaluation is currently possible: the legacy `datasets/processed/train.pkl` contains five samples, no declared split, and no manifest.
- No claim of finished assistant; no deployment to production without coherent-output verification.

See [docs/MODEL_REGISTRY.md](docs/MODEL_REGISTRY.md) for verified checkpoint facts and current Veyra Prime v2 implementation status.
See [docs/enterprise_frontier_baseline.md](docs/enterprise_frontier_baseline.md) for the audited initiative baseline, principal blockers, and verified limits.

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
- Agent execution is mock-only by default; real restricted execution requires explicit `VEYRA_AGENT_MOCK_ONLY=false` configuration and action-bound external approval.
- No secrets committed; `.env` excluded; `.gitignore` protects caches / virtualenv / large binaries.
