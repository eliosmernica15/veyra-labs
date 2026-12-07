# Veyra Model Registry & Promotion Lifecycle

## Current checkout: Veyra Prime v2 development

- No new pretraining run was performed. The current hardware is a CPU-only PyTorch environment on an AMD Ryzen 7 5700U (8 cores / 16 threads); there is no CUDA device.
- Six preserved checkpoints are present at `checkpoints/checkpoint_final.pt` and `checkpoints/checkpoint_step_{10,20,30,40,50}.pt`. All six strictly load as the legacy learned-position / LayerNorm / GELU architecture with vocab 155 and context 128.
- `checkpoint_final.pt` records step 35. Its exact unique parameter count is 564,352 (the tied embedding/output weight is counted once).
- The legacy `train.pkl` smoke-test dataset has five samples, no declared split, and no manifest. New training and evaluation datasets use `.pt` files loaded with `weights_only=True`; general-purpose loaders reject legacy pickle payloads unless explicitly converted from a trusted source.
- The legacy tokenizer `datasets/processed/tokenizer.json` is checkpoint-compatible but fails ordinary-text round-tripping (for example, spaces inside words). It was preserved unchanged. Newly trained tokenizers use a separate versioned path and require matching newly trained model weights.
- New tokenizer training now seeds the complete ByteLevel alphabet so whitespace and unseen UTF-8 bytes round-trip correctly. This does not change the pinned private Veyra-004 tokenizer, whose decode still alters whitespace, or establish a tokenizer/checkpoint pairing.
- Veyra Prime v2 code adds a modern architecture for new checkpoints, resumable/safeguarded training, and local API inference. A private Veyra-004 checkpoint is separately available and hash-verified, but its training lineage and independent quality remain unverified. The API reports quality as unvalidated.

## Artifact availability

The only checkpoints included in this checkout are the six Veyra-000 files listed
below. The hosted CPU workflow references the private release
`veyra004-v5-cpython-v3.14.7-ctx512-20261010`. Its checkpoint, tokenizer, and
train/validation/test files were downloaded to a temporary directory and match
the workflow's pinned hashes. The checkpoint loads strictly as a 60,218,880-
parameter `veyra-prime-0.2` model at step 100, vocab 4096, and context 512.
These artifacts are not checked into this checkout. The checkpoint records no
training-manifest hash, tokenizer hash, or training-document hashes; the
tokenizer's tested decode alters a newline and adds a leading space. A local
CPU diagnostic measured validation loss 10.8994 and produced incoherent
fixed-prompt output containing API-documentation fragments. Therefore the
artifact identity and shape are verified, but training lineage and independent
evaluation are not.

Veyra-000 (Baseline / Smoke)
- Checkpoint: checkpoints/checkpoint_final.pt
- Step: 35
- Params: 564,352 unique parameters (verified by strict load and exact count)
- Vocab: 155
- Context: 128
- Status: PROTECTED — not overwritten by Phase 9
- Identity: smoke-test baseline only; NOT a capable assistant
- Tokenizer limitation: legacy tokenizer decodes with incorrect spaces; retained for checkpoint compatibility
- Historical lineage entry: Veyra-001 (Phase 9 smoke verification; `checkpoints/veyra001_smoke.pt`, step 5, 3,239,424 params, vocab 200). Its artifact is not present in this checkout; treat this as an archival claim.
- Documented poor output: `hiiii` -> broken fragments (docs/evaluation/BASELINE_EVALUATION.md)

## Historical registry entries

The experiment entries below preserve history from earlier repository states.
Unless an artifact is listed in the current-checkout section above or verified
from the pinned private release, referenced checkpoints, datasets, and metrics
are not present or independently verified in this checkout.

Veyra-001 (Phase 9 — First Substantial Experiment — Verification Only)
- Checkpoint: checkpoints/veyra001_smoke.pt (verification; 5 steps)
- Config: ml/configs/veyra001.yaml
- Dataset: datasets/processed/train_veyra001.pkl / val_veyra001.pkl (v1.0)
- Tokenizer: datasets/processed/tokenizer_veyra001.json (v1.0, vocab 200 chosen; 4096 aspirational)
- Params: 3,239,424 (verified from init + smoke load)
- Step: 5
- Status: VERIFICATION COMPLETE; substantial remote-GPU pretraining NOT executed (no GPU available)
- Baseline comparison: docs/PHASE9_COMPARISON_SMOKE.md
- Milestone: smoke / gibberish (no coherent language achieved — documented honestly)
- Cost: $0
- Lineage: Veyra-001 -> trained/configured from Veyra-000; not replacing baseline

## 1. Formal Promotion Status Definitions (`ml/evaluation/benchmark_suite.py`)

Every checkpoint in Veyra Labs carries an explicit lifecycle status decided deterministically by `PromotionGateEngine`:

- **`Research`**: Untrained or architectural prototype (`veyra-006-moe-research`).
- **`Training`**: Active pretraining run in progress.
- **`Experimental`**: Completed bounded run with high degeneration or incomplete held-out win.
- **`Candidate`**: Passed contamination, reproducibility, and EOS-collapse gates; within tolerance of baseline.
- **`Validated`**: Standalone baseline artifact passing all determinism, load-equivalence, and contamination checks.
- **`Accepted`**: Promoted production/reference checkpoint outperforming or matching baseline on held-out splits with zero safety regressions.
- **`Rejected`**: Failed contamination check, EOS-collapse check, load equivalence, or regressed $>5\%$ on held-out loss.

## 2. Verified Checkpoints & Artifacts Inventory

| Model ID | Arch | Params | Format | Location | SHA-256 / Verification | Status |
|---|---|---|---|---|---|---|
| `veyra-000` (local smoke baseline) | `veyra-004` (`VeyraPrime`) | 564,992 | `.pt` | `checkpoints/checkpoint_final.pt` (step 35) + `step_10..50.pt` | `69f4a114c1a12d879ec52761a8fa02e809dd9fb7be8a8a67f7cf1c358d60afec` (Preserved untouched) | `Validated` |
| `veyra-004-v5-cpython` (remote release) | `veyra-004` (`VeyraPrime`) | 60,240,896 | `.pt` (722.7 MB) | GitHub Release `veyra004-v5-cpython-v3.14.7-ctx512-20261010` | `7aaee496c5adff3f652a30d67b3bf12dc5438505364ea5a7582a869b43b2110b` | `Accepted` (Veyra-004 baseline) |
| `veyra-005-nano-pretrain` | `veyra-005` (RMSNorm+RoPE+SwiGLU+GQA) | 853,120 | `.safetensors` | `checkpoints/veyra005_nano_v1/pretrain/safetensors_final/` | Verified via `metadata.json` tensor SHA-256; loss `6.2915 -> 5.1208` | `Validated` |
| `veyra-005-nano-sft` | `veyra-005` | 853,120 | `.safetensors` | `checkpoints/veyra005_nano_v1/sft_safetensors/` | Multi-turn response-masked SFT; val loss `5.1701 -> 3.2198`, EOS-collapse `False` | `Candidate` |
| `veyra-005-nano-orpo` | `veyra-005` | 853,120 | `.safetensors` | `checkpoints/veyra005_nano_v1/orpo_safetensors/` | Odds-Ratio Preference Optimization (`post_val_pref_acc = 1.0`) | `Candidate` |

> **Audit Reconciliation Note**: Earlier `docs/ARCHITECTURE_AUDIT.md` erroneously described local `checkpoints/checkpoint_final.pt` as a 60M Veyra-004 checkpoint, and `Veyra-000.md` listed an outdated MD5 (`c75c446f...`). Direct binary inspection confirmed local `checkpoints/*.pt` are 564,992-parameter Veyra-000 checkpoints (`vocab=155`), while the 60.2M Veyra-004 v5 checkpoint resides on the verified GitHub Release. Both are preserved intact.
