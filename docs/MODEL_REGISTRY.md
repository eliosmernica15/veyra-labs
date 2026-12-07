# Veyra Model Registry & Promotion Lifecycle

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
