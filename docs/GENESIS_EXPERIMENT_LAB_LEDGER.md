# GENESIS-14D: Experiment Lab, Provenance Ledger & Preserved Negative Findings

## 1. SQLite Lineage & Experiment Registry (`ml/training/experiment_tracker.py`)
Every pretraining and post-training run is logged in SQLite (`runs/experiments_v5`, `runs/experiments_genesis`) with exact git commit hash, hardware inspection snapshot, architecture config JSON, tokenizer SHA-256, dataset manifest SHA-256, step-by-step loss/grad-norm history, and final artifact path.

## 2. Preserved Negative / Failed Hypotheses (Scientific Integrity)
Per GENESIS rules, failed or underperforming runs are preserved as first-class scientific evidence:
1. **Pure Narrow Skill Fine-Tuning Without General Replay (`Rejected` Experiment)**:
   - *Observation*: Fine-tuning `veyra-007` for 85 steps at `lr=2.5e-3` solely on short completion pairs achieved `raw_math = 0.50` by numerical proximity, **but caused catastrophic forgetting on general held-out prose/code (`PPL = 246,433.63`)**.
   - *Fix Adopted*: Introduced 50/50 pretraining replay mixing (`_fine_tune_completion_skill(..., replay_ratio=0.5)`) + higher GRPO KL penalty (`kl_beta = 0.15`), restoring held-out PPL to **`394.62`** (59.4% better than base pretrain `971.97`) while achieving `logic = 0.50..1.00` and `code_pass@1 = 0.50`.
2. **Short-Sequence Hybrid Linear Attention Overhead (`veyra-008-gated-delta-hybrid` at `T = 48`)**:
   - *Observation*: At short sequence length `T = 48` on CPU, recurrent Python step iteration ran `2.2x` slower than fused PyTorch SDPA (`1781 ms` vs `805 ms`) with slightly higher val CE (`4.4962` vs `4.4804`). Preserved in `runs/genesis_frontier_benchmark.json` (`underperforming_variant_preserved`).
