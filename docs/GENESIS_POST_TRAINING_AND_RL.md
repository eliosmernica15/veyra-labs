# GENESIS-5: Post-Training, Replay-Balanced Skill Tuning & Verifiable-Reward GRPO

## 1. End-to-End Post-Training Stack
1. **Multi-Turn Tool-Aware SFT (`ml/instruction_tuning/sft_pipeline.py`)**:
   - Strict assistant/tool-call loss masking (`IGNORE_INDEX = -1` on `system`, `user`, and `tool_result` tokens).
   - Automated EOS-collapse gate (`post_eos_metrics.eos_collapsed == False`).
   - Verified SFT validation loss reduction on both tracks:
     - `veyra-007` Dense: `pre_sft_val_loss = 6.91 -> post_sft_val_loss = 4.67` (`candidate_viable = True`)
     - `veyra-007-moe` Sparse MoE: `pre_sft_val_loss = 6.89 -> post_sft_val_loss = 4.58` (`candidate_viable = True`)
2. **Preference Alignment — DPO, ORPO & KTO (`ml/instruction_tuning/sft_pipeline.py`, `ml/post_training/grpo.py`)**:
   - Supports Direct Preference Optimization (DPO), reference-free Odds-Ratio Preference Optimization (ORPO), and unpaired binary Kahneman-Tversky Optimization (`compute_kto_loss`).
3. **50/50 General-Replay Curriculum Mixing (`scripts/run_genesis_pipeline.py`)**:
   - *Key Empirical Discovery*: Pure narrow task fine-tuning without pretraining replay caused catastrophic held-out perplexity forgetting (`PPL = 246,433`). Mixing 50% general pretraining replay batches with 50% non-contaminated completion pairs completely cured catastrophic forgetting—improving held-out test perplexity from **`971.97` (base pretrain) down to `394.62` (Dense) and `417.65` (MoE)** while unlocking non-zero held-out logic and sandbox code pass@1!
4. **Group Relative Policy Optimization with Verifiable Rewards (`ml/post_training/grpo.py`)**:
   - Samples $G = 4$ completions per prompt, scores each exclusively via deterministic numeric/symbolic verification (never model self-judgment), normalizes group advantages $A_i = (r_i - \mu_r) / (\sigma_r + \epsilon)$, and optimizes clipped policy ratios with exact Schulman KL regularization ($\beta = 0.15$) against $\pi_{\text{ref}}$.
   - **Strict Track Separation**: `veyra007_dense_grpo_final` (`820,736` params) and `veyra007_moe_grpo_final` (`1,560,064` params) are trained, saved, and evaluated as completely separate Safetensors lineages.
