# Veyra Training & Post-Training Pipeline (`ml/training/`, `ml/instruction_tuning/`)

## 1. Hardware Feasibility Gate (`ml/training/hardware.py`)

Before allocating model parameters or launching training, `HardwareInspector.check_training_feasibility()` inspects live CPU cores, available RAM, free disk space, CUDA/VRAM availability, BF16 hardware support, and PyTorch SDPA support. Configs that exceed available memory or request FP16 AMP on CPU are rejected up front.

## 2. Pretraining Engine (`ml/training/train_loop.py`)

- **Architectures**: Supports both legacy `VeyraPrime` (`veyra-004`) and `Veyra005ForCausalLM` (`veyra-005` / `veyra-006-moe`, including MoE auxiliary load-balancing loss).
- **Optimization**: `AdamW` with decoupled weight decay, linear warmup + cosine decay (`WarmupCosineScheduler`), gradient accumulation, gradient norm clipping, and optional BF16/FP16 automatic mixed precision (`GradScaler`) + activation checkpointing.
- **Supervision & Validation**: Token-weighted cross-entropy ignoring `-1` (`IGNORE_INDEX`), strict disjoint train/val verification, `eval()`/`torch.no_grad()` validation preserving training mode, `EarlyStoppingController`, and `AnomalyMonitor` (aborting cleanly on NaN/Inf loss, gradient spikes, or EOS probability collapse).
- **Deterministic Resume & Safetensors**: Saves complete Python `random`, PyTorch CPU/CUDA RNG states, `optimizer`, `scheduler`, and `scaler` state dicts — verified in `test_veyra005_train_safetensors_tracker_and_deterministic_resume` to reproduce bit-equivalent loss trajectories and weights across mid-run restarts. Exports `safetensors_final/model.safetensors` + `metadata.json`.
- **Experiment Provenance (`ExperimentTracker`)**: Logs every run to SQLite (`runs/experiments_v5/experiments.sqlite3`) and immutable JSON manifests.

## 3. Multi-Turn SFT & Preference Optimization (`ml/instruction_tuning/sft_pipeline.py`)

- **Multi-Turn SFT (`prepare_multiturn_sft_dataset`, `run_sft_experiment`)**: Supports `system`, `user`, `assistant`, `tool_call`, and `tool_result` turns with exact response-only loss masking, empty-target rejection, pre/post general-LM retention check, and `compute_eos_collapse_metrics()`.
- **Preference Optimization (`run_preference_optimization`)**: Implements both **DPO** (frozen reference policy) and **ORPO** (reference-free odds-ratio preference alignment, ideal for memory-constrained CPU/single-GPU nodes).
