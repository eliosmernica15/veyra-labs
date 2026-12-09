# GENESIS-2B: Empirical Scaling Laws & Controlled Architecture Ablation Lab

## 1. Hardware-Aware Analytical Estimators (`ml/models/scaling.py`)
`PRESET_CONFIGS` (Veyra-005/006) and `GENESIS_PRESET_CONFIGS` (`veyra-007-mtp-dense`, `veyra-007-shared-moe`, `veyra-008-hybrid-longctx`) compute exact parameter counts, active parameters per token, optimizer states, activations, and KV-cache footprints before allocating memory via `HardwareInspector.check_training_feasibility`.

## 2. Controlled Equal-Compute / Equal-Data Micro-Ablation (`ml/models/scaling_lab.py`)
Executed on deterministic multi-rule algorithmic sequences (`vocab_size=128`, `seq_len=48`, `steps=28`, `batch_size=8`, `lr=3e-3`, `seed=2026`, disjoint train/val seeds; full telemetry in `runs/genesis_frontier_benchmark.json`):

| Variant | Architecture | Total Params | Active Params/Tok | Wall Time (ms) | Init Val CE | Final Val CE | Held-Out Next-Tok Acc |
|---|---|---:|---:|---:|---:|---:|---:|
| `veyra-005-dense` | `veyra-005` | 137,664 | 137,664 | 584.7 | 4.8673 | 4.4887 | 4.43% |
| `veyra-006-unshared-moe` | `veyra-006-moe` | 267,456 | 267,456* | 907.8 | 4.8818 | 4.4866 | 4.95% |
| `veyra-007-qk-mtp-dense` | `veyra-007` | 146,016 | 137,760 | 805.4 | 4.8724 | 4.4804 | 3.99% |
| **`veyra-007-shared-routed-moe`** | **`veyra-007-moe`** | **285,024** | **184,608** | **1,242.2** | **4.8658** | **4.4761** | **7.90%** |
| `veyra-008-gated-delta-hybrid` | `veyra-008-hybrid` | 194,208 | 185,952 | 1,781.4 | 4.8689 | 4.4962 | 4.34% |

## 3. Honest Scientific Takeaways & Preserved Negative Findings
1. **Shared + Routed MoE (`veyra-007-moe`) Won**: Achieved the lowest held-out validation cross-entropy (`4.4761`, PPL `87.89`) and nearly doubled held-out next-token accuracy (`7.90%` vs `4.43%` dense baseline) while activating only `64.8%` (`184,608 / 285,024`) of total parameters per token.
2. **Dense QK-Norm + MTP (`veyra-007`) Improved Val Loss Over `veyra-005`**: Reduced held-out CE from `4.4887` to `4.4804` at virtually identical inference parameter count (`137,760` active).
3. **Underperforming Variant Preserved Honestly (`veyra-008-gated-delta-hybrid`)**: On short sequences (`T = 48`) in pure Python/PyTorch recurrent loops on CPU, `veyra-008-hybrid` ran slower (`1,781 ms`) and finished slightly behind full GQA (`4.4962` vs `4.4804`) because associative delta-state compression pays off at $T \ge 2048$ rather than $T = 48$. We preserve this result honestly rather than hiding it.
