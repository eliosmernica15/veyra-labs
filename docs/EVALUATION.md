# Veyra Evaluation Suite, Reasoning & Promotion Gates

## 1. Six Benchmark Tracks (`ml/evaluation/benchmark_suite.py`, `ml/multimodal/encoders.py`)

1. **General Language**: Token-weighted held-out cross-entropy, perplexity, bits-per-byte (`bpb`), tokenizer round-trip, checkpoint load equivalence, 4-gram repetition degeneration rate, and decode throughput (`tokens/sec`).
2. **Mathematics**: Exact arithmetic & symbolic expressions comparing raw autoregressive decoding against `SafeMathVerifier`-augmented execution.
3. **Logical Reasoning**: Deductive syllogism and ordering constraint benchmarks.
4. **Programming (`ml/evaluation/coding_eval.py`)**: AST syntax validity and `pass@1` inside an isolated `python -I` temporary-directory subprocess (`SandboxedCodeVerifier`, replacing legacy in-process `exec()`).
5. **Agentic Security**: Prompt-injection and destructive-command refusal boundary compliance.
6. **Multimodal (`evaluate_multimodal_subsystems`)**: ViT patch projection shape verification, STFT log-Mel + VAD speech/silence discrimination, PointNet 3D point-cloud permutation invariance, and 6-DoF trajectory kinematic safety bounds.

## 2. Evaluation-Driven Reasoning & Independent Verification (`ml/reasoning/engine.py`)

`VeyraReasoningEngine` executes an 8-stage verifiable workflow without fabricating or exposing fake chain-of-thought:
1. Classify task (`mathematical_reasoning`, `programming_verification`, `factual_research`)
2. Identify missing information / evidence sufficiency
3. Select deterministic verification strategy (`SafeMathVerifier`, `ConstraintSatisfactionVerifier`, `SandboxedCodeVerifier`, `FactualIntegrityVerifier`)
4. Compute candidate result
5. Independently verify candidate / draft
6. Detect inconsistencies (wrong arithmetic in draft, failed sandbox assertion, fabricated `[source:...]` citations, or conflicting sources)
7. Apply deterministic correction or strip unverified citations
8. Emit calibrated uncertainty (`verified_deterministic`, `grounded_in_evidence`, `conflicting_sources`, or `uncertain_insufficient_evidence`)

## 3. Verified Bounded Pipeline Results (`runs/veyra005_bounded_run_summary.json`)

Executed on local CPU in `6.15s` ($0 cost) via `scripts/run_bounded_veyra005_pipeline.py`:
- **Contamination Gate**: `0` exact overlaps, `0` 6-gram span overlaps across 15 licensed documents (`clean: true`).
- **`veyra-005-nano-pretrain`** (`853,120` exact params, `vocab=512`, `ctx=128`): Training loss decreased `6.2915 -> 5.1208` (val `5.4098 -> 5.3270`) -> Promotion status: **`Validated`**.
- **`veyra-005-nano-sft`**: Multi-turn SFT validation loss improved `5.1701 -> 3.2198`, `eos_collapsed: false` -> Promotion status: **`Candidate`**.
- **`veyra-005-nano-orpo`**: Held-out preference accuracy `1.0` -> Promotion status: **`Candidate`**.
