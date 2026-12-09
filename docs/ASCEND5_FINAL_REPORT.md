# VEYRA PRIME — ASCEND-5 Final Report (both uploaded plans)

**Branch:** `arena/31d0bef4-veyra-labs` (from master `6f611a6`) · **Date:** 2026-12-09 · **Cost:** $0 ·
**Invariant:** `AGENT_AUTONOMOUS_EXECUTION = False` (verified by test)

## What was actually changed (by subsystem)
- **Native model**: new `VeyraPrimeV2` (RoPE applied, RMSNorm, SwiGLU, GQA, SDPA, KV cache,
  seeded/greedy deterministic decoding); legacy model kept compatible + given the same
  deterministic decoding. Versioned checkpoints (`veyra-v2` vs `veyra-legacy-v1`), safetensors.
- **Math (§7 critical fix)**: deterministic AST calculator with exact-Fraction cross-verification,
  SymPy symbolic path, NL router; `/api/chat` never routes exact arithmetic through a sampler.
- **Code**: sandboxed subprocess execution (scrubbed env, timeouts), static analysis,
  reproduction-first debugger with the PR #7 stale-bytecode fix.
- **Spatial/3D**: vectors/quaternions/matrices, procedural meshes (cube/sphere/cylinder/torus),
  OBJ/STL export+parse, watertight/volume verification, scene graphs, Blender/CadQuery script generation.
- **Research/memory**: SQLite scoped memory (5 scopes, isolation, secret rejection, audited deletes),
  BM25+TF-IDF hybrid retrieval with attribution + contradiction detection.
- **Platform**: model registry (lifecycle + audit + hashes, 18 records), foundation catalog with
  live hardware feasibility, lazy HF backend (honest unavailable), model router/gateway,
  multi-role orchestrator (DAG, budgets, approval-gated), MCP server (read-only tools),
  distillation pipeline (rights + verifier gates), LoRA/DPO/GRPO implementations,
  warmup-cosine LR + anomaly monitoring in training, hardware inspector, scaling laws.
- **Evaluation**: corrected evaluator (exact round-trip, no dummy fallback); benchmarks with
  native/tool-assisted channels strictly separated; 20× consistency suite; unseen-operand math bank.
- **API/Studio**: cached model lifecycle + 15 new endpoints; Studio expanded to 18 real-data
  sections with click-driven (never programmatic) approvals.
- **Security**: autonomous invariant enforced at loop entry, permission alias unified,
  weights-only checkpoint loading, localhost-default API, portable-path tokenizer fix,
  synthetic-tokenizer fallback now opt-in. PR #7 reconciled by porting (see PR7_RECONCILIATION.md), **not merged**.

## Experiments actually executed (evidence, not claims)
| Experiment | Result |
|---|---|
| Full test suite | **207 passed, 0 failed** (baseline: 155 passed, 2 failed — both causes fixed) |
| Tool-assisted math (seeded unseen operands) | **20/20 exact**, all Fraction-verified |
| Native consistency (veyra-000, 6q × 20 greedy) | exact **0.00**, consistency **1.00**, invalid **1.00** — deterministic decoding works; the smoke model cannot do arithmetic (hence the tool router) |
| Coding harness (reference solutions) | 5/5 pass under sandboxed tests (harness validation, not a model claim) |
| VeyraPrimeV2 training run | 30 steps, 733,952 params, train loss 5.06→4.09, val loss 4.36 (ppl 78.3, 21 samples); checkpoint sha256 `be95ffdbaa3f03fc2bf88c438e33048326b5a6682159fc3d1e7c768a7be7faf2` (+ safetensors, keys verified identical) — **pipeline smoke run, not a capability claim** |
| LoRA / DPO / GRPO | unit-tested incl. LoRA merge, DPO preference direction after teaching, GRPO advantages |

## Acceptance criteria (plan 1 §15) — honest status
A. Real model loads from verified weights — **yes** (legacy + v2, hashes in registry).
B. Tokenizer exactly compatible — **yes** (vocab/hash enforced at load; exact round-trip tested).
C. Coherent responses on unseen prompts — **not demonstrated** for native weights (documented since Veyra-002; token fragments remain). Deterministic tools + retrieval are coherent by construction.
D. Reliable instruction following — **not demonstrated** natively; tool channels follow instructions exactly.
E. Supported arithmetic via verifiable path — **yes, 100%** on the seeded bank.
F. Consistent answers under controlled decoding — **yes** (greedy/seeded reproduction bit-exact; measured consistency 1.00).
G. Generate + execute testable code in controlled env — execution/verification **yes**; code *generation* quality rides on future foundation weights (labelled).
H. Identify/correct actual errors — **yes** for tool-verifiable work (reproduction-first debugger, verifier gates); model self-correction not claimed.
I. Documented training/eval workflows — **yes** (train_loop upgrades, train_v2, benchmarks, verify script).
J. Reproducible benchmarks — **yes** (`/api/benchmarks/*`, `scripts/ascend5_verify.py`, provenance records).
K. Security guarantees preserved — **yes** (see SECURITY_VERIFICATION_ASCEND5.md).
L. Usable via Veyra API independently — **yes** (native generation without any paid/external service).
M. Capability attribution honest — **yes** (provenance on every response; registry `origin` field).

## Blockers / next justified steps
1. **Foundation weights**: sandbox has no HF route + 4.1 GB RAM. On the user's machine: verify a
   license, download a 1.7B–4B INT4/GGUF candidate, set `VEYRA_FOUNDATION_MODEL`, and the router/API
   pick it up with attribution. GPT-OSS needs its Harmony template path (backend supports templates).
2. **Real training data**: acquire gated datasets from `docs/research_manifest.json` through the
   rights/contamination gates; then continued pretraining + SFT/DPO on V2.
3. **PR #7**: human-reviewed merge for React Studio + Genesis artifacts (conflicts in security files).
4. **GPU specialists** (VLM/ASR/T2I/TRELLIS): registered; need GPU hardware.
5. Native coherent generation requires the larger-scale training above — no shortcut is claimed.

## Git status
Branch `arena/31d0bef4-veyra-labs`; PR #7 untouched (still open/conflicting on its own branch);
no protected checkpoint overwritten; generated checkpoints stay local (gitignored) with hashes recorded here and in the registry.
