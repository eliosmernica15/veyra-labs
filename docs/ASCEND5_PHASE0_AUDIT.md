# ASCEND-5 Phase 0 — Repository & Artifact Reconciliation (evidence-backed)

**Date:** 2026-12-09 · **Base commit:** `6f611a687776e3785fcfa90ec97d7f9d86963f85` (master, PR #6 merge) ·
**Work branch:** `arena/31d0bef4-veyra-labs` · **Cost:** $0 · **Security invariant:** `AGENT_AUTONOMOUS_EXECUTION = False` (verified)

## Git state (verified with git/gh)
- Remote: `origin https://github.com/eliosmernica15/veyra-labs.git`; branches: `master`, `origin/master`, this work branch.
- PR #6 (security/API hardening): **merged** — its content is the base of this work.
- PR #7 `arena/b3ed8339-veyra-labs` → `main`: **OPEN, CONFLICTING** (224 files differ from this checkout).
  It contains ASCEND-0→4 / Genesis work. Commit `a9fe6d1` (named in the earlier ASCEND-4 report as
  "Veyra-009 v2, 4.7M params, 6,000 steps") **does not exist as an object in this repository**
  (`git cat-file -t a9fe6d1` → invalid). No `veyra009` checkpoint exists on disk here. Conclusion:
  that report describes work that lives only on the PR #7 branch lineage (or outside this repo);
  it is **not** silently assumed present. See `docs/PR7_RECONCILIATION.md`.
- PR #7 was **not merged** in this session (per plan rule: no wholesale security-file conflict resolution).

## Checkpoint inventory on disk (SHA-256 computed this session, `ml/registry/data/models.json`)
| File | Registry id | SHA-256 (prefix) | Notes |
|---|---|---|---|
| checkpoints/checkpoint_final.pt | veyra-000 | `69f4a114c1a12d87…` | step 35, vocab 155, protected baseline |
| checkpoints/checkpoint_step_10.pt | …step_10 | `17aa5fd123ad86f8…` | same legacy series |
| checkpoints/checkpoint_step_20.pt | …step_20 | `ec6ee920ddb8f76a…` | same |
| checkpoints/checkpoint_step_30.pt | …step_30 | `ec7b5b92b77a50be…` | same |
| checkpoints/checkpoint_step_40.pt | …step_40 | `5521016393c04e71…` | same |
| checkpoints/checkpoint_step_50.pt | …step_50 | `4eb6124636a1db43…` | same |
| checkpoints/veyra010_v2_smoke/checkpoint_final.pt | veyra-010-v2-smoke | `be95ffdbaa3f03fc…` | **new this session**, 733,952 params, veyra-v2, step 30 |

Historical checkpoints are `downloaded` in the registry, never overwritten (exclusive-write policy preserved).

## Codebase state at entry (from ARCHITECTURE_AUDIT.md + direct inspection)
- Legacy Transformer: RoPE class present but **unused**; learnable positions; LayerNorm/GELU; no KV cache;
  generation reseeded the *global* RNG. → Fixed by new `VeyraPrimeV2` + legacy deterministic decoding.
- Evaluation: loose round-trip (`test_text in decoded or len>0`), silent zero-token dummy fallback. → Replaced.
- API: good hardening from PR #6, but `/generate` reloaded the checkpoint per request and `__main__` hardcoded `0.0.0.0`. → Cached lifecycle, env host.
- Studio: programmatic `authorize_action(approval=True)` on load. → Click-driven approval flow.
- Agent loop: `self.enforcer` vs `self.permissions` inconsistency; autonomous flag not checked at entry. → Alias + entry guard.
- Checkpoint loading: `weights_only=False`. → `weights_only=True` + arch dispatch + safetensors.
- Tokenizer: synthetic fallback on small corpora; Windows-path records broke loading on Linux. → Opt-in synthetic + portable resolution.
- Training: excellent provenance, but fixed LR, no anomaly detection. → Warmup-cosine + `AnomalyMonitor`.

## Baseline tests (before changes)
`pytest tests/unit tests/integration agent/tests` → **155 passed, 2 failed**
(`test_data_preparation_reproducible` — Windows tokenizer path; `test_generate_needs_checkpoint` — checkpoint selection).
Both root causes fixed in this session; see final report for the post-change count.

## Hardware (this sandbox, measured — `ml/hardware/inspector.py`)
2 logical threads · 4.1 GB RAM · no GPU · Python 3.11.2 · PyTorch 2.6.0+cu124 (CPU-usable, CUDA unavailable) ·
~8–20 GB free disk (varies after local installs). Consequence: ≥7B-class fp16 foundations cannot run here;
see `docs/HARDWARE_COMPATIBILITY.md`.
