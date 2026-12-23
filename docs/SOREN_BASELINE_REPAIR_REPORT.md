# Soren WP10 — Baseline Repair Report

Work package: **WP10 (baseline repair)**
Worktree: `C:\Users\Admin\AppData\Local\Temp\opencode\wt-repair`
Branch: `feature/soren-wp10-baseline-repair`
Baseline commit: `d9058e1` (merge of Soren WP02 into the model platform branch)
Interpreter: `C:\Users\Admin\AppData\Local\Temp\opencode\soren-venv\Scripts\python`
Environment: `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, Windows 11 (win32), no network in tests.

## Scope

This package repairs the **7 pytest collection errors** on the baseline and triages the
rest of the failures. Files owned by parallel work packages were not modified:
`services/api/main.py`, `apps/studio/*`, `ml/models/*`, `ml/registry/*`,
`ml/training/train_loop.py`.

## Commands and before/after results

```
# collection only
$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'
python -m pytest tests agent/tests --collect-only -q

# full suite
python -m pytest tests agent/tests --continue-on-collection-errors -q
```

| Run | Before | After |
|---|---|---|
| Collection | 468 collected, **7 errors** | **574 collected, 0 errors** |
| Full suite | **87 failed, 366 passed, 15 skipped, 7 collection errors** (82 s) | **94 failed, 426 passed, 17 skipped, 37 runtime errors, 0 collection errors** (256 s) |

The failure count is *not* lower than before, and the suite is **not green**. That is
expected and reported honestly: the 7 files that previously could not even be imported
now execute, so their tests are counted for the first time (42 in the Claude gateway,
4 remaining in the adversarial security suite, 1 in post-training). 60 more tests pass
than before, and no previously passing test was regressed (verified per test file).

## Collection errors repaired (7/7)

| # | Test file | Root cause | Fix |
|---|---|---|---|
| 1 | `tests/integration/test_claude_gateway.py` | `integrations/claude_desktop/inference.py` imported `tokenizer_sha256` from `ml.tokenizer.train_tokenizer` (not defined there) and `sha256_file` from `ml.training.checkpoint` (not defined there). | Added `tokenizer_sha256()` to `ml/tokenizer/train_tokenizer.py` (delegates to the existing `sha256_file` in `ml/tokenizer/artifacts.py`); `inference.py` now imports `sha256_file` from `ml.tokenizer.artifacts`, where it is actually defined. |
| 2 | `tests/test_genesis_suite.py` | `ml/reasoning/v2.py` imports `FactualIntegrityVerifier` (and 3 sibling verifiers) from `ml/reasoning/engine.py`, which had lost them in a merge. | Restored the evaluation-driven verification API (`SafeMathVerifier`, `ConstraintSatisfactionVerifier`, `SandboxedCodeVerifier`, `FactualIntegrityVerifier`, `VerifiedReasoningOutcome`, `VeyraReasoningEngine`) into `ml/reasoning/engine.py`, alongside the existing `AdvancedReasoningEngine`. |
| 3 | `tests/unit/test_ascend5_spatial.py` | `ml/spatial3d/engine.py` had lost `Vec3`, `Quaternion`, `Matrix4`, `Mesh`, mesh helpers and `SceneGraph` in a merge; `geometry_ops.py`/`exporters.py` also import `Mesh`/`Vec3` from it and were unimportable. | Restored the ASCEND spatial-math API into `ml/spatial3d/engine.py` next to the GENESIS `TriMesh` API (both are used by production code). |
| 4 | `tests/unit/test_ascend6_science_geometry.py` | Same as #3 (imports `Vec3`, mesh helpers from `engine`). | Same as #3. |
| 5 | `tests/unit/test_intelligence_rag_multimodal_v5.py` | `agent/core/orchestrator.py` imports `VeyraReasoningEngine` from `ml/reasoning/engine.py` (lost in merge). | Same as #2. |
| 6 | `tests/unit/test_post_training_and_eval_v5.py` | `ml/evaluation/coding_eval.py` imports `SandboxedCodeVerifier` from `ml/reasoning/engine.py` (lost in merge). | Same as #2. |
| 7 | `agent/tests/test_adversarial_security.py` | `ApprovalTokenAuthority` did not exist; `ApprovalSystem` lacked the HMAC-token API (`require_signed_token`, `token_authority`, `compute_binding_hash`, `issue_human_approval_token`, `approved_by`/`auth_token`). | Implemented `ApprovalTokenAuthority` (HMAC-SHA256 tokens bound to action id + binding hash, principal allow-list, expiry, nonce replay protection) and extended `ApprovalSystem` with the signed-token path while keeping the existing receipt path and invariants (single-use ids, no re-approval after consumption, signed token required when `require_signed_token=True`). |

## Additional cheap fixes (not collection errors)

| Change | Effect |
|---|---|
| `agent/core/safeguard_protection.py`: protect `agent/core/audit_crypto.py` and `services/api/main.py`, and add directory protection for `.git/`, `agent/logs/`, `checkpoints/`. | `test_safeguards_block_audit_api_and_checkpoint_writes` passes. |
| `agent/core/terminal_security.py`: added `_build_isolated_env()` (strips secret-bearing variables) and pass it to the executed subprocess. | `test_terminal_env_scrubs_secrets` passes; subprocesses no longer inherit API keys/secrets. |
| `agent/core/approval_system.py` restore | `test_ascend6_orchestration_security` failures 4 → 2; `test_ascend6_foundation_router` 1 → 0 (indirect). |

## Remaining failures (triage)

| Test file | Failing | Likely cause | Class | Fixed? |
|---|---|---|---|---|
| `tests/integration/test_api.py` | 26 | `services/api/main.py` drift: missing `_training_jobs`, `_evaluation_runs`, `RUNTIME_ENVIRONMENT`, `search_approved_documents`, `_load_checkpoint_tokenizer`; several routes return 404. | Excluded file (`services/api/main.py`) | No |
| `tests/integration/test_ascend6_api.py` | 8 | Same API drift (`_retrieval_engine` missing, 404 routes, `KeyError: 'answer'`). | Excluded file | No |
| `tests/integration/test_api_legacy_security.py` | 3 | `services.api.main` lacks `TrainingJobManager`/`_validate_server_bind`; one route no longer raises. | Excluded file | No |
| `tests/unit/test_stage_b_c_data.py` | 2 | `services.api.main` has no `Principal`. | Excluded file | No |
| `tests/unit/test_model_v2.py` | 11 | `ml/models` `Config` drift (`positional_encoding` removed), changed validation behavior. | Excluded file (`ml/models/*`) | No |
| `tests/unit/test_ascend5_model_v2.py` | 2 | `Config.arch_version` missing; `dpo_loss` signature changed. | Excluded file / post-training drift | No |
| `tests/unit/test_evaluation.py` | 9 | 8 × `Config(positional_encoding=...)`; model API drift. | Excluded file (`ml/models/*`) | No |
| `tests/unit/test_training_validation.py` | 6 | `Config(positional_encoding=...)`; checkpoint unpickling error in `train_loop`. | Excluded file (`ml/training/train_loop.py`) | No |
| `tests/integration/test_claude_gateway.py` | 42 (5 failed + 37 errors) | Gateway fixture saves a `VeyraPrimeV2` checkpoint but `load_checkpoint` builds a `VeyraPrime` (v1); state-dict keys mismatch (`pos_embed` vs `final_norm`, `attn.qkv` vs `q_proj/k_proj/v_proj`, ...). Architecture detection lives in `ml/models/*`. | Excluded file (`ml/models/*`) + platform | No |
| `tests/unit/test_tokenizer_artifacts.py` | 4 | Tokenizer CLI lacks `--release-root`/`--release-version`; tokenizer round-trip mismatch; dataset manifest pinning drift. | Real code drift / missing feature | No |
| `tests/unit/test_tokenizer_and_data_v5.py` | 1 | `train_tokenizer()` kwarg renamed: test uses `allow_synthetic_for_testing`, code has `allow_synthetic`. | Real code drift | No |
| `tests/unit/test_tokenizer_integrity.py` | 1 | Round-trip drops a leading space (`' ordinary...'` vs `'ordinary...'`). | Real code drift | No |
| `tests/unit/test_tokenizer_v2.py` | 2 | Vocab/round-trip assertions (`46 == 0`). | Real code drift | No |
| `tests/unit/test_ascend5_security.py` | 4 | Source-level assertions: `uvicorn.run(... host=API_HOST)`, `weights_only=True`, autonomous-execution invariant, protected path list. | Real code drift | No |
| `tests/unit/test_ascend6_checkpoint_safety.py` | 2 | Checkpoint inspector arch label/state-dict drift; one case no longer raises. | Real code drift | No |
| `tests/unit/test_cloud_readiness.py` | 1 | `PermissionError` on file access. | Windows / platform | No |
| `tests/unit/test_post_training_and_eval_v5.py` | 1 | Test passes `Path(checkpoint_path).parent` (a directory) to the benchmark harness, which calls `load_checkpoint(dir)`. | Test/code drift | No |
| `tests/unit/test_ascend6_orchestration_security.py` | 2 | `AgentLoop.authorize_action()` takes `approval_receipt`, tests call `approval=True, approved_by="human"`. | Design conflict (authorization model) | No |
| `agent/tests/test_adversarial_security.py` | 4 | 2 × `os.symlink` needs Windows developer-mode/privilege (`WinError 1314`); 1 × HMAC replay test re-requests a consumed action id, while `test_ascend6_orchestration_security` requires that re-request to raise `ValueError`; 1 × `AgentLoop.authorize_action()` signature. | Windows / design conflict | 2 of 6 fixed |

### Known design conflicts (deliberately not "fixed")

1. **Approval re-request semantics.** `agent/tests/test_adversarial_security.py` re-requests a
   consumed action id (to prove nonce replay is rejected), while
   `tests/unit/test_ascend6_orchestration_security.py` requires re-requesting an existing id to
   raise `ValueError`. Both expectations cannot hold for the same state. The stronger
   invariant (ids are single-use) was kept; the replay test therefore fails at the
   re-request step.
2. **AgentLoop authorization.** Tests from the older principal/boolean model call
   `authorize_action(approval=True, approved_by="human")`; the current loop only accepts a
   verified external receipt. Accepting a bare principal would weaken the external-approval
   invariant, so it was left unchanged.
3. **Symlink tests** require the Windows `SeCreateSymbolicLink` privilege; they are
   environment failures on this machine, not code failures.

## Files changed

- `agent/core/approval_system.py`
- `agent/core/safeguard_protection.py`
- `agent/core/terminal_security.py`
- `integrations/claude_desktop/inference.py`
- `ml/reasoning/engine.py`
- `ml/spatial3d/engine.py`
- `ml/tokenizer/train_tokenizer.py`
- `docs/SOREN_BASELINE_REPAIR_REPORT.md` (this report)

No test was deleted, skipped, or weakened, and no excluded file was modified.
