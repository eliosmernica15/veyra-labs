# Soren progress report

**Last updated:** 2026-12-23
**Branch:** `feature/soren-model-platform` (from `master` @ `38936f4`)
**Owner approvals outstanding:** GPU budget, HF authentication, Codespaces scope

## Status board

| Phase | Status | Evidence |
|---|---|---|
| P0 Baseline audit | done | `docs/SOREN_BASELINE_AUDIT.md` (commit `f6181b6`) |
| P1 Design/ADRs/schemas | done | `docs/soren/ADR-0001..0005`, `SOREN_SCHEMAS.md`, `SOREN_RELEASE_LIFECYCLE.md`, `SOREN_BUDGET_GUARDRAILS.md` |
| P2 GitHub/remote workspace | active | devcontainer + CI workflows merged; `codespace` scope granted; Actions billing unblocked (runs execute) |
| P3 HF artifact layout | active | private repos + buckets created; upload/read-back checksum verified |
| P4 Soren-125M config | done | `ml/models/soren.py`; exact 124,278,528 verified |
| P5 Registry hardening | done | WP02 merged; provenance fields, deploy guard, alias store |
| P6 Dataset/tokenizer reproducibility | scaffolded | WP09 merged; manifests/isolation/contamination tooling |
| P7 Training-loop correctness | done (CPU) | WP06 merged; deterministic resume test |
| P8 Remote orchestrator | scaffolded | WP07 merged; budget guard refuses with cap 0 |
| P10 Teacher integration | partial | teacher catalog + rights gates merged; license review pending |
| P11 Post-training | done (scaffold) | WP12 merged; SFT masking + verifiable-RL hardening |
| P12 Routing | done (scaffold) | WP11 merged; intent policies, identity gates, consent |
| P13 Unified `/v1` API | done (scaffold) | WP03 merged; 23 contract tests |
| P14 Playground integration | done (scaffold) | WP04 merged; 29 tests; Soren entry appears only from the live catalog |
| P15 Evaluation/release gate | scaffolded | WP08 merged; policy thresholds need owner sign-off; WP15 packaging merged |
| P9 Real training | blocked | GPU budget + HF auth + dataset rights |
| P16 Scale beyond 3B | design done | WP17 merged; scaling plan + tier estimator; no training |

## Verified numbers

- Soren-125M: `param_estimate == num_parameters == 124,278,528`; active/token `121,917,696`.
- Soren-3B sizing spec: `3,003,336,704` (estimate only, not instantiated).

## Baseline (master, this environment)

- Full suite: 87 failed, 337 passed, 15 skipped, 7 collection errors (138 s).
- CI (`Hosted CPU verification`) on the latest open PR: red with the same 7 collection errors; security regression workflow green.

## Sub-agent work packages

| WP | Scope | Worktree | Branch | State |
|---|---|---|---|---|
| WP01 | Soren model family + 125M config + tests | `wt-model` | `feature/soren-wp01-model` | merged (`7eac7d1`), 5 tests pass |
| WP02 | Registry schema/alias hardening | `wt-registry` | `feature/soren-wp02-registry` | merged (`d9058e1`), 19 tests pass |
| WP03 | Unified `/v1` API + model service | `wt-api` | `feature/soren-wp03-api` | merged (`8d3e174`), 23 tests pass; integration fixture fix (`527e76e`) |
| WP04 | Studio Playground Soren UI | `wt-studio` | `feature/soren-wp04-studio` | merged (`f741078`), 29 tests pass |
| WP05 | HF artifact/checkpoint lifecycle | `wt-hf` | `feature/soren-wp05-hf-lifecycle` | merged (`c24eb2a`), 12 tests pass |
| WP06 | Training loop Veyra-007 support + resume test | `wt-train` | `feature/soren-wp06-trainloop` | merged (`5eed46f`), 4 smoke tests pass |
| WP07 | Remote training orchestrator scaffold | `wt-remote` | `feature/soren-wp07-remote-orchestrator` | merged (`6350e53`), conflict resolved in favor of WP06 train loop; 26 tests pass |
| WP08 | Evaluation release gate | `wt-eval` | `feature/soren-wp08-eval-gate` | merged (`4bc9ee4`), 36 gate tests pass |
| WP09 | Dataset/tokenizer manifests | `wt-data` | `feature/soren-wp09-data-manifests` | merged (`6582d77`), 37 tests pass |
| WP10 | Baseline repair (7 collection errors + triage) | `wt-repair` | `feature/soren-wp10-baseline-repair` | merged (`851804b`), 0 collection errors, report `docs/SOREN_BASELINE_REPAIR_REPORT.md` |
| WP11 | Model routing + native backend adapter | `wt-router` | `feature/soren-wp11-router` | merged (`58462cc`), 16 tests pass |
| WP12 | SFT masking + verifiable-RL hardening | `wt-post` | `feature/soren-wp12-post-training` | merged (`cb39a34`), 22 tests pass |
| WP13 | Serving backends + Dockerfile.serve | `wt-serve` | `feature/soren-wp13-serving` | merged (`5e31b58`), 17 tests pass |
| WP14 | Teacher distillation pipeline | `wt-distill` | `feature/soren-wp14-distillation` | merged (`30ae97c`), 32 tests pass |
| WP15 | Release packaging + artifact verification | `wt-pack` | `feature/soren-wp15-release-packaging` | merged (`243cfaf`), 16 tests pass |
| WP16 | Remote workspace + CI automation | `wt-ci` | `feature/soren-wp16-remote-workspace` | merged (`8bafd6b`), 29 config tests pass |
| WP17 | Scaling plan + tier estimator | `wt-scale` | `feature/soren-wp17-scaling-plan` | merged (`d4f51f8`), 7 tests pass |

## Full-suite integration checkpoints (feature branch, this environment)

| Checkpoint | Failed | Passed | Skipped | Errors |
|---|---:|---:|---:|---:|
| master baseline | 87 | 337 | 15 | 7 collection |
| before WP10/WP08 merge | 86 | 479 | 15 | 7 collection |
| after WP10/WP08 merge | 93 | 575 | 17 | 0 collection, 37 runtime (claude gateway) |
| checkpoint 2 (WP11-WP15 merged) | 93 | 678 | 17 | 0 collection, 37 runtime (claude gateway) |
| final (WP16/WP17 merged) | 93 | 714 | 17 | 0 collection, 37 runtime (claude gateway) |

The failure increase is the 7 previously uncollectable modules now executing; no previously passing test regressed and the collection errors that made CI red are gone. The suite is not yet green (API/model-config drift and two documented security design conflicts remain, see the repair report).

## Pull request

- PR #11 (draft): `Soren model platform: foundation (P0-P8 scaffold)` -> `master`.
- GitHub Actions cannot start: account-level billing/spending-limit failure reported by GitHub (owner action required; see Blockers).

## Commits

- `f6181b6` docs: Soren Phase 0 baseline audit.
- `772c2f1` docs(soren): Phase 1 ADRs, schemas, release lifecycle, budget guardrails, progress report.
- `7eac7d1` Merge `feature/soren-wp01-model` (Soren-125M builder + tests).
- `c24eb2a` Merge `feature/soren-wp05-hf-lifecycle` (checkpoint manifest/sync tooling).
- `d9058e1` Merge `feature/soren-wp02-registry` (Soren provenance fields + alias store).
- `1d43c27` docs: progress report update.
- `8d3e174` Merge `feature/soren-wp03-api` (unified `/v1` catalog + chat completions). Follow-up `527e76e` fixes API test fixtures for the registry deploy guard.
- `f741078` Merge `feature/soren-wp04-studio` (Playground Soren dropdown, streaming chat, consent).
- `5eed46f` Merge `feature/soren-wp06-trainloop` (Veyra-007 training support + deterministic resume).
- `3afda0c` docs: WP03/WP04/WP06 merges and CI billing blocker.
- `6350e53` Merge `feature/soren-wp07-remote-orchestrator` (job launcher, budget guard, Dockerfile.train); train_loop conflict resolved in favor of WP06.
- `4bc9ee4` Merge `feature/soren-wp08-eval-gate` (release gate + packaging policy).
- `851804b` Merge `feature/soren-wp10-baseline-repair` (0 collection errors; report).
- `36a5c00` docs: progress report.
- `58462cc` Merge `feature/soren-wp11-router` (intent routing, identity gates, consent).
- `cb39a34` Merge `feature/soren-wp12-post-training` (SFT masking, verifiable RL).
- `5e31b58` Merge `feature/soren-wp13-serving` (serving backends, Dockerfile.serve).
- `30ae97c` Merge `feature/soren-wp14-distillation` (teacher distillation pipeline).
- `243cfaf` Merge `feature/soren-wp15-release-packaging` (release packaging + verification).

## Verified Soren test counts on the feature branch

After all merges: `test_soren_model` 5, `test_soren_hf_lifecycle` 10, `test_soren_registry` 14, `test_soren_api` 23, `test_soren_studio` 15, `test_soren_train_smoke` 4, `test_soren_remote_orchestrator` 26, `test_soren_release_gate` 36, `test_soren_dataset_manifests` 37, `test_soren_teacher_catalog` 7, `test_soren_router` 16, `test_soren_post_training` 22, `test_soren_serving` 17, `test_soren_distillation` 32, `test_soren_release_packaging` 16 - all passing, each re-run by the integration agent before merge.

## Job IDs

None. No compute jobs have been launched.

## Artifact hashes

Tracked baseline artifacts are listed in `docs/SOREN_BASELINE_AUDIT.md` Section 3. Soren artifacts: none yet.

## Budget

- GPU spend to date: 0 USD.
- Approved cap: 0 USD. Nothing paid may run until the owner approves (see `docs/soren/SOREN_BUDGET_GUARDRAILS.md`).

## Hugging Face resources (created 2026-12-23)

| Resource | Type | Visibility | State |
|---|---|---|---|
| `eliosmernica15/soren-models` | model repo | private | created; round-trip probe uploaded and read back with matching SHA-256 (`ce49a310...ab3fbb`) |
| `eliosmernica15/soren-datasets` | dataset repo | private | created, empty |
| `hf://buckets/eliosmernica15/soren-training` | bucket | private | created, 0 bytes |
| `hf://buckets/eliosmernica15/soren-backups` | bucket | private | created, 0 bytes |

## Blockers

1. **GPU budget**: no approved cap yet (0 USD). Owner must approve a per-job cap before any paid training job.
2. **Dataset rights/license review**: required before corpus ingestion or teacher use; every teacher in the catalog is still unverified.
3. **Evaluation thresholds**: the release-gate policy thresholds need owner sign-off.
4. **Codespaces**: enabled but no Codespace created yet; machine choice/quota is an owner decision.
