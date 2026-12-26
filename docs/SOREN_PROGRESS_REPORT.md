# Soren progress report

**Last updated:** 2026-12-23
**Branch:** `feature/soren-model-platform` (from `master` @ `38936f4`)
**Owner decisions (2026-12-24):** no paid compute (CPU-only); leave stale/design-conflict tests documented; no Codespace. HF auth + private repos/buckets active.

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
| P8 Remote orchestrator | scaffolded | WP07/WP38 merged; launcher matches hf 0.36.2 syntax; budget guard refuses with cap 0 |
| P10 Teacher integration | partial | teacher catalog + rights gates merged; license review pending |
| P11 Post-training | done (scaffold) | WP12 merged; SFT masking + verifiable-RL hardening |
| P12 Routing | done (scaffold) | WP11 merged; intent policies, identity gates, consent |
| P13 Unified `/v1` API | done (scaffold) | WP03 merged; 23 contract tests |
| P14 Playground integration | done (scaffold) | WP04 merged; 29 tests; Soren entry appears only from the live catalog |
| P15 Evaluation/release gate | scaffolded | WP08/WP15 merged; WP40 observability merged; policy thresholds need owner sign-off |
| P9 Real training | not approved | owner chose no paid compute; CPU-only smoke completed |
| P16 Scale beyond 3B | design done | WP17/WP37 merged (MoE-350M config exact); WP25 distributed scaffold; no training |

## Verified numbers

- Soren-125M: `param_estimate == num_parameters == 124,278,528`; active/token `121,917,696`.
- Soren-3B sizing spec: `3,003,336,704` (estimate only, not instantiated).

## Baseline (master, this environment)

- Full suite: 87 failed, 337 passed, 15 skipped, 7 collection errors (138 s).
- CI (`Hosted CPU verification`) on the latest open PR: red with the same 7 collection errors; security regression workflow green.

## Sub-agent work packages

| WP | Scope | Branch | State |
|---|---|---|---|
| WP01 | Soren model family + 125M config + tests | `feature/soren-wp01-model` | merged, 5 tests |
| WP02 | Registry schema/alias hardening | `feature/soren-wp02-registry` | merged, 19 tests |
| WP03 | Unified `/v1` API + model service | `feature/soren-wp03-api` | merged, 23 tests |
| WP04 | Studio Playground Soren UI | `feature/soren-wp04-studio` | merged, 29 tests |
| WP05 | HF artifact/checkpoint lifecycle | `feature/soren-wp05-hf-lifecycle` | merged, 12 tests |
| WP06 | Training loop Veyra-007 + resume | `feature/soren-wp06-trainloop` | merged, 4 tests |
| WP07 | Remote orchestrator scaffold | `feature/soren-wp07-remote-orchestrator` | merged, 26 tests |
| WP08 | Evaluation release gate | `feature/soren-wp08-eval-gate` | merged, 36 tests |
| WP09 | Dataset/tokenizer manifests | `feature/soren-wp09-data-manifests` | merged, 37 tests |
| WP10 | Baseline repair (collection) | `feature/soren-wp10-baseline-repair` | merged, 0 collection errors |
| WP11 | Routing + native adapter | `feature/soren-wp11-router` | merged, 16 tests |
| WP12 | SFT masking + verifiable RL | `feature/soren-wp12-post-training` | merged, 22 tests |
| WP13 | Serving backends + Dockerfile.serve | `feature/soren-wp13-serving` | merged, 17 tests |
| WP14 | Teacher distillation pipeline | `feature/soren-wp14-distillation` | merged, 32 tests |
| WP15 | Release packaging + verification | `feature/soren-wp15-release-packaging` | merged, 16 tests |
| WP16 | Remote workspace + CI automation | `feature/soren-wp16-remote-workspace` | merged, 29 config tests |
| WP17 | Scaling plan + tier estimator | `feature/soren-wp17-scaling-plan` | merged, 7 tests |
| WP18 | Legacy API repair + security invariants | `feature/soren-wp18-legacy-api` | merged, 13 stale `/v1` tests triaged |
| WP19 | Config compatibility + V2 detection | `feature/soren-wp19-config-compat` | merged (`08733ce`), 86 passed / 2 skipped on six target files |
| WP20 | Tokenizer repair | `feature/soren-wp20-tokenizer-repair` | merged, 14/14 tokenizer tests |
| WP21 | Protected admin/deploy API | `feature/soren-wp21-admin-api` | merged, 13 tests |
| WP22 | Playground end-to-end test | `feature/soren-wp22-playground-e2e` | merged, 6 e2e tests |
| WP23 | Evaluation runner | `feature/soren-wp23-eval-runner` | merged, 62 tests with gate |
| WP24 | Docs consolidation + model card | `feature/soren-wp24-docs` | merged (`db785ea`), 4 tests |
| WP25 | Distributed scaffold + CPU equivalence | `feature/soren-wp25-distributed` | merged (`d769aff`), 25 tests incl. real 2-proc gloo |
| WP26 | Full-size 125M CPU smoke | `feature/soren-wp26-125m-cpu-smoke` | merged (`0bdac1e`), 124,278,528 trained 2 steps, 13-15 tok/s CPU |
## Full-suite integration checkpoints (feature branch, this environment)

| Checkpoint | Failed | Passed | Skipped | Errors |
|---|---:|---:|---:|---:|
| master baseline | 87 | 337 | 15 | 7 collection |
| before WP10/WP08 merge | 86 | 479 | 15 | 7 collection |
| after WP10/WP08 merge | 93 | 575 | 17 | 0 collection, 37 runtime (claude gateway) |
| checkpoint 2 (WP11-WP15 merged) | 93 | 678 | 17 | 0 collection, 37 runtime (claude gateway) |
| WP16/WP17 merged | 93 | 714 | 17 | 0 collection, 37 runtime (claude gateway) |
| checkpoint 3 (WP18-WP23 merged) | 68 | 784 | 17 | 0 collection, 37 runtime (claude gateway) |
| checkpoint 4 (WP19/WP24/WP25/WP26 merged) | 39 | 885 | 17 | 0 collection, 0 errors |
| checkpoint 5 (WP27-WP29 merged) | 34 | 890 | 17 | 0 collection, 0 errors |
| final (WP30/WP31 merged, local Windows) | 20 | 904 | 17 | 0 collection, 0 errors |
| final (GitHub Actions Ubuntu) | 18 | 919 | 4 | 0 collection, 0 errors |
| checkpoint 6 (WP41-WP44 merged, local Windows) | 20 | 1036 | 17 | 0 collection, 0 errors |
| Soren tests on master (WP41-WP44) | 0 | 566 | 0 | test_soren_*.py all passing |

The failure increase is the 7 previously uncollectable modules now executing; no previously passing test regressed and the collection errors that made CI red are gone. The suite is not yet green (API/model-config drift and two documented security design conflicts remain, see the repair report).

## Pull request

- PR #11 `Soren model platform (P0-P16 engineering, CPU-only)`: **merged** into `master` (merge commit `733f12f`, 2026-12-24).
- GitHub Actions billing is fixed: Soren CI and Security regression are green; Hosted CPU verification remains red only on the ~18 documented stale/design-conflict tests (owner decision, see gate 5).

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
| `eliosmernica15/soren-datasets` | dataset repo | private | created; WP44 uploaded 9 manifest/provenance files under `manifests/` (30,710 B), read-back SHA-256 verified |
| `hf://buckets/eliosmernica15/soren-training` | bucket | private | created, 0 bytes |
| `hf://buckets/eliosmernica15/soren-backups` | bucket | private | created, 0 bytes |

## Owner decisions and remaining gates

1. **GPU budget**: owner declined paid compute; approved cap remains 0 USD. No remote GPU job will be launched; real pretraining, distillation, post-training at scale and deployment remain unexecuted.
2. **Dataset rights/license review**: still required before any corpus ingestion or teacher use; every teacher in the catalog remains unverified.
3. **Evaluation thresholds**: release-gate policy thresholds still need owner sign-off.
4. **Codespaces**: owner declined creating one for now; devcontainer is statically validated.



| WP27 | Dataset loader pickle compatibility | `feature/soren-wp27-dataset-loader` | merged (`858fb2d`), safe weights-only dataset loading |
| WP28 | Agent approval/terminal compat | `feature/soren-wp28-agent-auth` | merged (`cefcca2`), POSIX terminal security + strict approval denials |
| WP29 | DPO/post-training API compat | `feature/soren-wp29-dpo-compat` | merged (`e10f4a7`), DPO adapter + architecture-aware checkpoints |



| WP30 | Legacy ascend6 API drift | `feature/soren-wp30-ascend-api` | merged, all 8 ascend6 API tests pass |
| WP31 | Training-validation compatibility | `feature/soren-wp31-validation-compat` | merged, 4/5 fixed; 1 scheduler-format conflict documented |



5. **Stale tests**: owner chose to leave the ~18 old-contract/design-conflict failures documented; Hosted CPU verification therefore stays red while Soren CI and Security regression are green.




| WP37 | Soren-MoE-350M config (exact 349,075,200 total / 144,994,560 active) | `feature/soren-wp37-moe350` | merged |
| WP38 | HF Jobs launcher matches installed hf 0.36.2 syntax (dry-run only) | `feature/soren-wp38-hf-jobs-syntax` | merged |
| WP39 | CI hardening: scoped mypy/ruff, SBOM, license scan | `feature/soren-wp39-ci-hardening` | merged |
| WP40 | Observability metrics endpoints | `feature/soren-wp40-observability` | merged |


| WP41 | 32k tokenizer training pipeline (proof run: vocab 4096/4096 on repo corpus, round-trip lossless) | `feature/soren-wp41-tokenizer32k` | merged |
| WP42 | MoE-350M CPU smoke (honestly refused: 5,732.8 MB needed vs 2,090.9 MB free; no fake run) | `feature/soren-wp42-moe-smoke` | merged |
| WP43 | Live HTTP server smoke over real TCP (uvicorn subprocess, Studio client) | `feature/soren-wp43-live-server` | merged |
| WP44 | HF manifest/provenance upload to `soren-datasets` (9 files, read-back SHA-256 verified) | `feature/soren-wp44-hf-manifests` | merged |

