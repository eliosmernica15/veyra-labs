# Soren progress report

**Last updated:** 2026-12-23
**Branch:** `feature/soren-model-platform` (from `master` @ `38936f4`)
**Owner approvals outstanding:** GPU budget, HF authentication, Codespaces scope

## Status board

| Phase | Status | Evidence |
|---|---|---|
| P0 Baseline audit | done | `docs/SOREN_BASELINE_AUDIT.md` (commit `f6181b6`) |
| P1 Design/ADRs/schemas | done | `docs/soren/ADR-0001..0005`, `SOREN_SCHEMAS.md`, `SOREN_RELEASE_LIFECYCLE.md`, `SOREN_BUDGET_GUARDRAILS.md` |
| P2 GitHub/remote workspace | partial | `gh` authenticated; `codespace` scope missing; GitHub Actions blocked by account billing |
| P3 HF artifact layout | scaffolded | WP05 merged (dry-run tooling); `hf` not authenticated |
| P4 Soren-125M config | done | `ml/models/soren.py`; exact 124,278,528 verified |
| P5 Registry hardening | done | WP02 merged; provenance fields, deploy guard, alias store |
| P6 Dataset/tokenizer reproducibility | scaffolded | WP09 merged; manifests/isolation/contamination tooling |
| P7 Training-loop correctness | done (CPU) | WP06 merged; deterministic resume test |
| P8 Remote orchestrator | scaffolded | WP07 merged; budget guard refuses with cap 0 |
| P10 Teacher integration | partial | teacher catalog + rights gates merged; license review pending |
| P11 Post-training | in progress | WP12 running |
| P12 Routing | in progress | WP11 running |
| P13 Unified `/v1` API | done (scaffold) | WP03 merged; 23 contract tests |
| P14 Playground integration | done (scaffold) | WP04 merged; 29 tests; Soren entry appears only from the live catalog |
| P15 Evaluation/release gate | scaffolded | WP08 merged; policy thresholds need owner sign-off |
| P9 Real training | blocked | GPU budget + HF auth + dataset rights |
| P16 Scale beyond 3B | blocked | requires P9 evidence + owner compute plan |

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
| WP11 | Model routing + native backend adapter | `wt-router` | `feature/soren-wp11-router` | running |
| WP12 | SFT masking + verifiable-RL hardening | `wt-post` | `feature/soren-wp12-post-training` | running |

## Full-suite integration checkpoints (feature branch, this environment)

| Checkpoint | Failed | Passed | Skipped | Errors |
|---|---:|---:|---:|---:|
| master baseline | 87 | 337 | 15 | 7 collection |
| before WP10/WP08 merge | 86 | 479 | 15 | 7 collection |
| after WP10/WP08 merge | 93 | 575 | 17 | 0 collection, 37 runtime (claude gateway) |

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

## Verified Soren test counts on the feature branch

`test_soren_model.py` 5 passed, `test_soren_hf_lifecycle.py` 10 passed, `test_soren_registry.py` 14 passed (29 total, re-run after each merge).

## Job IDs

None. No compute jobs have been launched.

## Artifact hashes

Tracked baseline artifacts are listed in `docs/SOREN_BASELINE_AUDIT.md` Section 3. Soren artifacts: none yet.

## Budget

- GPU spend to date: 0 USD.
- Approved cap: 0 USD. Nothing paid may run until the owner approves (see `docs/soren/SOREN_BUDGET_GUARDRAILS.md`).

## Blockers

1. `gh auth refresh -h github.com -s codespace` (owner action) for remote Codespace work.
2. `hf auth login` with a fine-grained write token (owner action) for Hub storage.
3. Owner-approved GPU budget cap before any remote training.
4. Dataset license review before any corpus ingestion or teacher use.
5. **GitHub Actions billing**: workflow jobs do not start because of failed account payments / spending limit. Owner must fix billing settings before remote CI results exist. Local pinned-venv verification continues meanwhile.
