# Soren progress report

**Last updated:** 2026-12-23
**Branch:** `feature/soren-model-platform` (from `master` @ `38936f4`)
**Owner approvals outstanding:** GPU budget, HF authentication, Codespaces scope

## Status board

| Phase | Status | Evidence |
|---|---|---|
| P0 Baseline audit | done | `docs/SOREN_BASELINE_AUDIT.md` (commit `f6181b6`) |
| P1 Design/ADRs/schemas | done | `docs/soren/ADR-0001..0005`, `SOREN_SCHEMAS.md`, `SOREN_RELEASE_LIFECYCLE.md`, `SOREN_BUDGET_GUARDRAILS.md` |
| P2 GitHub/remote workspace | partial | `gh` authenticated; `codespace` scope missing |
| P3 HF artifact layout | scaffolded | WP05 in progress; `hf` not authenticated |
| P4 Soren-125M config | in progress | WP01 sub-agent; verified 124,278,528 params |
| P5 Registry hardening | in progress | WP02 sub-agent |
| P13 Unified `/v1` API | in progress | WP03 sub-agent |
| P14 Playground integration | in progress | WP04 sub-agent |
| P7 Training-loop correctness | queued | after P4/P5 merge |
| P8 Remote orchestrator | queued | blocked on budget approval for real jobs |
| P9+ Real training / distillation / post-training | blocked | GPU budget + HF auth + dataset rights |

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
| WP07 | Remote training orchestrator scaffold | `wt-remote` | `feature/soren-wp07-remote-orchestrator` | running |
| WP10 | Baseline repair (7 collection errors + triage) | `wt-repair` | `feature/soren-wp10-baseline-repair` | running |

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
