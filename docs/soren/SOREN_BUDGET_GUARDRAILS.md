# Soren budget guardrails

**Date:** 2026-12-23

## Principle

No paid compute or storage action happens without an explicit owner-approved cap. The agent proposes; the owner approves; the launcher enforces.

## Current budget

- **Approved GPU budget:** 0 USD (none approved at audit time).
- Local CPU work and existing storage are the only free resources available.
- HF private storage and GPU Jobs are blocked until approval.

## Enforcement

- `configs/remote/soren_budget.yaml` (to be added by the training-orchestrator work package) holds `approved_cap_usd`, `per_job_cap_usd`, `currency` and an approval reference.
- The job launcher refuses to submit when the estimated cost exceeds the cap or the cap is zero/missing.
- Job records store estimated vs actual cost; the progress report tracks spend.
- Storage grows are treated like compute: check `hf buckets info`, estimate, ask.

## Approval checklist (owner)

1. Hardware flavor and hourly rate.
2. Estimated hours and total worst-case cost.
3. Dataset and license readiness.
4. Checkpoint retention plan and storage cost.
5. Rollback/abort plan.

Until all five are approved in writing, no job is launched.
