# Soren remote training

**Date:** 2026-12-23
**Scope:** Phase 8 scaffold - remote training orchestrator (WP07)

The remote training path is deliberately conservative: it plans, verifies and
refuses by default. Nothing here spends money or touches the network on its
own, and no GPU budget is approved in this repository.

## Components

| Path | Purpose |
| --- | --- |
| `ml/training/job_launcher.py` | Provider protocol, HF Jobs provider, budget guard, job record, status/cancel/retry/resume helpers. |
| `scripts/run_soren_pretrain.py` | Training entry point used inside the job image. Dry-run by default; `--execute` requires an approved budget and a CUDA GPU. |
| `configs/remote/soren_hf_job.yaml` | Declarative job settings (provider, flavor, image, checkpoint prefix, cost estimate). Template values only. |
| `configs/remote/soren_budget.yaml` | Owner-approved cap, per-job cap, currency and approval reference. |
| `Dockerfile.train` | Non-root training image for `hf jobs run`; no secrets baked in. |

## Submission flow

1. **Resolve the plan locally (free).**

   ```bash
   python scripts/run_soren_pretrain.py \
       --config configs/training/soren_125m_pretrain.yaml \
       --data-manifest datasets/soren/dataset_manifest.json \
       --output-dir checkpoints/soren-125m
   ```

   The plan prints the Soren-125M parameter count, the config and dataset
   manifest SHA-256, the checkpoint prefix, the estimated training memory with
   a 25% safety margin, and the budget check. No output directory is created.

2. **Request budget approval (owner).** Follow the checklist in
   `SOREN_BUDGET_GUARDRAILS.md`. When it is approved, set
   `approved_cap_usd`, `per_job_cap_usd` and `approval_ref` in
   `configs/remote/soren_budget.yaml`. Until then the launcher refuses.

3. **Submit through the launcher.**

   ```python
   from ml.training.job_launcher import (
       DEFAULT_BUDGET_PATH, HFJobsProvider, JobLauncher, JobRequest, load_budget,
   )
   from ml.training.checkpoint_hub import SubprocessRunner

   launcher = JobLauncher(HFJobsProvider(SubprocessRunner()), load_budget(DEFAULT_BUDGET_PATH))
   plan = launcher.submit(request, dry_run=True)    # inspect command + budget report
   record = launcher.submit(request, dry_run=False, record_path="runs/job_record.json")
   ```

   `JobRequest` carries the container command, image digest, source commit,
   config SHA-256, dataset manifest SHA-256, checkpoint prefix and estimated
   cost. Commands are always argument lists; nothing is passed through a
   shell.

## Budget rules

- `approved_cap_usd` of 0 or missing means **no approval**: submit fails with
  an actionable error pointing at the guardrails doc.
- `per_job_cap_usd` of 0 or missing also refuses.
- An estimate above either cap refuses before the provider is called.
- Estimates are `estimated_hourly_usd * estimated_hours` from the job config;
  fill them from the provider price sheet, never from guesswork.
- The job record stores `approved_cap`, `estimated` and `actual` in USD.

## Job records and status

Records follow section 4 of `SOREN_SCHEMAS.md` and are validated on creation,
load and save. `status` is written from provider-reported state only:

- `SCHEDULING`/`PENDING`/`QUEUED` map to `submitted`
- `RUNNING` maps to `running`
- `COMPLETED` maps to `completed` **only after** artifact verification:
  `refresh_record` refuses to mark a record completed unless the caller passes
  `artifacts_verified=True` after verifying checkpoints.
- `FAILED`/`ERROR`/`TIMEOUT` map to `failed`
- `CANCELED`/`CANCELLED` map to `cancelled`
- anything else is an error - the launcher never guesses, and never invents a
  `running` state.

## Checkpoint sync

Checkpoints are verified before they leave the worker
(`ml/training/checkpoint_hub.py`): a `COMPLETED` marker embeds the manifest and
its SHA-256, and `verify_checkpoint` re-hashes every file. Only verified
checkpoints may be synced to `hf://buckets/<ns>/soren-training/...` or used to
resume. `hf buckets sync --delete` is never enabled by default.

## Cancel, retry and resume

- `JobLauncher.cancel(record)` runs `hf jobs cancel` and only records
  `cancelled` when `hf jobs inspect` confirms it.
- `JobLauncher.retry(record, request)` is limited to `failed`/`cancelled`
  records and refuses a request whose checkpoint prefix, config hash or dataset
  manifest hash differs from the original.
- `JobLauncher.resume(record, request, checkpoint_dir=...)` additionally
  requires `checkpoint_hub.verify_checkpoint(checkpoint_dir)` to pass and
  `request.resume_from` to be set. A checkpoint without a valid `COMPLETED`
  marker is refused.

## Token handling

`HF_TOKEN` is read by the `hf` CLI from the environment. It is never an
argument, never written to a config or record, and commands plus captured logs
are redacted before they are returned. `assert_token_safe` refuses any command
that would carry a token-like value or `--token`.

## What is intentionally NOT automated yet

- No real Hugging Face authentication or GPU budget exists here, so every real
  action is refused or a dry run. `--execute` refuses on CPU and without an
  approved budget.
- No automatic image publishing: `Dockerfile.train` must be built and pushed,
  and its digest pinned in `soren_hf_job.yaml` (the template digest is all
  zeros and is rejected for execution).
- No scheduler, queue or spend tracking across jobs; the progress report
  tracks spend manually.
- No automatic checkpoint upload from the training script - sync is a separate
  verified step.
- No `hf jobs stats`-based actual-cost reconciliation into records yet; the
  provider exposes the command but records keep `actual` at 0 until updated.
- No dataset content verification beyond the manifest structure: the training
  data file is checked for existence, and its contents are validated by
  `ml.training.train_loop` when training starts.

## Installed CLI syntax (huggingface_hub 0.36.2, verified 2026-12-25)

hf jobs run on 0.36.2 accepts `-e/--env`, `-s/--secrets` (names only, e.g. `--secrets HF_TOKEN`), `--flavor`, `--timeout`, `-d/--detach`, `--namespace` and the image + command. It has **no volume flags**: datasets/checkpoints cannot be mounted; the job entrypoint must fetch from Hub repos/buckets itself, or the CLI must be upgraded. ml.training.job_launcher builds exactly this syntax, validates flavors against the 0.36.2 help text, and refuses volume-dependent plans on this CLI version. Budget cap remains 0 USD: submission is refused until the owner approves a cap.

