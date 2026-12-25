# Hugging Face Artifact Lifecycle

Soren stores model artifacts, datasets, and backups on Hugging Face. The `hf`
CLI is the only storage tool; there is no custom upload path.

## Layout

| Location | Purpose |
| --- | --- |
| `hf://<namespace>/soren-models` (model repo, private) | Final model weights, tokenizers, configs |
| `hf://<namespace>/soren-datasets` (dataset repo, private) | Curated training and evaluation datasets |
| `hf://buckets/<namespace>/soren-training` | Training checkpoints and intermediate runs |
| `hf://buckets/<namespace>/soren-backups` | Verified state backups (see `docs/BACKUP_MANIFEST.md`) |

Create the repos and buckets with `scripts/create_soren_hub_repos.py`:

```powershell
# Prints the plan only (default). No network, no auth needed.
python scripts/create_soren_hub_repos.py --namespace <namespace>

# Requires `hf auth whoami` to succeed first.
python scripts/create_soren_hub_repos.py --namespace <namespace> --execute
```

The script never accepts a token as an argument. Authentication comes from
`hf auth login` or the `HF_TOKEN` environment variable.

## Installed CLI compatibility (this machine)

The `hf` CLI currently installed on this machine comes from
`huggingface_hub 0.36.2`. It supports
`hf repo create --repo-type model|dataset --private` and **does not have an
`hf buckets` subcommand**. Newer `huggingface_hub` 2.x releases provide
`hf repos create --type model|dataset --private` and `hf buckets create/sync`.

`scripts/create_soren_hub_repos.py` and `sync_checkpoint(...)` probe `hf --help`
before constructing commands:

- On 0.36.2 they select `hf repo create --repo-type ...` for model/dataset repos.
- Bucket creation and `hf buckets sync` are refused with an actionable error
  naming `hf buckets` and the required `huggingface_hub` upgrade instead of
  emitting broken commands. `--repos-only` allows repo-only setup on 0.36.2.
- **Upgrade the `huggingface_hub` CLI to a version with `hf buckets` (e.g. 2.x:
  `python -m pip install -U huggingface_hub`) before bucket sync.**

The existing private repos and buckets under `eliosmernica15`
(`soren-models`, `soren-datasets`, `hf://buckets/eliosmernica15/soren-training`,
`hf://buckets/eliosmernica15/soren-backups`) were created on 2026-12-23 using a
temporary newer CLI install and round-trip verified; no new creation is needed
until they are retired or moved.

## Dry-run first

Every upload path is dry-run by default. `sync_checkpoint(...)` returns the
redacted command it would run and does not touch the runner unless
`dry_run=False` is passed explicitly. Inspect the command, then opt in.

## Checkpoint completion marker

A checkpoint directory is only uploadable once it is complete:

1. `compute_manifest(checkpoint_dir)` hashes every file (SHA-256 + size,
   sorted by relative path). The result is deterministic for identical bytes.
2. `write_completed_marker(checkpoint_dir, manifest)` re-verifies every file on
   disk and only then writes `COMPLETED`. The marker embeds the manifest and its
   canonical SHA-256.
3. `verify_checkpoint(checkpoint_dir)` re-hashes the directory and reports
   missing, resized, tampered, or unexpected files.
4. `sync_checkpoint(...)` refuses to build an upload command unless
   `verify_checkpoint` passes.

Never edit a checkpoint after its marker is written. Write a new directory for
a new step; the old marker then fails verification, which is the intended
behavior.

## No destructive sync

`hf buckets sync` is additive by default. `--delete` is only added when the
caller passes both `allow_delete=True` and `dry_run=False`; a dry run never
shows or runs a delete. Treat deletion of remote checkpoints as a separate,
reviewed operation.

## Token handling

- `HF_TOKEN` comes from the environment only. Never pass `--token`, hard-code a
  token, or write one to a file, log, or commit.
- Commands and captured output are redacted before they are recorded or
  returned; token-like values are replaced with `***`.
- Rotate tokens regularly and revoke any token that may have leaked at
  <https://huggingface.co/settings/tokens>. After rotation, update the
  environment and re-run `hf auth whoami`.
- CI must inject the token as a secret environment variable, never in command
  lines or artifacts.

## Storage budget

Buckets bill for stored bytes, and checkpoints are large. Keep only what is
needed: the latest N steps plus the best checkpoint, and prune the rest
deliberately. Check usage with `hf buckets list` before syncing a long run, and
remember that a backup bucket doubles the footprint of anything mirrored into
it.
