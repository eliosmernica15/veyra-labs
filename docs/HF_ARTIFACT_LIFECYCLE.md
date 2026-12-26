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

## WP44 manifest bundle (uploaded 2026-12-26)

`scripts/upload_soren_manifests.py` (dry-run by default; `--execute` to
upload) publishes a curated metadata-only bundle to
`eliosmernica15/soren-datasets` under the `manifests/` prefix. No weights,
dataset corpus files, or secrets are uploaded: every file is allowlisted,
refused when over 10 MB or matching a secret pattern, and printed with its
SHA-256 before upload. The generated `manifests/artifact_hashes.json`
(schema `soren.artifact_hashes.v1`, `source_commit`
`78541a29564bbd51351599a6925928bb35bbd783`) records full SHA-256 + size +
path for all 67 git-tracked files under `checkpoints/` and `datasets/`
(71,370,581 bytes total), computed fresh at upload time.

Uploaded 2026-12-26 and verified by reading back
`manifests/artifact_hashes.json` and `manifests/docs/soren/SOREN_SCHEMAS.md`
via `hf download` (SHA-256 matched the uploaded values below):

| Repo path | Bytes | SHA-256 |
| --- | ---: | --- |
| `manifests/artifact_hashes.json` | 12620 | `58bd187eff65c3065f367ec65bf671ff228b02447f90dcc1cd97a576a5aa47e9` |
| `manifests/configs/remote/soren_budget.yaml` | 427 | `c09b8477489fb16c9c12e953b6a732a359e8377234780040d4c37bcdbf3b3bf9` |
| `manifests/configs/remote/soren_hf_job.yaml` | 1185 | `eaa66ab1fb519409b4cb0b5d7334c7a3aae783694ccef050356c1d186b047329` |
| `manifests/configs/soren/eval_policy.yaml` | 1846 | `09b840fcea97d66fc25c9ad4a80b2f2902baec9a259c034aca97e738f7b68f39` |
| `manifests/docs/SOREN_BASELINE_AUDIT.md` | 8951 | `ac8a3bd947eba564b06657275b9743b182d93a43de51b9a9ef947a4b6d3c3ad0` |
| `manifests/docs/SOREN_PROGRESS_REPORT.md` | 11991 | `2aba29de7f1b627764c9c82930419977513a568feed332be875425adada096d9` |
| `manifests/docs/soren/SOREN_BUDGET_GUARDRAILS.md` | 1201 | `4d727f39296f5085e7bc5bff536a54eb11dca18c5231ee62c622a4afe1b3c0dc` |
| `manifests/docs/soren/SOREN_RELEASE_LIFECYCLE.md` | 1892 | `f38b5b4786723ddfb649bc74e89c97c3c2f5f4b9914a53bdba19842f61c817e3` |
| `manifests/docs/soren/SOREN_SCHEMAS.md` | 3639 | `5a4720aad3c17a356be076b17a1082d85add1934e338b6a2276fa89d9ce8ca9f` |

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
