# Soren remote development

**Date:** 2026-12-23
**Scope:** Phase 2 - GitHub CLI, remote workspace and CI automation (WP16)
**Repo:** `eliosmernica15/veyra-labs` (private, Veyra Labs)

This page is the operator guide for working on Soren away from the local
PC: GitHub CLI authentication, GitHub Codespaces, the Soren CI workflows and
the pull-request flow. Everything here is CPU development. **No GPU training
happens in a Codespace or in these workflows** - training runs go through the
budget-guarded launcher described in `SOREN_REMOTE_TRAINING.md`.

## 1. GitHub CLI authentication

Install `gh` (GitHub CLI) and log in once per machine:

```bash
gh auth login            # GitHub.com -> HTTPS -> login with a browser or token
gh auth status           # shows the account and the token scopes
```

Required classic token scopes:

| Scope | Why |
| --- | --- |
| `repo` | clone/push the private repo, create and merge PRs |
| `workflow` | push changes to `.github/workflows/`, run and cancel workflows |
| `codespace` | create, SSH into and manage Codespaces |

`repo` and `workflow` are enough for ordinary branch/PR/CI work. Add
`codespace` only when you need remote workspaces:

```bash
gh auth refresh -h github.com -s codespace
```

This opens a browser flow and re-issues the token with the extra scope; the
other scopes are preserved. `gh auth status` should then list
`repo`, `workflow` and `codespace`.

No token is ever written to this repository. `gh` stores it in its own
credential store.

## 2. Codespaces (remote dev VM)

A Codespace is an ephemeral Linux development VM built from
`.devcontainer/devcontainer.json`: Python 3.12, `pip install -r requirements.txt`,
FastAPI on port 8000 and Streamlit on port 8501 forwarded, and a
`postCreateCommand` that runs `python -m pytest tests/unit/test_soren_model.py -q`.

It is a **dev VM for editing, running the app and small CPU tests** - not a GPU
training cluster and not a place for long training runs.

```bash
# Create one on the Soren feature branch
gh codespace create --repo eliosmernica15/veyra-labs --branch feature/soren-model-platform

# Inspect / connect
gh codespace list
gh codespace ssh -c <codespace-name>

# Copy files in and out (remote paths need the remote: prefix and -e)
gh codespace cp -e ./local_note.md 'remote:/workspaces/veyra-labs/local_note.md'
gh codespace cp -e 'remote:/workspaces/veyra-labs/runs/report.json' ./report.json
gh codespace cp -e -r 'remote:/workspaces/veyra-labs/checkpoints' ./checkpoints

# Ports (VS Code forwards them automatically; the CLI can list them)
gh codespace ports -c <codespace-name>

# Stop it when finished (billing stops for compute; storage still counts)
gh codespace stop -c <codespace-name>
gh codespace delete -c <codespace-name>
```

Inside the Codespace the repository is at `/workspaces/veyra-labs`.

### Cost and idle timeout caution

- Codespaces consume a monthly quota of **compute hours and storage** on the
  owner's plan; beyond the quota they are billed per hour and per GB-month.
- The default idle timeout is **30 minutes**; a disconnected browser tab is
  not the same as a stopped Codespace. Always `gh codespace stop` when done.
- Machine types are CPU only here. Do not run pretraining in a Codespace.
- The `postCreateCommand` installs the full `requirements.txt` (including
  torch), which takes a few minutes the first time. Later starts reuse the
  container.

## 3. CI workflows

| Workflow | Trigger | What it does |
| --- | --- | --- |
| `.github/workflows/soren-ci.yml` | push `feature/soren-*`, PR to `master`, manual | CPU-only Soren jobs: lint/compile, Soren unit tests, API contract, Studio UI, CPU smoke training |
| `.github/workflows/publish-images.yml` | tag `soren-*`, manual | Builds and pushes `Dockerfile.train` and `Dockerfile.serve` to GHCR, tagged by commit SHA |
| `.github/workflows/hosted-cpu-verify.yml` | push `feat/**`, PR to `master`, manual | Full hosted CPU verification (pre-existing) |
| `.github/workflows/security-regression.yml` | PR to `master`, manual | API/CLI security regressions (pre-existing) |

All actions are pinned by full commit SHA, every workflow has minimal
`permissions` (`contents: read`; the image publisher adds `packages: write`),
and the Soren jobs set `OMP_NUM_THREADS=2` / `MKL_NUM_THREADS=2` with CPU-only
torch. No workflow requests a GPU runner.

```bash
gh workflow list
gh run list --limit 10
gh run view <run-id> --log
gh run watch <run-id>
gh workflow run soren-ci.yml
```

The image workflow only needs the automatic `GITHUB_TOKEN`
(`contents: read`, `packages: write`); no personal token is stored in the
workflow.

## 4. Pull request flow with gh

```bash
git switch -c feature/my-change
# ... edit, test ...
git add -A && git commit -m "Describe the change"
git push -u origin feature/my-change
gh pr create --fill                 # title/body from the commits
gh pr checks --watch               # wait for CI
gh pr view --web                   # review in the browser
gh pr merge --squash --delete-branch
```

Keep PRs small and let the Soren CI jobs above be the gate. Do not merge with
red checks; do not push workflow changes with a token that lacks `workflow`.

## 5. Hugging Face CLI authentication

Hub access (private model/dataset repos, checkpoint buckets) uses the `hf` CLI:

```bash
hf auth login          # paste a fine-grained write token when prompted
hf auth whoami         # confirms the account
# older huggingface_hub releases: huggingface-cli login
```

For non-interactive jobs, export `HF_TOKEN` in the environment instead. The
token is read from the environment only - never hard-code it, never pass
`--token`, never commit it. Details: `docs/HF_ARTIFACT_LIFECYCLE.md` and
`docs/soren/SOREN_REMOTE_TRAINING.md`.

## 6. Current blockers (honest status)

These are environment/owner blockers, not code defects. The automation above is
written and statically validated, but the following cannot be exercised here:

| Blocker | Effect | Fix (owner action) |
| --- | --- | --- |
| GitHub Actions blocked by account billing | Workflow runs queue but jobs do not start | Resolve billing on the GitHub account |
| `gh` token lacks the `codespace` scope | Cannot create/SSH into Codespaces | `gh auth refresh -h github.com -s codespace` |
| Hugging Face not authenticated | No Hub upload/download, no HF Jobs | `hf auth login` with a fine-grained write token |
| No approved GPU budget | Training jobs refuse to run (`--execute` needs budget + CUDA) | Follow `SOREN_BUDGET_GUARDRAILS.md` |

Until these are cleared, CI changes are validated locally (YAML parsing,
secret/ref checks in `tests/unit/test_soren_workflow_configs.py`) and the
workflows are reviewed by hand.
