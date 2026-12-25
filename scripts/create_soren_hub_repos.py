#!/usr/bin/env python3
"""Create the private Hugging Face repositories and buckets used by Soren.

Dry-run by default: nothing mutating is executed and no authentication is
required until ``--execute`` is passed. The installed ``hf`` CLI is probed with
``hf --help`` first so repository creation uses the supported syntax
(``hf repo create --repo-type`` on ``huggingface_hub`` 0.36.x,
``hf repos create --type`` on 2.x) and bucket creation is only attempted when
``hf buckets`` exists. Authentication is checked with ``hf auth whoami`` first;
``HF_TOKEN`` is read from the environment by the CLI and is never accepted as
an argument, printed, or persisted.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import re
import sys

from ml.training.hf_cli import (
    HFCapabilities,
    HFCapabilityError,
    MODERN_CAPABILITIES,
    SubprocessRunner,
    detect_capabilities,
    redact_command,
    redact_text,
    require_capabilities,
)
from ml.training.checkpoint_hub import CommandResult, CommandRunner

MODEL_REPO = "soren-models"
DATASET_REPO = "soren-datasets"
TRAINING_BUCKET = "soren-training"
BACKUP_BUCKET = "soren-backups"

_NAMESPACE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_WHOAMI = ["hf", "auth", "whoami"]


class HubSetupError(RuntimeError):
    """Base error for Hugging Face hub setup."""


class HubAuthError(HubSetupError):
    """Raised when the Hugging Face CLI is not authenticated."""


class HubCommandError(HubSetupError):
    """Raised when one of the setup commands fails."""


def _validate_namespace(namespace: str) -> str:
    value = (namespace or "").strip()
    if not _NAMESPACE.fullmatch(value):
        raise ValueError(
            "Namespace must be a Hugging Face user or organization name "
            "(letters, digits, '.', '_' or '-', without a slash): "
            f"{namespace!r}"
        )
    return value


def _repo_create_command(
    owner: str,
    repo_name: str,
    repo_type: str,
    capabilities: HFCapabilities,
) -> list[str]:
    """Build the repo creation command using the syntax the CLI supports."""
    target = f"{owner}/{repo_name}"
    if capabilities.supports_repos_create:
        return ["hf", "repos", "create", target, "--type", repo_type, "--private"]
    return ["hf", "repo", "create", target, "--repo-type", repo_type, "--private"]


def build_commands(
    namespace: str,
    *,
    capabilities: HFCapabilities | None = None,
    repos_only: bool = False,
) -> list[list[str]]:
    """Return the repo and bucket creation commands for ``namespace``.

    When ``capabilities`` is omitted the newer 2.x syntax is assumed for offline
    planning. Bucket commands are only emitted for a CLI with ``hf buckets``.
    """
    owner = _validate_namespace(namespace)
    caps = capabilities or MODERN_CAPABILITIES
    require_capabilities(
        caps,
        ("repos_create",) if caps.supports_repos_create else ("repo_create",),
    )
    commands = [
        _repo_create_command(owner, MODEL_REPO, "model", caps),
        _repo_create_command(owner, DATASET_REPO, "dataset", caps),
    ]
    if not repos_only and caps.supports_buckets:
        commands.extend(
            [
                ["hf", "buckets", "create", f"{owner}/{TRAINING_BUCKET}"],
                ["hf", "buckets", "create", f"{owner}/{BACKUP_BUCKET}"],
            ]
        )
    return commands


def format_command(command: Sequence[str]) -> str:
    """Render a command for display with token-like values redacted."""
    return " ".join(redact_command(command))


def run_hub_setup(
    namespace: str,
    *,
    execute: bool,
    runner: CommandRunner,
    out: Callable[[str], None] = print,
    repos_only: bool = False,
) -> dict:
    """Plan (and with ``execute``, run) the hub setup commands.

    Capability detection uses a read-only ``hf --help`` probe through
    ``runner``. Dry runs print the detected capabilities and the full plan,
    including the authentication check, but do not run any mutating command.
    Execute mode authenticates first and stops on the first failure. On a CLI
    without ``hf buckets``, bucket creation is refused with an actionable
    upgrade error instead of emitting broken bucket commands; pass
    ``repos_only=True`` to create only the model/dataset repositories.
    """
    capabilities = detect_capabilities(runner)
    out(f"[hf-cli] detected capabilities from `hf --help`: {capabilities.summary()}")
    require_capabilities(
        capabilities,
        ("repos_create",) if capabilities.supports_repos_create else ("repo_create",),
    )
    syntax = "hf repos create --type" if capabilities.supports_repos_create else "hf repo create --repo-type"
    out(f"[hf-cli] repository syntax: {syntax}")

    commands = build_commands(
        namespace,
        capabilities=capabilities,
        repos_only=repos_only,
    )
    bucket_needed = not repos_only

    if not execute:
        out("[dry-run] No mutating commands were executed (only `hf --help` capability detection).")
        for command in [_WHOAMI, *commands]:
            out(f"[dry-run] {format_command(command)}")
        if bucket_needed:
            require_capabilities(capabilities, ("buckets",))
        else:
            out("[dry-run] --repos-only: bucket creation was skipped.")
        out("[dry-run] Re-run with --execute to create the repositories and buckets.")
        return {
            "executed": False,
            "commands": [_WHOAMI, *commands],
            "results": [],
            "capabilities": capabilities.summary(),
        }

    whoami = runner.run(_WHOAMI)
    if whoami.returncode != 0:
        detail = redact_text(whoami.stderr or whoami.stdout).strip()
        message = (
            "Not logged in to Hugging Face. Run `hf auth login` "
            "(or export HF_TOKEN) and retry; no repositories were created."
        )
        if detail:
            message = f"{message} Detail: {detail}"
        raise HubAuthError(message)

    results: list[dict] = []
    for command in commands:
        completed: CommandResult = runner.run(command)
        entry = {
            "command": redact_command(command),
            "returncode": completed.returncode,
            "stdout": redact_text(completed.stdout),
            "stderr": redact_text(completed.stderr),
        }
        results.append(entry)
        if completed.returncode != 0:
            detail = entry["stderr"].strip() or entry["stdout"].strip() or "no output"
            raise HubCommandError(
                f"Command failed with exit code {completed.returncode}: "
                f"{format_command(command)}: {detail}"
            )

    if bucket_needed:
        require_capabilities(capabilities, ("buckets",))
    return {
        "executed": True,
        "commands": [_WHOAMI, *commands],
        "results": results,
        "capabilities": capabilities.summary(),
    }


def main(argv: Sequence[str] | None = None, *, runner: CommandRunner | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", required=True, help="Hugging Face user or organization name")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually run the commands (default: print the plan only)",
    )
    parser.add_argument(
        "--repos-only",
        action="store_true",
        help="Create only the model/dataset repos (skip buckets; useful on huggingface_hub 0.36.x)",
    )
    args = parser.parse_args(argv)

    try:
        run_hub_setup(
            args.namespace,
            execute=args.execute,
            runner=runner if runner is not None else SubprocessRunner(),
            repos_only=args.repos_only,
        )
    except HFCapabilityError as exc:
        hint = "" if args.repos_only else " For repos-only setup on this CLI, pass --repos-only."
        print(f"error: {exc}{hint}", file=sys.stderr)
        return 2
    except HubSetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
