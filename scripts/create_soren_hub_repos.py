#!/usr/bin/env python3
"""Create the private Hugging Face repositories and buckets used by Soren.

Dry-run by default: nothing is executed and no authentication is required until
``--execute`` is passed. Authentication is checked with ``hf auth whoami``
first; ``HF_TOKEN`` is read from the environment by the CLI and is never
accepted as an argument, printed, or persisted.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import re
import sys

from ml.training.checkpoint_hub import (
    CommandResult,
    CommandRunner,
    SubprocessRunner,
    redact_command,
    redact_text,
)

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


def build_commands(namespace: str) -> list[list[str]]:
    """Return the repo and bucket creation commands for ``namespace``."""
    owner = _validate_namespace(namespace)
    return [
        ["hf", "repos", "create", f"{owner}/{MODEL_REPO}", "--type", "model", "--private"],
        ["hf", "repos", "create", f"{owner}/{DATASET_REPO}", "--type", "dataset", "--private"],
        ["hf", "buckets", "create", f"{owner}/{TRAINING_BUCKET}"],
        ["hf", "buckets", "create", f"{owner}/{BACKUP_BUCKET}"],
    ]


def format_command(command: Sequence[str]) -> str:
    """Render a command for display with token-like values redacted."""
    return " ".join(redact_command(command))


def run_hub_setup(
    namespace: str,
    *,
    execute: bool,
    runner: CommandRunner,
    out: Callable[[str], None] = print,
) -> dict:
    """Plan (and with ``execute``, run) the hub setup commands.

    Dry runs print the full plan, including the authentication check, but do
    not touch the runner. Execute mode authenticates first and stops on the
    first failure.
    """
    commands = build_commands(namespace)

    if not execute:
        out("[dry-run] No commands were executed.")
        for command in [_WHOAMI, *commands]:
            out(f"[dry-run] {format_command(command)}")
        out("[dry-run] Re-run with --execute to create the repositories and buckets.")
        return {"executed": False, "commands": [_WHOAMI, *commands], "results": []}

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
    return {"executed": True, "commands": [_WHOAMI, *commands], "results": results}


def main(argv: Sequence[str] | None = None, *, runner: CommandRunner | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", required=True, help="Hugging Face user or organization name")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually run the commands (default: print the plan only)",
    )
    args = parser.parse_args(argv)

    try:
        run_hub_setup(
            args.namespace,
            execute=args.execute,
            runner=runner if runner is not None else SubprocessRunner(),
        )
    except HubSetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
