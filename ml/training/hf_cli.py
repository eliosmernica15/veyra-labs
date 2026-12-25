#!/usr/bin/env python3
"""Capability detection for the locally installed ``hf`` CLI.

Different ``huggingface_hub`` releases expose different ``hf`` subcommands:

* 0.36.x: ``hf repo create --repo-type <model|dataset> --private`` and no
  ``hf buckets`` subcommand.
* 2.x: ``hf repos create --type <model|dataset> --private`` plus
  ``hf buckets create`` / ``hf buckets sync``.

Capabilities are detected from ``hf --help`` through an injected command runner.
No network access, login, or token handling is performed here; captured help
text is redacted before it is stored or mentioned in an error message.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, Protocol, Sequence
import os
import re
import subprocess

HELP_COMMAND: tuple[str, ...] = ("hf", "--help")
JOBS_RUN_HELP_COMMAND: tuple[str, ...] = ("hf", "jobs", "run", "--help")
JOBS_INSPECT_HELP_COMMAND: tuple[str, ...] = ("hf", "jobs", "inspect", "--help")
JOBS_PS_HELP_COMMAND: tuple[str, ...] = ("hf", "jobs", "ps", "--help")

# Representative newer (2.x) ``hf --help`` output. Used by RecordingRunner as
# the default read-only help response so existing offline tests keep exercising
# the newer CLI syntax unless they explicitly configure older help text.
MODERN_HF_HELP = """\
usage: hf [--version] [--help] <command> [<args>]

positional arguments:
  {auth,cache,download,jobs,repo,repo-files,upload,upload-large-folder,env,version,repos,buckets}
                        hf command helpers
    auth                Manage authentication (login, logout, etc.).
    cache               Manage local cache directory.
    download            Download files from the Hub
    jobs                Run and manage Jobs on the Hub.
    repo                Manage repos on the Hub.
    repo-files          Manage files in a repo on the Hub.
    upload              Upload a file or a folder to the Hub. Recommended for
                        single-commit uploads.
    upload-large-folder
                        Upload a large folder to the Hub. Recommended for
                        resumable uploads.
    env                 Print information about the environment.
    version             Print information about the hf version.
    repos               Manage repos on the Hub (create, list, delete, etc.).
    buckets             Manage buckets on the Hub (create, sync, list, etc.).

options:
  -h, --help            show this help message and exit
"""

_SHA256_HEX = re.compile(r"[a-f0-9]{64}")
_HF_TOKEN = re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")
_TOKEN_FLAG = re.compile(r"(?i)(--token(?:=|\s+))\S+")
_TOKEN_ASSIGNMENT = re.compile(r"(?i)\b(HF_TOKEN\s*=\s*)\S+")

_BRACE_LIST = re.compile(r"\{(?P<names>[A-Za-z0-9_,\-]+)\}")
_COMMAND_ROW = re.compile(r"^\s{2,}(?P<name>[a-z][a-z0-9_-]*)\s{2,}\S")
_HF_COMMAND_REF = re.compile(r"\bhf\s+([a-z][a-z0-9_-]*)\b")


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------


def redact_text(text: str) -> str:
    """Remove token-like values from text before it is logged or returned."""
    if not text:
        return text
    redacted = _TOKEN_FLAG.sub(r"\1***", str(text))
    redacted = _TOKEN_ASSIGNMENT.sub(r"\1***", redacted)
    redacted = _HF_TOKEN.sub("***", redacted)
    environment_token = os.environ.get("HF_TOKEN", "")
    if len(environment_token) >= 8:
        redacted = redacted.replace(environment_token, "***")
    return redacted


def redact_command(command: Sequence[str]) -> list[str]:
    """Return a copy of ``command`` with token-like values redacted."""
    return [redact_text(str(part)) for part in command]


# ---------------------------------------------------------------------------
# Command runners
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


class CommandRunner(Protocol):
    def run(self, command: Sequence[str]) -> CommandResult: ...


class SubprocessRunner:
    """Run commands for real, without a shell and without touching ``HF_TOKEN``."""

    def run(self, command: Sequence[str]) -> CommandResult:
        completed = subprocess.run(
            [str(part) for part in command],
            capture_output=True,
            text=True,
            check=False,
        )
        return CommandResult(
            returncode=completed.returncode,
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
        )


@dataclass
class RecordingRunner:
    """Test double that records every command instead of executing it.

    ``stdout``/``stderr``/``returncode`` are the responses for ordinary commands.
    ``help_stdout`` is the response for the read-only ``hf --help`` capability
    probe and defaults to a newer 2.x CLI help string; pass an older help string
    there to simulate ``huggingface_hub`` 0.36.x.
    """

    returncode: int = 0
    stdout: str = ""
    stderr: str = ""
    calls: list[list[str]] = field(default_factory=list)
    help_stdout: str = MODERN_HF_HELP
    help_stderr: str = ""
    help_returncode: int = 0
    # Exact-command responses, e.g. ``{JOBS_RUN_HELP_COMMAND: CommandResult(...)}``
    # for the read-only ``hf jobs run --help`` capability probe.
    responses: dict[tuple[str, ...], CommandResult] = field(default_factory=dict)

    def run(self, command: Sequence[str]) -> CommandResult:
        parts = [str(part) for part in command]
        self.calls.append(parts)
        if tuple(parts) in self.responses:
            return self.responses[tuple(parts)]
        if tuple(parts) == HELP_COMMAND:
            return CommandResult(self.help_returncode, self.help_stdout, self.help_stderr)
        return CommandResult(self.returncode, self.stdout, self.stderr)

    @property
    def commands(self) -> list[list[str]]:
        return self.calls


# ---------------------------------------------------------------------------
# CLI capabilities
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HFCapabilities:
    """Structured result of probing ``hf --help`` / ``hf jobs run --help``.

    The jobs fields stay empty unless ``hf jobs run --help`` was parsed (see
    :func:`detect_jobs_capabilities`); ``summary()`` intentionally keeps its
    original three-field form for existing callers.
    """

    supports_repos_create: bool = False
    supports_repo_create: bool = False
    supports_buckets: bool = False
    raw_help: str = ""
    supports_jobs_run: bool = False
    supports_jobs_volumes: bool = False
    jobs_flavors: tuple[str, ...] = ()
    jobs_run_flags: tuple[str, ...] = ()
    jobs_run_help: str = ""

    def summary(self) -> str:
        return (
            f"supports_repos_create={self.supports_repos_create}, "
            f"supports_repo_create={self.supports_repo_create}, "
            f"supports_buckets={self.supports_buckets}"
        )

    def jobs_summary(self) -> str:
        flavors = ",".join(self.jobs_flavors) if self.jobs_flavors else "(unknown)"
        flags = ",".join(self.jobs_run_flags) if self.jobs_run_flags else "(unknown)"
        return (
            f"supports_jobs_run={self.supports_jobs_run}, "
            f"supports_jobs_volumes={self.supports_jobs_volumes}, "
            f"jobs_flavors={flavors}, jobs_run_flags={flags}"
        )


MODERN_CAPABILITIES = HFCapabilities(
    supports_repos_create=True,
    supports_repo_create=True,
    supports_buckets=True,
    raw_help=redact_text(MODERN_HF_HELP),
)


class HFCapabilityError(RuntimeError):
    """Raised when the installed ``hf`` CLI lacks a required command."""


_CAPABILITY_COMMANDS = {
    "repos_create": "`hf repos create --type <model|dataset>`",
    "repo_create": "`hf repo create --repo-type <model|dataset>`",
    "buckets": "`hf buckets create` / `hf buckets sync`",
    "jobs_run": "`hf jobs run`",
    "jobs_volumes": "`hf jobs run --volume`",
}

_CAPABILITY_REMEDIATION = {
    "repos_create": (
        "upgrade `huggingface_hub` to a 2.x release with `hf repos create` "
        "(`python -m pip install -U huggingface_hub`)"
    ),
    "repo_create": (
        "use a `huggingface_hub` 0.36.x CLI with `hf repo create`, or upgrade "
        "to 2.x for `hf repos create`"
    ),
    "buckets": (
        "upgrade the `huggingface_hub` CLI to a version with `hf buckets` "
        "(e.g. 2.x: `python -m pip install -U huggingface_hub`) before bucket sync"
    ),
    "jobs_run": (
        "install or upgrade `huggingface_hub` to a release with `hf jobs run` "
        "(0.36.2 has it: `python -m pip install -U huggingface_hub`)"
    ),
    "jobs_volumes": (
        "the installed `hf jobs run` has no --volume/--volumes flag (huggingface_hub "
        "0.36.2): fetch dataset/checkpoint data from Hub repos inside the job "
        "image/entrypoint instead, or upgrade `huggingface_hub` to a release whose "
        "`hf jobs run --help` lists a volume flag (`python -m pip install -U huggingface_hub`)"
    ),
}


def _listed_commands(help_text: str) -> set[str]:
    """Extract top-level ``hf`` command names from a help string."""
    commands: set[str] = set()
    for match in _BRACE_LIST.finditer(help_text):
        commands.update(part.strip() for part in match.group("names").split(","))
    for line in help_text.splitlines():
        row_match = _COMMAND_ROW.match(line)
        if row_match:
            commands.add(row_match.group("name"))
    for match in _HF_COMMAND_REF.finditer(help_text):
        commands.add(match.group(1))
    return commands


def detect_capabilities(runner: CommandRunner) -> HFCapabilities:
    """Probe ``hf --help`` via ``runner`` and report the available commands.

    The probe is read-only; no sync, creation, or authentication command is run.
    """
    result = runner.run(HELP_COMMAND)
    combined = "\n".join(part for part in (result.stdout, result.stderr) if part)
    raw_help = redact_text(combined)
    if result.returncode != 0 or not raw_help.strip():
        return HFCapabilities(raw_help=raw_help)
    commands = _listed_commands(raw_help)
    return HFCapabilities(
        supports_repos_create="repos" in commands,
        supports_repo_create="repo" in commands,
        supports_buckets="buckets" in commands,
        raw_help=raw_help,
    )


_FLAVOR_LIST = re.compile(r"Possible values:\s*(?P<flavors>[^.]+)\.")
_FLAG_NAME = re.compile(r"--[a-z][a-z0-9-]*")


def parse_jobs_run_help(help_text: str) -> HFCapabilities:
    """Parse ``hf jobs run --help`` text into jobs capability fields (pure, no runner).

    Flavors come from the ``Possible values: ...`` list (help wraps across lines,
    so whitespace is flattened first); flags are every ``--long-flag`` token in
    the text. Volume support is reported only when a ``--volume``/``--volumes``
    flag is actually listed - huggingface_hub 0.36.2 lists neither.
    """
    raw_help = redact_text(help_text or "")
    flat = " ".join(raw_help.split())
    flavors: tuple[str, ...] = ()
    match = _FLAVOR_LIST.search(flat)
    if match:
        flavors = tuple(
            part.strip().strip("`")
            for part in match.group("flavors").split(",")
            if part.strip()
        )
    flags = tuple(sorted(set(_FLAG_NAME.findall(raw_help))))
    return HFCapabilities(
        supports_jobs_run="--flavor" in flags,
        supports_jobs_volumes="--volume" in flags or "--volumes" in flags,
        jobs_flavors=flavors,
        jobs_run_flags=flags,
        jobs_run_help=raw_help,
    )


def detect_jobs_capabilities(
    runner: CommandRunner,
    base: HFCapabilities | None = None,
) -> HFCapabilities:
    """Probe ``hf jobs run --help`` via ``runner`` (read-only) and merge jobs fields.

    No job is submitted and no token is handled; captured help is redacted.
    When ``base`` is given (e.g. from :func:`detect_capabilities`) its
    repos/buckets fields are preserved.
    """
    result = runner.run(JOBS_RUN_HELP_COMMAND)
    combined = "\n".join(part for part in (result.stdout, result.stderr) if part)
    if result.returncode != 0 or not combined.strip():
        parsed = HFCapabilities(jobs_run_help=redact_text(combined))
    else:
        parsed = parse_jobs_run_help(combined)
    if base is None:
        return parsed
    return replace(
        base,
        supports_jobs_run=parsed.supports_jobs_run,
        supports_jobs_volumes=parsed.supports_jobs_volumes,
        jobs_flavors=parsed.jobs_flavors,
        jobs_run_flags=parsed.jobs_run_flags,
        jobs_run_help=parsed.jobs_run_help,
    )


def require_capabilities(
    caps: HFCapabilities,
    needed: Iterable[str],
) -> HFCapabilities:
    """Raise an actionable ``HFCapabilityError`` if ``caps`` lacks ``needed``.

    ``needed`` contains capability names such as ``"buckets"``,
    ``"repos_create"``, or ``"repo_create"``. The error names the missing
    commands, the required CLI version, and the detected capabilities; it never
    includes raw help text or token-like values.
    """
    required = list(needed)
    unknown = [name for name in required if name not in _CAPABILITY_COMMANDS]
    if unknown:
        raise ValueError(f"Unknown hf capability: {', '.join(unknown)}")

    missing = [name for name in required if not getattr(caps, f"supports_{name}")]
    if not missing:
        return caps

    commands = ", ".join(_CAPABILITY_COMMANDS[name] for name in missing)
    remediation = "; ".join(dict.fromkeys(_CAPABILITY_REMEDIATION[name] for name in missing))
    jobs_note = f"; jobs: {caps.jobs_summary()}" if caps.jobs_run_flags else ""
    raise HFCapabilityError(
        f"Installed `hf` CLI is missing required command(s): {commands}. "
        f"Detected from `hf --help`: {caps.summary()}{jobs_note}. "
        f"To fix: {remediation}. "
        "Re-run `hf --help` after upgrading to confirm the available commands."
    )
