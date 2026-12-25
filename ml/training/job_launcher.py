#!/usr/bin/env python3
"""Remote training job orchestration for Soren over the Hugging Face Jobs CLI.

This module is the enforcement point for the Soren budget guardrails
(``docs/soren/SOREN_BUDGET_GUARDRAILS.md``): a job is only submitted when the
owner-approved cap in ``configs/remote/soren_budget.yaml`` is positive and the
estimated cost fits both the per-job cap and the approved cap.

Design rules:

- Every provider command is an argument list, never a shell string.
- ``HF_TOKEN`` is never placed on a command line: the ``hf`` CLI reads it from
  the environment itself. Commands and captured output are redacted before
  they are returned or logged.
- A job record's ``status`` comes from provider-reported state only. An
  unrecognized provider status is an error, never an assumed ``running`` job,
  and ``completed`` is only accepted once the caller has verified artifacts.
- Resume is only allowed from a checkpoint directory that passes
  ``ml.training.checkpoint_hub.verify_checkpoint``.

Nothing in this module performs network access by itself; the provider is
driven through an injectable command runner, which is a recording test double
in the test suite.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Mapping, Protocol, Sequence

from ml.training.checkpoint_hub import (
    CommandResult,
    CommandRunner,
    redact_command,
    redact_text,
    verify_checkpoint,
)
from ml.training.hf_cli import (
    HFCapabilities,
    detect_jobs_capabilities,
    parse_jobs_run_help,
)

DEFAULT_BUDGET_PATH = Path("configs/remote/soren_budget.yaml")
DEFAULT_JOB_CONFIG_PATH = Path("configs/remote/soren_hf_job.yaml")

PROVIDER_HF_JOBS = "huggingface_jobs"
SUPPORTED_PROVIDERS = (PROVIDER_HF_JOBS,)

RECORD_STATUSES = ("submitted", "running", "completed", "failed", "cancelled")

#: Provider status (uppercased, ``-``/spaces normalised to ``_``) -> record status.
#: Anything not listed here is an error: the launcher never guesses, and in
#: particular never turns an unknown state into ``running``.
PROVIDER_STATUS_MAP: dict[str, str] = {
    "PENDING": "submitted",
    "QUEUED": "submitted",
    "SCHEDULING": "submitted",
    "SUBMITTED": "submitted",
    "STARTING": "submitted",
    "RUNNING": "running",
    "COMPLETED": "completed",
    "SUCCEEDED": "completed",
    "FAILED": "failed",
    "ERROR": "failed",
    "TIMEOUT": "failed",
    "CANCELED": "cancelled",
    "CANCELLED": "cancelled",
}

#: Record statuses a job may be retried or resumed from.
RETRYABLE_STATUSES = frozenset({"failed", "cancelled"})

REQUIRED_RECORD_FIELDS = (
    "job_id",
    "provider",
    "hardware",
    "image",
    "source_commit",
    "config_sha256",
    "dataset_manifest_sha256",
    "checkpoint_prefix",
    "budget",
    "resume_from",
    "status",
    "created_utc",
)

_SHA256_HEX = re.compile(r"[a-f0-9]{64}")
_SOURCE_COMMIT = re.compile(r"[0-9a-f]{7,64}")
_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_IMAGE_DIGEST = re.compile(r"\S+@sha256:([0-9a-f]{64})")
_TOKEN_LIKE = re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")
_TOKEN_ASSIGNMENT = re.compile(r"(?i)\bHF_TOKEN\s*=")
_PLACEHOLDER_DIGEST = "0" * 64


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class JobLauncherError(RuntimeError):
    """Base error for remote job orchestration."""


class BudgetExceededError(JobLauncherError):
    """Raised when a job would exceed the approved or per-job budget cap."""


class ProviderError(JobLauncherError):
    """Raised when the ``hf`` CLI fails or returns unparseable output."""


class RecordValidationError(JobLauncherError):
    """Raised when a job record does not match the schema contract."""


class ResumeNotAllowedError(JobLauncherError):
    """Raised when a resume is attempted without a verified checkpoint."""


class CapabilityRefusalError(JobLauncherError):
    """Raised when the installed ``hf`` CLI cannot express a requested job plan."""


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def utc_now() -> str:
    """Return the current UTC time as ``YYYY-MM-DDTHH:MM:SSZ``."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(path: str | Path) -> str:
    """Return the lowercase hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(payload: object) -> str:
    """Hash a JSON-compatible payload canonically (sorted keys, no whitespace)."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def join_hf_uri(prefix: str, *parts: str) -> str:
    """Join parts onto an ``hf://`` prefix without duplicate slashes."""
    base = str(prefix).rstrip("/")
    for part in parts:
        cleaned = str(part).strip("/")
        if cleaned:
            base = f"{base}/{cleaned}"
    return base


def estimate_job_cost_usd(hourly_rate_usd: float, hours: float) -> float:
    """Estimate a job cost from an hourly rate and a duration in hours."""
    rate = _as_usd(hourly_rate_usd, "hourly_rate_usd")
    hours_value = _as_number(hours, "hours")
    if hours_value < 0:
        raise JobLauncherError("hours must be non-negative")
    return round(rate * hours_value, 2)


# ---------------------------------------------------------------------------
# YAML loading (PyYAML when available, flat-YAML fallback otherwise)
# ---------------------------------------------------------------------------


def _strip_yaml_comment(line: str) -> str:
    quote: str | None = None
    for index, char in enumerate(line):
        if quote is not None:
            if char == quote:
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif char == "#" and (index == 0 or line[index - 1].isspace()):
            return line[:index]
    return line


def _parse_yaml_scalar(raw: str) -> object:
    value = raw.strip()
    if not value:
        return None
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    lowered = value.lower()
    if lowered in ("null", "~"):
        return None
    if lowered in ("true", "yes"):
        return True
    if lowered in ("false", "no"):
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def _parse_flat_yaml(text: str) -> dict[str, object]:
    """Parse the flat ``key: scalar`` YAML used by the Soren config files."""
    data: dict[str, object] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = _strip_yaml_comment(line).rstrip()
        if not stripped.strip():
            continue
        if line[:1].isspace():
            raise JobLauncherError(
                "The minimal YAML parser (PyYAML is not installed) only supports flat "
                f"key: value mappings; nested content on line {number} is not supported."
            )
        key, separator, raw = stripped.partition(":")
        key = key.strip()
        if not separator or not key:
            raise JobLauncherError(f"Invalid YAML on line {number}: expected 'key: value'")
        if key in data:
            raise JobLauncherError(f"Duplicate YAML key {key!r} on line {number}")
        data[key] = _parse_yaml_scalar(raw)
    return data


def load_yaml_mapping(path: str | Path) -> dict[str, object]:
    """Load a YAML mapping, using PyYAML when installed and a flat parser otherwise."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Configuration file not found: {source}")
    text = source.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
    except ImportError:
        data: object = _parse_flat_yaml(text)
    else:
        data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise JobLauncherError(f"{source} must contain a YAML mapping at the top level")
    return data


# ---------------------------------------------------------------------------
# Budget guard
# ---------------------------------------------------------------------------


def _as_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise JobLauncherError(f"{field_name} must be a number")
    try:
        number = float(value) if isinstance(value, (int, float)) else float(str(value))
    except (TypeError, ValueError) as exc:
        raise JobLauncherError(f"{field_name} must be a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise JobLauncherError(f"{field_name} must be finite, got {value!r}")
    return number


def _as_usd(value: object, field_name: str) -> float:
    number = _as_number(value, field_name)
    if number < 0:
        raise JobLauncherError(f"{field_name} must be non-negative, got {number}")
    return number


@dataclass(frozen=True)
class BudgetPolicy:
    """Owner-approved remote compute budget."""

    approved_cap_usd: float = 0.0
    per_job_cap_usd: float = 0.0
    currency: str = "USD"
    approval_ref: str = ""
    source: str = ""

    @property
    def approved(self) -> bool:
        return self.approved_cap_usd > 0 and self.per_job_cap_usd > 0


def load_budget(path: str | Path = DEFAULT_BUDGET_PATH) -> BudgetPolicy:
    """Read the budget policy. A missing cap means zero (no approval)."""
    data = load_yaml_mapping(path)
    return BudgetPolicy(
        approved_cap_usd=_as_usd(data.get("approved_cap_usd", 0), "approved_cap_usd"),
        per_job_cap_usd=_as_usd(data.get("per_job_cap_usd", 0), "per_job_cap_usd"),
        currency=str(data.get("currency") or "USD"),
        approval_ref=str(data.get("approval_ref") or ""),
        source=str(path),
    )


def budget_report(policy: BudgetPolicy, estimated_cost_usd: float) -> dict[str, object]:
    """Return a structured budget check; ``ok`` is false when submission is refused."""
    estimate = _as_usd(estimated_cost_usd, "estimated_cost_usd")
    problems: list[str] = []
    if policy.approved_cap_usd <= 0:
        problems.append(
            "No remote compute budget is approved (approved_cap_usd is 0 or missing in "
            f"{policy.source or DEFAULT_BUDGET_PATH}). The owner must approve a cap and set it "
            "in configs/remote/soren_budget.yaml before any paid job can be submitted; see "
            "docs/soren/SOREN_BUDGET_GUARDRAILS.md."
        )
    if policy.per_job_cap_usd <= 0:
        problems.append(
            "No per-job cap is approved (per_job_cap_usd is 0 or missing in "
            f"{policy.source or DEFAULT_BUDGET_PATH}). Set a per-job cap after owner approval."
        )
    if policy.per_job_cap_usd > 0 and estimate > policy.per_job_cap_usd:
        problems.append(
            f"Estimated job cost ${estimate:,.2f} exceeds per_job_cap_usd "
            f"${policy.per_job_cap_usd:,.2f}. Reduce the job (fewer steps/hours or smaller "
            "hardware) or request a higher cap from the owner."
        )
    if policy.approved_cap_usd > 0 and estimate > policy.approved_cap_usd:
        problems.append(
            f"Estimated job cost ${estimate:,.2f} exceeds the approved cap "
            f"${policy.approved_cap_usd:,.2f}. Request more budget before submitting."
        )
    return {
        "ok": not problems,
        "problems": problems,
        "reason": " ".join(problems),
        "currency": policy.currency,
        "approved_cap_usd": policy.approved_cap_usd,
        "per_job_cap_usd": policy.per_job_cap_usd,
        "estimated_cost_usd": estimate,
        "approval_ref": policy.approval_ref,
    }


def require_budget(policy: BudgetPolicy, estimated_cost_usd: float) -> dict[str, object]:
    """Return the budget report or raise :class:`BudgetExceededError`."""
    report = budget_report(policy, estimated_cost_usd)
    if not report["ok"]:
        raise BudgetExceededError(str(report["reason"]))
    return report


# ---------------------------------------------------------------------------
# Token safety
# ---------------------------------------------------------------------------


def assert_token_safe(command: Sequence[str]) -> None:
    """Refuse any command that would carry a Hugging Face token on its argv."""
    environment_token = os.environ.get("HF_TOKEN", "")
    for part in command:
        text = str(part)
        if len(environment_token) >= 8 and environment_token in text:
            raise JobLauncherError(
                "Refusing to build a command containing HF_TOKEN. The hf CLI reads the "
                "token from the environment; never pass it on the command line."
            )
        if _TOKEN_LIKE.search(text) or _TOKEN_ASSIGNMENT.search(text):
            raise JobLauncherError(
                "Refusing to build a command containing a token-like value. "
                "The hf CLI reads HF_TOKEN from the environment."
            )
        if text == "--token" or text.startswith("--token="):
            raise JobLauncherError(
                "Refusing to pass --token on the command line. The hf CLI reads HF_TOKEN "
                "from the environment."
            )


# ---------------------------------------------------------------------------
# Hugging Face Jobs commands (argument lists only)
#
# Exact 0.36.2 syntax (captured from the installed CLI; see
# HF_JOBS_RUN_HELP_0362 below): ``hf jobs run [-e ENV] [-s SECRETS]
# [--env-file] [--secrets-file] [--flavor] [--timeout] [-d] [--namespace]
# [--token] image ...command``; ``inspect`` takes job-id positionals and
# prints JSON (no --format flag); ``ps`` has ``-a/--all``, ``-f/--filter``
# and a template ``--format`` (not JSON); ``logs``/``cancel`` take one job id.
# There is NO --name, --volume/--volumes or ``stats`` subcommand in 0.36.2.
# ---------------------------------------------------------------------------

#: Flavors listed by huggingface_hub 0.36.2 ``hf jobs run --help``.
KNOWN_HF_JOB_FLAVORS: tuple[str, ...] = (
    "cpu-basic", "cpu-upgrade", "cpu-xl", "t4-small", "t4-medium",
    "l4x1", "l4x4", "l40sx1", "l40sx4", "l40sx8",
    "a10g-small", "a10g-large", "a10g-largex2", "a10g-largex4",
    "a100-large", "h100", "h100x8",
)

#: Verbatim ``hf jobs run --help`` from the installed huggingface_hub 0.36.2.
HF_JOBS_RUN_HELP_0362 = """\
usage: hf <command> [<args>] jobs run [-h] [-e ENV] [-s SECRETS]
                                      [--env-file ENV_FILE]
                                      [--secrets-file SECRETS_FILE]
                                      [--flavor FLAVOR] [--timeout TIMEOUT]
                                      [-d] [--namespace NAMESPACE]
                                      [--token TOKEN]
                                      image ...

positional arguments:
  image                 The Docker image to use.
  command               The command to run.

options:
  -h, --help            show this help message and exit
  -e ENV, --env ENV     Set environment variables. E.g. --env ENV=value
  -s SECRETS, --secrets SECRETS
                        Set secret environment variables. E.g. --secrets
                        SECRET=value or `--secrets HF_TOKEN` to pass your
                        Hugging Face token.
  --env-file ENV_FILE   Read in a file of environment variables.
  --secrets-file SECRETS_FILE
                        Read in a file of secret environment variables.
  --flavor FLAVOR       Flavor for the hardware, as in HF Spaces. Defaults to
                        `cpu-basic`. Possible values: cpu-basic, cpu-upgrade,
                        cpu-xl, t4-small, t4-medium, l4x1, l4x4, l40sx1,
                        l40sx4, l40sx8, a10g-small, a10g-large, a10g-largex2,
                        a10g-largex4, a100-large, h100, h100x8.
  --timeout TIMEOUT     Max duration: int/float with s (seconds, default), m
                        (minutes), h (hours) or d (days).
  -d, --detach          Run the Job in the background and print the Job ID.
  --namespace NAMESPACE
                        The namespace where the Job will be created. Defaults
                        to the current user's namespace.
  --token TOKEN         A User Access Token generated from
                        https://huggingface.co/settings/tokens
"""

#: Honest limitation of the installed 0.36.2 CLI, reused in errors and preflight.
VOLUME_LIMITATION_0362 = (
    "huggingface_hub 0.36.2 `hf jobs run` has no --volume/--volumes flag and cannot "
    "mount datasets or checkpoints into a job. Data must be fetched from Hub repos "
    "inside the job image/entrypoint (e.g. the entrypoint downloads the dataset repo "
    "and any resume checkpoint from the Hub), or upgrade huggingface_hub to a release "
    "whose `hf jobs run --help` lists a volume flag."
)

_TIMEOUT_VALUE = re.compile(r"^(?P<amount>\d+(?:\.\d+)?|\.\d+)(?P<unit>[smhd])?$")
_SECRET_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PS_FILTER = re.compile(r"^[A-Za-z][A-Za-z0-9_]*=\S+$")


def capabilities_for_0362() -> HFCapabilities:
    """Capabilities parsed from the canned installed-0.36.2 ``jobs run`` help."""
    return parse_jobs_run_help(HF_JOBS_RUN_HELP_0362)


def _allowed_flavors(capabilities: HFCapabilities | None) -> tuple[str, ...]:
    if capabilities is not None and capabilities.jobs_flavors:
        return capabilities.jobs_flavors
    return KNOWN_HF_JOB_FLAVORS


def validate_flavor(flavor: str, capabilities: HFCapabilities | None = None) -> str:
    """Return ``flavor`` if it is in the known 0.36.2 flavor list, else raise."""
    value = str(flavor or "").strip()
    allowed = _allowed_flavors(capabilities)
    if value not in allowed:
        raise JobLauncherError(
            f"Unknown HF Jobs flavor {flavor!r}. Known flavors (huggingface_hub "
            f"0.36.2 `hf jobs run --help`): {', '.join(allowed)}."
        )
    return value


def validate_timeout(timeout: object) -> str:
    """Validate a ``--timeout`` value: number with optional ``s``/``m``/``h``/``d``.

    Bare numbers mean seconds. Returns the trimmed string form.
    """
    if isinstance(timeout, (int, float)) and not isinstance(timeout, bool):
        text = str(int(timeout)) if float(timeout).is_integer() else str(timeout)
    else:
        text = str(timeout or "").strip()
    match = _TIMEOUT_VALUE.fullmatch(text)
    if match is None or float(match.group("amount")) <= 0:
        raise JobLauncherError(
            f"Invalid --timeout {timeout!r}: expected an int/float with s (default), "
            "m, h or d suffix, e.g. '3600', '30m', '4h'; got a non-positive or "
            "unrecognized value."
        )
    return text


def validate_secret_names(secrets: Sequence[str]) -> tuple[str, ...]:
    """Validate secret *names* only; a ``NAME=value`` spec would leak the value."""
    names: list[str] = []
    for secret in secrets or ():
        name = str(secret).strip()
        if "=" in name or not _SECRET_NAME.fullmatch(name):
            raise JobLauncherError(
                f"Invalid secret {secret!r}: pass a secret NAME only, as in "
                "`hf jobs run --secrets HF_TOKEN`; never pass a value on the "
                "command line (the CLI resolves the value from the environment)."
            )
        names.append(name)
    return tuple(names)


def _namespace_flags(namespace: str | None) -> list[str]:
    if namespace is None or str(namespace).strip() == "":
        return []
    value = str(namespace).strip()
    if not _JOB_ID.fullmatch(value):
        raise JobLauncherError(
            "Invalid namespace: expected letters, digits, '.', '_' or '-' "
            f"(no spaces or shell metacharacters), got {namespace!r}"
        )
    return ["--namespace", value]


@dataclass(frozen=True)
class HardwareSpec:
    """Requested compute hardware for a job."""

    flavor: str
    gpu_count: int = 1
    region: str = ""

    def to_dict(self) -> dict[str, object]:
        return {"flavor": self.flavor, "gpu_count": self.gpu_count, "region": self.region}


def _validate_job_id(job_id: str) -> str:
    value = str(job_id).strip()
    if not _JOB_ID.fullmatch(value):
        raise JobLauncherError(
            "Invalid job id: expected letters, digits, '.', '_' or '-' "
            f"(no spaces or shell metacharacters), got {job_id!r}"
        )
    return value


@dataclass
class JobRequest:
    """Everything needed to plan or submit one remote training job."""

    command: Sequence[str]
    image: str
    source_commit: str
    config_sha256: str
    dataset_manifest_sha256: str
    checkpoint_prefix: str
    estimated_cost_usd: float = 0.0
    hardware: HardwareSpec = field(default_factory=lambda: HardwareSpec(flavor="a100-large"))
    resume_from: str | None = None
    # Local record metadata only: 0.36.2 `hf jobs run` has no --name flag.
    job_name: str = "soren-125m-pretrain"
    timeout: str | None = None
    # Secret NAMES passed as `--secrets <NAME>` (never values); HF_TOKEN is
    # resolved by the CLI from the environment of the submitting machine.
    secrets: Sequence[str] = ("HF_TOKEN",)
    # Non-secret `--env NAME=value` entries (values must never be token-like).
    env: Sequence[str] = ()
    # Volume specs; refused by the builder unless the CLI lists a volume flag.
    volumes: Sequence[str] = ()
    namespace: str | None = None
    detach: bool = True

    def validate(self, capabilities: HFCapabilities | None = None) -> None:
        problems: list[str] = []
        if not self.command:
            problems.append("command must contain at least one argument")
        if not isinstance(self.image, str) or not self.image.strip():
            problems.append("image must be a non-empty string")
        if not _SOURCE_COMMIT.fullmatch(str(self.source_commit)):
            problems.append("source_commit must be a lowercase hex git commit sha")
        for name, value in (
            ("config_sha256", self.config_sha256),
            ("dataset_manifest_sha256", self.dataset_manifest_sha256),
        ):
            if not isinstance(value, str) or not _SHA256_HEX.fullmatch(value):
                problems.append(f"{name} must be a lowercase hex SHA-256")
        if not isinstance(self.checkpoint_prefix, str) or not self.checkpoint_prefix.startswith("hf://"):
            problems.append("checkpoint_prefix must be a Hugging Face URI such as hf://buckets/<ns>/<bucket>")
        if not self.hardware.flavor:
            problems.append("hardware.flavor must be non-empty")
        elif str(self.hardware.flavor) not in _allowed_flavors(capabilities):
            problems.append(
                "hardware.flavor must be a known HF Jobs flavor for the detected "
                f"CLI ({', '.join(_allowed_flavors(capabilities))}), "
                f"got {self.hardware.flavor!r}"
            )
        if not isinstance(self.hardware.gpu_count, int) or isinstance(self.hardware.gpu_count, bool) or self.hardware.gpu_count < 1:
            problems.append("hardware.gpu_count must be a positive integer")
        _as_usd(self.estimated_cost_usd, "estimated_cost_usd")
        if self.resume_from is not None and not str(self.resume_from).strip():
            problems.append("resume_from must be null or a non-empty checkpoint URI")
        if self.timeout is not None:
            try:
                validate_timeout(self.timeout)
            except JobLauncherError as exc:
                problems.append(str(exc))
        try:
            validate_secret_names(self.secrets)
        except JobLauncherError as exc:
            problems.append(str(exc))
        for entry in self.env or ():
            if not isinstance(entry, str) or "=" not in entry or not entry.split("=", 1)[0].strip():
                problems.append(f"env entries must be 'NAME=value' strings, got {entry!r}")
        for volume in self.volumes or ():
            if not isinstance(volume, str) or not volume.strip():
                problems.append("volumes entries must be non-empty strings")
        if self.namespace is not None and str(self.namespace).strip() and not _JOB_ID.fullmatch(str(self.namespace).strip()):
            problems.append(f"namespace is invalid: {self.namespace!r}")
        if problems:
            raise JobLauncherError("Invalid job request: " + "; ".join(problems))

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["command"] = [str(part) for part in self.command]
        return payload


def build_job_run_command(
    request: JobRequest,
    capabilities: HFCapabilities | None = None,
) -> list[str]:
    """Build ``hf jobs run`` as an argument list, in installed-0.36.2 syntax.

    Exact form: ``hf jobs run [--detach] [--flavor F] [--timeout T]
    [--secrets NAME]... [--env K=V]... [--namespace NS] image ...command``.
    ``job_name`` is never emitted (0.36.2 has no ``--name``); ``gpu_count`` and
    ``region`` are record metadata only (the flavor encodes the hardware).
    Secrets are names only. A volume-dependent request is refused unless the
    detected CLI help actually lists a ``--volume``/``--volumes`` flag.
    """
    caps = capabilities if capabilities is not None else capabilities_for_0362()
    request.validate(caps)
    if request.volumes and not caps.supports_jobs_volumes:
        raise CapabilityRefusalError(
            f"Refusing to submit a volume-dependent job on this `hf` CLI: "
            f"{VOLUME_LIMITATION_0362} Requested volumes: "
            f"{', '.join(str(v) for v in request.volumes)}. Detected jobs-run "
            f"flags: {caps.jobs_summary()}."
        )
    command: list[str] = ["hf", "jobs", "run"]
    if request.detach:
        command.append("--detach")
    if request.hardware.flavor:
        command.extend(["--flavor", validate_flavor(request.hardware.flavor, caps)])
    if request.timeout is not None:
        command.extend(["--timeout", validate_timeout(request.timeout)])
    for secret_name in validate_secret_names(request.secrets):
        command.extend(["--secrets", secret_name])
    for entry in request.env or ():
        command.extend(["--env", str(entry)])
    command.extend(_namespace_flags(request.namespace))
    if request.volumes:
        volume_flag = "--volume" if "--volume" in caps.jobs_run_flags else "--volumes"
        for volume in request.volumes:
            command.extend([volume_flag, str(volume)])
    command.append(request.image)
    command.extend(str(part) for part in request.command)
    assert_token_safe(command)
    return command


def build_job_inspect_command(job_id: str, namespace: str | None = None) -> list[str]:
    """``hf jobs inspect [--namespace NS] <job_id>`` - 0.36.2 prints JSON itself."""
    return ["hf", "jobs", "inspect", *_namespace_flags(namespace), _validate_job_id(job_id)]


def build_job_logs_command(job_id: str, namespace: str | None = None) -> list[str]:
    return ["hf", "jobs", "logs", *_namespace_flags(namespace), _validate_job_id(job_id)]


def build_job_ps_command(
    namespace: str | None = None,
    *,
    show_all: bool = False,
    filters: Sequence[str] = (),
    format_template: str | None = None,
) -> list[str]:
    """``hf jobs ps [-a] [--namespace NS] [-f k=v]... [--format TEMPLATE]``.

    ``--format`` in 0.36.2 is a custom template (``{{.id}}``, ``{{.status}}``,
    ...), not a JSON switch; use ``inspect`` for JSON status.
    """
    command: list[str] = ["hf", "jobs", "ps"]
    if show_all:
        command.append("--all")
    command.extend(_namespace_flags(namespace))
    for entry in filters or ():
        if not _PS_FILTER.fullmatch(str(entry)):
            raise JobLauncherError(
                f"Invalid ps filter {entry!r}: expected 'key=value' with no spaces."
            )
        command.extend(["--filter", str(entry)])
    if format_template:
        command.extend(["--format", str(format_template)])
    return command


def build_job_stats_command(job_id: str) -> list[str]:
    """No ``hf jobs stats`` exists in 0.36.2; always refuse instead of emitting it."""
    _validate_job_id(job_id)
    raise CapabilityRefusalError(
        "`hf jobs stats` does not exist in huggingface_hub 0.36.2 (subcommands: "
        "inspect, logs, ps, run, cancel, uv, scheduled). Use "
        "build_job_inspect_command for JSON status or build_job_ps_command to list jobs."
    )


def build_job_cancel_command(job_id: str, namespace: str | None = None) -> list[str]:
    return ["hf", "jobs", "cancel", *_namespace_flags(namespace), _validate_job_id(job_id)]


def validate_image_for_execution(image: str) -> str:
    """Require a digest-pinned image that is not the template placeholder."""
    value = str(image or "").strip()
    match = _IMAGE_DIGEST.fullmatch(value)
    if not match:
        raise JobLauncherError(
            "Executing a remote job requires a digest-pinned image such as "
            "'ghcr.io/<owner>/veyra-soren-train@sha256:<digest>'; "
            f"got {image!r}. Set it in configs/remote/soren_hf_job.yaml."
        )
    if match.group(1) == _PLACEHOLDER_DIGEST:
        raise JobLauncherError(
            "The configured image digest is the all-zero placeholder from the template. "
            "Publish the training image and set its real digest in configs/remote/soren_hf_job.yaml."
        )
    return value


# ---------------------------------------------------------------------------
# Provider status parsing
# ---------------------------------------------------------------------------


def map_provider_status(raw_status: str) -> str | None:
    """Map a provider status to a record status, or ``None`` when unrecognized."""
    key = re.sub(r"[\s-]+", "_", str(raw_status).strip().upper())
    return PROVIDER_STATUS_MAP.get(key)


@dataclass(frozen=True)
class ProviderStatus:
    """One provider-reported job state, with the raw value preserved."""

    job_id: str
    raw_status: str
    record_status: str | None

    def require_record_status(self) -> str:
        if self.record_status is None:
            raise JobLauncherError(
                f"hf jobs reported an unrecognized status {self.raw_status!r} for job "
                f"{self.job_id!r}; refusing to guess a record status (never assuming 'running')."
            )
        return self.record_status


def parse_inspect_status(payload_text: str, *, job_id: str | None = None) -> ProviderStatus:
    """Parse ``hf jobs inspect`` output (JSON in 0.36.2; there is no --format flag)."""
    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError as exc:
        raise ProviderError(f"hf jobs inspect did not return valid JSON: {exc}") from exc
    entries = payload if isinstance(payload, list) else [payload]
    entries = [entry for entry in entries if isinstance(entry, dict)]
    if not entries:
        raise ProviderError("hf jobs inspect returned no job entries")

    entry = entries[0]
    if job_id is not None:
        requested = _validate_job_id(job_id)
        known_ids = [str(item.get("id")) for item in entries if item.get("id") is not None]
        if known_ids:
            matches = [item for item in entries if str(item.get("id")) == requested]
            if not matches:
                raise ProviderError(
                    f"hf jobs inspect output does not contain job {requested!r} "
                    f"(reported ids: {', '.join(known_ids)})"
                )
            entry = matches[0]

    raw_status: object = entry.get("status")
    if isinstance(raw_status, dict):
        raw_status = (
            raw_status.get("stage")
            or raw_status.get("status")
            or raw_status.get("message")
        )
    if not isinstance(raw_status, str) or not raw_status.strip():
        raise ProviderError("hf jobs inspect output is missing a string status field")
    resolved_id = str(entry.get("id") or job_id or "")
    return ProviderStatus(
        job_id=resolved_id,
        raw_status=raw_status.strip(),
        record_status=map_provider_status(raw_status),
    )


def parse_ps_output(output_text: str) -> list[ProviderStatus]:
    """Parse ``hf jobs ps`` output into provider statuses.

    Accepts the default 0.36.2 table (``JOB ID IMAGE COMMAND CREATED STATUS``;
    first token is the id, last token the stage), a ``--format`` template of
    ``{{.id}} {{.status}}`` lines, the ``No jobs found`` message, and JSON
    (list/object) if a future CLI emits it.
    """
    text = (output_text or "").strip()
    if not text or text.startswith("No jobs found"):
        return []
    if text[0] in "[{":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"hf jobs ps did not return valid JSON: {exc}") from exc
        entries = payload if isinstance(payload, list) else [payload]
        statuses: list[ProviderStatus] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            raw_status: object = entry.get("status")
            if isinstance(raw_status, dict):
                raw_status = raw_status.get("stage") or raw_status.get("status")
            if not isinstance(raw_status, str) or not raw_status.strip():
                raise ProviderError("hf jobs ps JSON output is missing a string status field")
            statuses.append(ProviderStatus(
                job_id=str(entry.get("id") or ""),
                raw_status=raw_status.strip(),
                record_status=map_provider_status(raw_status),
            ))
        return statuses
    statuses = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("JOB ID"):
            continue
        tokens = stripped.split()
        if len(tokens) < 2:
            raise ProviderError(f"Could not parse hf jobs ps line: {line!r}")
        job_id, raw_status = tokens[0], tokens[-1]
        statuses.append(ProviderStatus(
            job_id=_validate_job_id(job_id),
            raw_status=raw_status,
            record_status=map_provider_status(raw_status),
        ))
    return statuses


def parse_job_id(output: str) -> str:
    """Extract the job id from ``hf jobs run --detach`` output."""
    text = output or ""
    labelled = re.search(r"(?i)\bjob(?:\s+id)?\s*[:=]\s*([A-Za-z0-9][A-Za-z0-9._-]*)", text)
    if labelled:
        return _validate_job_id(labelled.group(1))
    object_id = re.search(r"\b([0-9a-f]{24})\b", text)
    if object_id:
        return object_id.group(1)
    raise ProviderError(
        "Could not parse a job id from `hf jobs run` output; expected a line like "
        "'Job ID: <id>'. No job record was written."
    )


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------


class JobProvider(Protocol):
    """Minimal provider surface used by :class:`JobLauncher`."""

    name: str

    def submit(self, request: JobRequest) -> str: ...

    def status(self, job_id: str) -> ProviderStatus: ...

    def logs(self, job_id: str) -> str: ...

    def cancel(self, job_id: str) -> CommandResult: ...


@dataclass
class RecordingRunner:
    """Test double that records commands and replays queued results in order."""

    results: list[CommandResult] = field(default_factory=list)
    default_result: CommandResult = field(default_factory=lambda: CommandResult(returncode=0))
    calls: list[list[str]] = field(default_factory=list)

    def queue(self, *, stdout: str = "", stderr: str = "", returncode: int = 0) -> None:
        self.results.append(CommandResult(returncode=returncode, stdout=stdout, stderr=stderr))

    def run(self, command: Sequence[str]) -> CommandResult:
        self.calls.append([str(part) for part in command])
        if self.results:
            return self.results.pop(0)
        return self.default_result

    @property
    def commands(self) -> list[list[str]]:
        return self.calls


@dataclass
class HFJobsProvider:
    """Hugging Face Jobs provider driven through an injectable command runner.

    ``capabilities=None`` means the installed 0.36.2 surface; pass capabilities
    from :func:`ml.training.hf_cli.detect_jobs_capabilities` to adapt (or be
    refused) on a different CLI. No method passes ``--token``: the CLI reads
    ``HF_TOKEN`` from the environment, and submit passes the secret *name*
    only (``--secrets HF_TOKEN``).
    """

    runner: CommandRunner
    capabilities: HFCapabilities | None = None
    namespace: str | None = None
    name: str = field(default=PROVIDER_HF_JOBS, init=False)

    def detect_capabilities(self) -> HFCapabilities:
        """Probe ``hf jobs run --help`` via the runner (read-only, submits nothing)."""
        self.capabilities = detect_jobs_capabilities(self.runner, self.capabilities)
        return self.capabilities

    def submit(self, request: JobRequest) -> str:
        command = build_job_run_command(request, self.capabilities)
        completed = self.runner.run(command)
        if completed.returncode != 0:
            detail = redact_text(completed.stderr or completed.stdout).strip() or "no output"
            raise ProviderError(
                f"hf jobs run failed with exit code {completed.returncode}: {detail}"
            )
        return parse_job_id(completed.stdout)

    def list_jobs(
        self,
        *,
        show_all: bool = False,
        filters: Sequence[str] = (),
        format_template: str | None = None,
    ) -> list[ProviderStatus]:
        """List jobs via ``hf jobs ps`` and parse ids/statuses from its output."""
        command = build_job_ps_command(
            self.namespace,
            show_all=show_all,
            filters=filters,
            format_template=format_template,
        )
        completed = self.runner.run(command)
        if completed.returncode != 0:
            detail = redact_text(completed.stderr or completed.stdout).strip() or "no output"
            raise ProviderError(
                f"hf jobs ps failed with exit code {completed.returncode}: {detail}"
            )
        return parse_ps_output(completed.stdout)

    def status(self, job_id: str) -> ProviderStatus:
        command = build_job_inspect_command(job_id, self.namespace)
        completed = self.runner.run(command)
        if completed.returncode != 0:
            detail = redact_text(completed.stderr or completed.stdout).strip() or "no output"
            raise ProviderError(
                f"hf jobs inspect failed with exit code {completed.returncode}: {detail}"
            )
        return parse_inspect_status(completed.stdout, job_id=job_id)

    def logs(self, job_id: str) -> str:
        command = build_job_logs_command(job_id, self.namespace)
        completed = self.runner.run(command)
        text = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
        if completed.returncode != 0:
            detail = redact_text(text).strip() or "no output"
            raise ProviderError(
                f"hf jobs logs failed with exit code {completed.returncode}: {detail}"
            )
        return redact_text(text)

    def cancel(self, job_id: str) -> CommandResult:
        command = build_job_cancel_command(job_id, self.namespace)
        completed = self.runner.run(command)
        return CommandResult(
            returncode=completed.returncode,
            stdout=redact_text(completed.stdout),
            stderr=redact_text(completed.stderr),
        )


# ---------------------------------------------------------------------------
# Remote job configuration (configs/remote/soren_hf_job.yaml)
# ---------------------------------------------------------------------------

_JOB_CONFIG_KEYS = (
    "provider",
    "job_name",
    "namespace",
    "hardware_flavor",
    "gpu_count",
    "region",
    "image",
    "entrypoint",
    "checkpoint_prefix",
    "timeout",
    "estimated_hourly_usd",
    "estimated_hours",
)


def _config_text(data: Mapping[str, object], key: str, default: str = "") -> str:
    value = data.get(key, default)
    if value is None:
        return default
    if not isinstance(value, (str, int, float)):
        raise JobLauncherError(f"Job config field {key!r} must be a scalar, got {type(value).__name__}")
    return str(value)


@dataclass(frozen=True)
class RemoteJobConfig:
    """Declarative remote job settings from ``configs/remote/soren_hf_job.yaml``."""

    provider: str = PROVIDER_HF_JOBS
    job_name: str = "soren-125m-pretrain"
    namespace: str = ""
    hardware_flavor: str = ""
    gpu_count: int = 1
    region: str = ""
    image: str = ""
    entrypoint: str = "scripts/run_soren_pretrain.py"
    checkpoint_prefix: str = ""
    timeout: str = ""
    estimated_hourly_usd: float = 0.0
    estimated_hours: float = 0.0
    source: str = ""

    @property
    def estimated_cost_usd(self) -> float:
        return round(self.estimated_hourly_usd * self.estimated_hours, 2)

    def hardware(self) -> HardwareSpec:
        return HardwareSpec(flavor=self.hardware_flavor, gpu_count=self.gpu_count, region=self.region)

    @classmethod
    def from_mapping(cls, data: Mapping[str, object], *, source: str = "") -> "RemoteJobConfig":
        unknown = sorted(set(data) - set(_JOB_CONFIG_KEYS))
        if unknown:
            raise JobLauncherError(
                f"{source or 'job config'}: unknown keys: {', '.join(unknown)}. "
                f"Allowed keys: {', '.join(_JOB_CONFIG_KEYS)}."
            )
        provider = _config_text(data, "provider", PROVIDER_HF_JOBS) or PROVIDER_HF_JOBS
        if provider not in SUPPORTED_PROVIDERS:
            raise JobLauncherError(
                f"Unsupported job provider {provider!r}; supported: {', '.join(SUPPORTED_PROVIDERS)}"
            )
        raw_gpu_count = data.get("gpu_count", 1)
        if isinstance(raw_gpu_count, bool) or not isinstance(raw_gpu_count, int) or raw_gpu_count < 1:
            raise JobLauncherError(f"gpu_count must be a positive integer, got {raw_gpu_count!r}")
        prefix = _config_text(data, "checkpoint_prefix")
        if prefix and not prefix.startswith("hf://"):
            raise JobLauncherError(
                f"checkpoint_prefix must be a Hugging Face URI (hf://...), got {prefix!r}"
            )
        return cls(
            provider=provider,
            job_name=_config_text(data, "job_name", "soren-125m-pretrain"),
            namespace=_config_text(data, "namespace"),
            hardware_flavor=_config_text(data, "hardware_flavor"),
            gpu_count=raw_gpu_count,
            region=_config_text(data, "region"),
            image=_config_text(data, "image"),
            entrypoint=_config_text(data, "entrypoint", "scripts/run_soren_pretrain.py"),
            checkpoint_prefix=prefix,
            timeout=_config_text(data, "timeout"),
            estimated_hourly_usd=_as_usd(data.get("estimated_hourly_usd", 0), "estimated_hourly_usd"),
            estimated_hours=_as_usd(data.get("estimated_hours", 0), "estimated_hours"),
            source=source,
        )


def load_job_config(path: str | Path = DEFAULT_JOB_CONFIG_PATH) -> RemoteJobConfig:
    return RemoteJobConfig.from_mapping(load_yaml_mapping(path), source=str(path))


# ---------------------------------------------------------------------------
# Job records (docs/soren/SOREN_SCHEMAS.md section 4)
# ---------------------------------------------------------------------------


def _record_problems(value: object) -> list[str]:
    if not isinstance(value, dict):
        return ["record must be a JSON object"]
    missing = [name for name in REQUIRED_RECORD_FIELDS if name not in value]
    extra = sorted(set(value) - set(REQUIRED_RECORD_FIELDS))
    problems: list[str] = []
    if missing:
        problems.append("missing required fields: " + ", ".join(missing))
    if extra:
        problems.append("unknown fields: " + ", ".join(extra))
    return problems


@dataclass
class JobRecord:
    """Training job record as defined by ``SOREN_SCHEMAS.md`` section 4."""

    job_id: str
    provider: str
    hardware: dict[str, object]
    image: str
    source_commit: str
    config_sha256: str
    dataset_manifest_sha256: str
    checkpoint_prefix: str
    budget: dict[str, object]
    resume_from: str | None
    status: str
    created_utc: str

    def validate(self) -> None:
        problems: list[str] = []
        if not isinstance(self.job_id, str) or not self.job_id.strip():
            problems.append("job_id must be a non-empty string")
        if self.provider not in SUPPORTED_PROVIDERS:
            problems.append(
                f"provider must be one of {', '.join(SUPPORTED_PROVIDERS)}, got {self.provider!r}"
            )
        hardware = self.hardware
        if not isinstance(hardware, dict):
            problems.append("hardware must be an object")
        else:
            if not isinstance(hardware.get("flavor"), str) or not hardware.get("flavor"):
                problems.append("hardware.flavor must be a non-empty string")
            gpu_count = hardware.get("gpu_count")
            if isinstance(gpu_count, bool) or not isinstance(gpu_count, int) or gpu_count < 1:
                problems.append("hardware.gpu_count must be a positive integer")
            if not isinstance(hardware.get("region"), str):
                problems.append("hardware.region must be a string")
        if not isinstance(self.image, str) or not self.image.strip():
            problems.append("image must be a non-empty string")
        elif "@sha256:" in self.image and not _IMAGE_DIGEST.fullmatch(self.image):
            problems.append("image digest must be '@sha256:' followed by 64 lowercase hex characters")
        if not isinstance(self.source_commit, str) or not _SOURCE_COMMIT.fullmatch(self.source_commit):
            problems.append("source_commit must be a lowercase hex git commit sha")
        for name, digest in (
            ("config_sha256", self.config_sha256),
            ("dataset_manifest_sha256", self.dataset_manifest_sha256),
        ):
            if not isinstance(digest, str) or not _SHA256_HEX.fullmatch(digest):
                problems.append(f"{name} must be a lowercase hex SHA-256")
        if not isinstance(self.checkpoint_prefix, str) or not self.checkpoint_prefix.startswith("hf://"):
            problems.append("checkpoint_prefix must be a Hugging Face URI starting with hf://")
        budget = self.budget
        if not isinstance(budget, dict):
            problems.append("budget must be an object")
        else:
            if not isinstance(budget.get("currency"), str) or not budget.get("currency"):
                problems.append("budget.currency must be a non-empty string")
            for name in ("approved_cap", "estimated", "actual"):
                try:
                    _as_usd(budget.get(name, 0), f"budget.{name}")
                except JobLauncherError as exc:
                    problems.append(str(exc))
        if self.resume_from is not None and (
            not isinstance(self.resume_from, str) or not self.resume_from.strip()
        ):
            problems.append("resume_from must be null or a non-empty checkpoint URI")
        if self.status not in RECORD_STATUSES:
            problems.append(
                f"status must be one of {', '.join(RECORD_STATUSES)}, got {self.status!r}"
            )
        if not isinstance(self.created_utc, str):
            problems.append("created_utc must be an ISO-8601 UTC timestamp")
        else:
            try:
                parsed = datetime.fromisoformat(self.created_utc.replace("Z", "+00:00"))
            except ValueError:
                problems.append("created_utc must be an ISO-8601 timestamp")
            else:
                if parsed.tzinfo is None:
                    problems.append("created_utc must be timezone-aware (UTC)")
        if problems:
            raise RecordValidationError("Invalid job record: " + "; ".join(problems))

    def to_dict(self) -> dict[str, object]:
        return {
            "job_id": self.job_id,
            "provider": self.provider,
            "hardware": dict(self.hardware),
            "image": self.image,
            "source_commit": self.source_commit,
            "config_sha256": self.config_sha256,
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "checkpoint_prefix": self.checkpoint_prefix,
            "budget": dict(self.budget),
            "resume_from": self.resume_from,
            "status": self.status,
            "created_utc": self.created_utc,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "JobRecord":
        payload = dict(data)
        problems = _record_problems(payload)
        if problems:
            raise RecordValidationError("Invalid job record: " + "; ".join(problems))
        record = cls(**payload)  # type: ignore[arg-type]
        record.validate()
        return record

    @classmethod
    def load(cls, path: str | Path) -> "JobRecord":
        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise RecordValidationError(f"Job record not found: {source}") from exc
        except json.JSONDecodeError as exc:
            raise RecordValidationError(f"Job record {source} is not valid JSON: {exc}") from exc
        return cls.from_dict(payload)

    def save(self, path: str | Path) -> Path:
        self.validate()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(), encoding="utf-8")
        return target


# ---------------------------------------------------------------------------
# Launcher
# ---------------------------------------------------------------------------


@dataclass
class SubmissionPlan:
    """Result of planning or submitting one job."""

    dry_run: bool
    command: list[str] | None
    budget: dict[str, object]
    request: JobRequest
    record: JobRecord | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "dry_run": self.dry_run,
            "command": redact_command(self.command) if self.command else None,
            "budget": self.budget,
            "request": self.request.to_dict(),
            "record": self.record.to_dict() if self.record is not None else None,
        }


@dataclass
class JobLauncher:
    """Budget-guarded job submission, status, cancel, retry and resume."""

    provider: JobProvider
    budget: BudgetPolicy

    # -- planning / submission ------------------------------------------------

    def plan(self, request: JobRequest) -> SubmissionPlan:
        caps = getattr(self.provider, "capabilities", None)
        command = build_job_run_command(request, caps) if request.image else None
        return SubmissionPlan(
            dry_run=True,
            command=command,
            budget=budget_report(self.budget, request.estimated_cost_usd),
            request=request,
        )

    def submit(
        self,
        request: JobRequest,
        *,
        dry_run: bool = True,
        record_path: str | Path | None = None,
    ) -> SubmissionPlan:
        """Plan a job, or with ``dry_run=False`` check the guards and submit it."""
        plan = self.plan(request)
        if dry_run:
            return plan
        require_budget(self.budget, request.estimated_cost_usd)
        validate_image_for_execution(request.image)
        job_id = self.provider.submit(request)
        record = self._new_record(request, job_id, status="submitted")
        if record_path is not None:
            record.save(record_path)
        plan.dry_run = False
        plan.record = record
        return plan

    def _new_record(
        self,
        request: JobRequest,
        job_id: str,
        *,
        status: str,
        actual_cost_usd: float = 0.0,
    ) -> JobRecord:
        record = JobRecord(
            job_id=job_id,
            provider=self.provider.name,
            hardware=request.hardware.to_dict(),
            image=request.image,
            source_commit=request.source_commit,
            config_sha256=request.config_sha256,
            dataset_manifest_sha256=request.dataset_manifest_sha256,
            checkpoint_prefix=request.checkpoint_prefix,
            budget={
                "currency": self.budget.currency,
                "approved_cap": self.budget.approved_cap_usd,
                "estimated": request.estimated_cost_usd,
                "actual": actual_cost_usd,
            },
            resume_from=request.resume_from,
            status=status,
            created_utc=utc_now(),
        )
        record.validate()
        return record

    # -- status ---------------------------------------------------------------

    def refresh_record(self, record: JobRecord, *, artifacts_verified: bool = False) -> JobRecord:
        """Update ``record.status`` from provider state only.

        A provider-reported completion is not enough to mark the record
        ``completed``: the schema requires artifact verification first, so the
        caller must pass ``artifacts_verified=True`` after verifying the
        checkpoint(s) with ``checkpoint_hub.verify_checkpoint``.
        """
        status = self.provider.status(record.job_id)
        mapped = status.require_record_status()
        if mapped == "completed" and not artifacts_verified:
            raise JobLauncherError(
                f"Provider reports job {record.job_id} COMPLETED, but a record may only be "
                "marked 'completed' after artifact verification. Verify the checkpoint(s) "
                "first, then refresh with artifacts_verified=True."
            )
        record.status = mapped
        return record

    # -- cancel / retry / resume ---------------------------------------------

    def cancel(self, record: JobRecord) -> JobRecord:
        """Cancel a job and only record ``cancelled`` when the provider agrees."""
        if record.status in ("completed", "cancelled"):
            raise JobLauncherError(
                f"Job {record.job_id} is already {record.status}; nothing to cancel."
            )
        result = self.provider.cancel(record.job_id)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip() or "no output"
            raise ProviderError(
                f"hf jobs cancel failed with exit code {result.returncode}: {detail}"
            )
        status = self.provider.status(record.job_id)
        if status.record_status != "cancelled":
            raise JobLauncherError(
                f"Cancel request for job {record.job_id} was accepted, but the provider "
                f"still reports {status.raw_status!r}; refusing to mark the record cancelled."
            )
        record.status = "cancelled"
        return record

    def retry(
        self,
        record: JobRecord,
        request: JobRequest,
        *,
        dry_run: bool = True,
        record_path: str | Path | None = None,
    ) -> SubmissionPlan:
        """Re-submit a failed or cancelled job with the same identity fields."""
        if record.status not in RETRYABLE_STATUSES:
            raise JobLauncherError(
                f"Only failed or cancelled jobs can be retried; job {record.job_id} is "
                f"{record.status!r}."
            )
        for name in ("checkpoint_prefix", "dataset_manifest_sha256", "config_sha256"):
            if getattr(request, name) != getattr(record, name):
                raise JobLauncherError(
                    f"Retry request {name} does not match the original job record; "
                    "refusing to retry a different job."
                )
        return self.submit(request, dry_run=dry_run, record_path=record_path)

    def resume(
        self,
        record: JobRecord,
        request: JobRequest,
        *,
        checkpoint_dir: str | Path,
        dry_run: bool = True,
        record_path: str | Path | None = None,
    ) -> SubmissionPlan:
        """Resume a failed/cancelled job from a checkpoint that passed verification."""
        if record.status not in RETRYABLE_STATUSES:
            raise ResumeNotAllowedError(
                f"Only failed or cancelled jobs can be resumed; job {record.job_id} is "
                f"{record.status!r}."
            )
        if not request.resume_from:
            raise ResumeNotAllowedError(
                "A resume request must set resume_from to the checkpoint URI."
            )
        ready, problems = verify_checkpoint(checkpoint_dir)
        if not ready:
            raise ResumeNotAllowedError(
                "Refusing to resume: checkpoint did not pass checkpoint_hub verification "
                f"({checkpoint_dir}): " + "; ".join(problems)
            )
        return self.submit(request, dry_run=dry_run, record_path=record_path)
