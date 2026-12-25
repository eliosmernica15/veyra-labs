#!/usr/bin/env python3
"""Teacher distillation data pipeline for Soren (WP14, master plan section 6).

This module produces *training data with provenance* - never capability claims:

* :class:`PromptPool` is built only from approved, non-test training tasks.
  Sealed test/benchmark prompts are refused with :class:`SealedPromptRefused`.
* :class:`TeacherGenerator` is the generation protocol. :class:`RecordedTeacher`
  replays saved outputs (offline tests) and :class:`HuggingFaceTeacher` is a
  local-only adapter that calls :func:`require_approved_teacher` *before* it
  touches ``ml.foundation.hf_loader``.
* Every generation becomes a provenance record validated by
  :func:`validate_teacher_generation_record`.
* Deterministic filters reject duplicates, benchmark contamination, refusals,
  repetition and low-quality output; every rejection carries its reasons.
* :func:`write_distillation_artifacts` writes demonstrations JSONL plus a
  ``soren.dataset_manifest.v1`` manifest (teacher provenance in the license
  matrix) and returns the manifest SHA-256.

Teacher outputs are training data, not proof that Soren inherited the
teacher's capabilities, and no teacher score may ever be reported as a Soren
score.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

from ml.data.filters import detect_corruption
from ml.data.soren_dataset_manifest import (
    build_manifest,
    canonical_json_bytes,
    check_contamination,
    manifest_sha256,
    write_manifest,
)
from ml.foundation.teacher_catalog import (
    TeacherEntry,
    require_approved_teacher,
    validate_teacher_generation_record,
)

PROMPT_POOL_SCHEMA = "soren.prompt_pool.v1"
GENERATION_RECORD_SCHEMA = "soren.teacher_generation.v1"
DISTILLATION_SUMMARY_SCHEMA = "soren.distillation_summary.v1"

DEFAULT_CONTAMINATION_NGRAM = 13
DEFAULT_NEAR_DUP_NGRAM = 5
DEFAULT_NEAR_DUP_JACCARD = 0.8

SEALED_SPLITS = frozenset({"test", "challenge", "benchmark", "sealed", "eval"})
TRAIN_SPLIT = "train"

REASON_EMPTY = "empty_output"
REASON_TOO_SHORT = "too_short"
REASON_CORRUPTED = "corrupted_output"
REASON_REFUSAL = "refusal_detected"
REASON_REPETITIVE = "repetitive_output"
REASON_EXACT_DUPLICATE = "exact_duplicate"
REASON_NEAR_DUPLICATE = "near_duplicate"
REASON_CONTAMINATION = "benchmark_contamination"

_REVISION_RE = re.compile(r"[0-9a-f]{40}\Z")
_UTC_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\Z")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_PLACEHOLDER_RE = re.compile(r"^<.*>$|^(unknown|tbd|todo)$", re.IGNORECASE)
_RIGHTS_STATUSES = ("approved", "pending", "rejected")
_ALLOWED_GENERATION_PARAMS = frozenset({"max_new_tokens", "temperature", "seed", "system"})
_TASK_KEYS = frozenset(
    {"prompt", "domain", "source_uri", "source_license", "split", "sealed", "rights_status", "tags"}
)
_REFUSAL_RE = re.compile(
    r"\b(?:i'?m sorry|i apologize|as an ai(?: language model)?|i cannot|i can'?t"
    r"|i am unable|i'?m unable|unable to (?:help|assist|comply)"
    r"|cannot (?:help|assist|comply) with (?:that|this))\b"
)


class DistillationError(RuntimeError):
    """Base error for the distillation data pipeline."""


class SealedPromptRefused(DistillationError):
    """Raised when a prompt originates from a sealed test/benchmark source."""


# ---------------------------------------------------------------------------
# Digest helpers
# ---------------------------------------------------------------------------


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ngram_hashes(text: str, n: int) -> frozenset[str]:
    tokens = _WORD_RE.findall(text.casefold())
    if len(tokens) < n:
        return frozenset({_sha256_text(" ".join(tokens))}) if tokens else frozenset()
    return frozenset(
        _sha256_text(" ".join(tokens[index:index + n]))
        for index in range(len(tokens) - n + 1)
    )


def _normalized_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _require_utc_timestamp(value: Any, name: str = "created_utc") -> str:
    if not isinstance(value, str) or not _UTC_RE.fullmatch(value):
        raise ValueError(f"{name} must be an RFC3339 UTC timestamp like 2026-12-23T00:00:00Z")
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise ValueError(f"{name} is not a valid UTC timestamp: {value!r}") from exc
    return value


# ---------------------------------------------------------------------------
# Generation parameters
# ---------------------------------------------------------------------------


def normalize_generation_params(params: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and canonically order generation parameters.

    Allowed keys are ``max_new_tokens`` (int 1-4096), ``temperature``
    (0-2), ``seed`` (non-negative int) and ``system`` (non-empty string).
    Unknown keys are rejected rather than silently ignored.
    """
    if not isinstance(params, Mapping):
        raise ValueError(f"generation params must be an object, got {type(params).__name__}")
    if not params:
        raise ValueError("generation params must not be empty")
    unknown = sorted(set(params) - _ALLOWED_GENERATION_PARAMS)
    if unknown:
        raise ValueError(
            f"unknown generation params: {', '.join(map(str, unknown))}; "
            f"allowed: {', '.join(sorted(_ALLOWED_GENERATION_PARAMS))}"
        )
    normalized: Dict[str, Any] = {}
    if "max_new_tokens" in params:
        value = params["max_new_tokens"]
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 4096:
            raise ValueError("max_new_tokens must be an integer in [1, 4096]")
        normalized["max_new_tokens"] = value
    if "temperature" in params:
        value = params["temperature"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 2:
            raise ValueError("temperature must be a number in [0, 2]")
        normalized["temperature"] = value
    if "seed" in params:
        value = params["seed"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("seed must be a non-negative integer")
        normalized["seed"] = value
    if "system" in params:
        value = params["system"]
        if not isinstance(value, str) or not value.strip():
            raise ValueError("system must be a non-empty string")
        normalized["system"] = value
    return normalized


# ---------------------------------------------------------------------------
# Prompt pool
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptTask:
    """One curated training prompt with source provenance.

    ``split`` must be ``train``; ``sealed`` marks a prompt that came from a
    sealed benchmark regardless of its recorded split; ``rights_status`` must
    be ``approved``.
    """

    prompt: str
    domain: str
    source_uri: str
    source_license: str
    split: str = TRAIN_SPLIT
    sealed: bool = False
    rights_status: str = "approved"
    tags: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("prompt", "domain", "source_uri", "source_license"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"prompt task field {name!r} is required")
        if _PLACEHOLDER_RE.match(self.source_license.strip()):
            raise ValueError(f"source_license must be a real license, got {self.source_license!r}")
        if not isinstance(self.split, str) or not self.split.strip():
            raise ValueError("split must be a non-empty string")
        if not isinstance(self.sealed, bool):
            raise ValueError("sealed must be a boolean")
        if self.rights_status not in _RIGHTS_STATUSES:
            raise ValueError(f"rights_status must be one of {', '.join(_RIGHTS_STATUSES)}")
        if isinstance(self.tags, (str, bytes)):
            raise ValueError("tags must be a sequence of strings, not a single string")
        if any(not isinstance(tag, str) for tag in self.tags):
            raise ValueError("tags must contain only strings")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], index: int = 0) -> "PromptTask":
        if not isinstance(data, Mapping):
            raise ValueError(f"task[{index}] must be an object, got {type(data).__name__}")
        unknown = sorted(set(data) - _TASK_KEYS)
        if unknown:
            raise ValueError(
                f"task[{index}] has unknown keys: {', '.join(map(str, unknown))}; "
                f"allowed: {', '.join(sorted(_TASK_KEYS))}"
            )
        tags = data.get("tags") or ()
        if isinstance(tags, (str, bytes)) or not isinstance(tags, (list, tuple)):
            raise ValueError(f"task[{index}].tags must be a list of strings")
        if any(not isinstance(tag, str) for tag in tags):
            raise ValueError(f"task[{index}].tags must contain only strings")
        try:
            return cls(
                prompt=data["prompt"],
                domain=data["domain"],
                source_uri=data["source_uri"],
                source_license=data["source_license"],
                split=data.get("split", TRAIN_SPLIT),
                sealed=data.get("sealed", False),
                rights_status=data.get("rights_status", "approved"),
                tags=tuple(tags),
            )
        except KeyError as exc:
            raise ValueError(f"task[{index}] is missing required key {exc.args[0]!r}") from exc


@dataclass(frozen=True)
class PromptSource:
    """A prompt source with its verified license."""

    uri: str
    license: str


@dataclass(frozen=True)
class PromptEntry:
    """A deduplicated prompt with deterministic identity and provenance."""

    prompt_id: str
    prompt: str
    prompt_sha256: str
    domain_tags: Tuple[str, ...]
    sources: Tuple[PromptSource, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "prompt": self.prompt,
            "prompt_sha256": self.prompt_sha256,
            "domain_tags": list(self.domain_tags),
            "sources": [{"uri": source.uri, "license": source.license} for source in self.sources],
        }


@dataclass(frozen=True)
class PromptPool:
    """Deterministic, sealed-prompt-free collection of training prompts."""

    entries: Tuple[PromptEntry, ...]

    def __post_init__(self) -> None:
        ordered = tuple(sorted(self.entries, key=lambda entry: entry.prompt_id))
        object.__setattr__(self, "entries", ordered)
        ids = [entry.prompt_id for entry in ordered]
        digests = [entry.prompt_sha256 for entry in ordered]
        if len(ids) != len(set(ids)):
            raise ValueError("prompt pool contains duplicate prompt ids")
        if len(digests) != len(set(digests)):
            raise ValueError("prompt pool contains duplicate prompt digests")
        for entry in ordered:
            if _sha256_text(entry.prompt) != entry.prompt_sha256:
                raise ValueError(f"prompt pool entry {entry.prompt_id!r} has a mismatched sha256")

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[PromptEntry]:
        return iter(self.entries)

    def by_id(self) -> Dict[str, PromptEntry]:
        return {entry.prompt_id: entry for entry in self.entries}

    def to_payload(self) -> Dict[str, Any]:
        return {"schema": PROMPT_POOL_SCHEMA, "prompts": [entry.to_dict() for entry in self.entries]}

    def sha256(self) -> str:
        return _sha256_bytes(canonical_json_bytes(self.to_payload()))


def build_prompt_pool(
    tasks: Iterable[Mapping[str, Any] | PromptTask],
    *,
    sealed_sources: Iterable[str] = (),
) -> PromptPool:
    """Build a :class:`PromptPool` from approved, non-test training tasks.

    Every task must have ``split == "train"``, ``sealed`` false and an
    approved rights status. ``sealed_sources`` may list source URIs or split
    names that are sealed; a prompt from any of them is refused. Identical
    prompt text is folded into one entry whose id is ``p-<sha256[:16]>`` and
    whose provenance lists every source, sorted deterministically.
    """
    sealed = {str(name).strip() for name in sealed_sources if str(name).strip()}
    if isinstance(tasks, Mapping):
        raise TypeError("tasks must be an iterable of task objects, not a single mapping")
    groups: Dict[str, Dict[str, Any]] = {}
    for index, raw in enumerate(tasks):
        task = raw if isinstance(raw, PromptTask) else PromptTask.from_mapping(raw, index)
        split = task.split.strip().lower()
        if task.sealed or split in SEALED_SPLITS or task.source_uri.strip() in sealed or split in sealed:
            raise SealedPromptRefused(
                f"task[{index}] from {task.source_uri!r} (split {split!r}) is a sealed "
                "test/benchmark source; it can never be used for distillation prompts"
            )
        if split != TRAIN_SPLIT:
            raise SealedPromptRefused(
                f"task[{index}] from {task.source_uri!r} has split {split!r}; only train "
                "prompts are allowed (validation/test/challenge stay held out)"
            )
        if task.rights_status != "approved":
            raise DistillationError(
                f"task[{index}] from {task.source_uri!r} has rights_status "
                f"{task.rights_status!r}, not 'approved'"
            )
        digest = _sha256_text(task.prompt)
        group = groups.setdefault(
            digest, {"prompt": task.prompt, "domains": set(), "sources": set(), "tags": set()}
        )
        if group["prompt"] != task.prompt:  # pragma: no cover - sha collision guard
            raise ValueError("prompt digest collision with different prompt text")
        group["domains"].add(task.domain.strip())
        group["sources"].add((task.source_uri.strip(), task.source_license.strip()))
        group["tags"].update(tag.strip() for tag in task.tags if tag.strip())

    entries: List[PromptEntry] = []
    licenses_by_uri: Dict[str, str] = {}
    for digest in sorted(groups):
        group = groups[digest]
        sources = []
        for uri, license_name in sorted(group["sources"]):
            if licenses_by_uri.setdefault(uri, license_name) != license_name:
                raise ValueError(f"source {uri!r} is declared with conflicting licenses")
            sources.append(PromptSource(uri=uri, license=license_name))
        entries.append(
            PromptEntry(
                prompt_id=f"p-{digest[:16]}",
                prompt=group["prompt"],
                prompt_sha256=digest,
                domain_tags=tuple(sorted(group["domains"])),
                sources=tuple(sources),
            )
        )
    return PromptPool(tuple(entries))


def load_prompt_tasks(path: str | Path) -> List[Dict[str, Any]]:
    """Load prompt tasks from a JSON list or a JSONL file of task objects.

    A JSON object with a ``tasks`` (or ``prompts``) list is also accepted. The
    file is treated as untrusted input: every task is re-validated (including
    the sealed-source refusal) by :func:`build_prompt_pool`.
    """
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"prompts file not found: {source}")
    text = source.read_text(encoding="utf-8")
    try:
        data: Any = json.loads(text)
    except json.JSONDecodeError:
        data = []
        for line_number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source}:{line_number} is not valid JSON: {exc}") from exc
    if isinstance(data, Mapping):
        unknown = sorted(set(data) - {"tasks", "prompts"})
        if unknown or not ("tasks" in data or "prompts" in data):
            raise ValueError(
                f"prompts file {source} must contain a 'tasks' list (or a plain JSON list)"
            )
        data = data.get("tasks", data.get("prompts"))
    if not isinstance(data, list):
        raise ValueError(f"prompts file {source} must contain a list of task objects")
    for index, item in enumerate(data):
        if not isinstance(item, Mapping):
            raise ValueError(f"prompt task[{index}] must be an object, got {type(item).__name__}")
    return [dict(item) for item in data]


# ---------------------------------------------------------------------------
# Teacher generators
# ---------------------------------------------------------------------------


@runtime_checkable
class TeacherGenerator(Protocol):
    """Anything that turns a prompt plus validated parameters into text."""

    def generate(self, prompt: str, params: Mapping[str, Any]) -> str:
        ...


class RecordedTeacher:
    """Replays saved teacher outputs - no model, no network, no randomness.

    ``records`` is either a mapping ``{prompt: output}`` or an iterable of
    ``{"prompt", "output", "params"?}`` records (JSONL via
    :meth:`from_jsonl`). A recorded ``params`` mapping, when present, must
    match the requested parameters exactly.
    """

    def __init__(self, records: Mapping[str, str] | Iterable[Mapping[str, Any]]):
        if isinstance(records, Mapping):
            items: Iterable[Mapping[str, Any]] = [
                {"prompt": prompt, "output": output} for prompt, output in records.items()
            ]
        else:
            items = records
        self._records: List[Dict[str, Any]] = []
        for index, raw in enumerate(items):
            if not isinstance(raw, Mapping):
                raise ValueError(f"recorded output[{index}] must be an object")
            unknown = sorted(set(raw) - {"prompt", "output", "params"})
            if unknown:
                raise ValueError(
                    f"recorded output[{index}] has unknown keys: {', '.join(map(str, unknown))}"
                )
            prompt = raw.get("prompt")
            output = raw.get("output")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"recorded output[{index}].prompt must be a non-empty string")
            if not isinstance(output, str):
                raise ValueError(f"recorded output[{index}].output must be a string")
            params = raw.get("params")
            self._records.append(
                {
                    "prompt_sha256": _sha256_text(prompt),
                    "output": output,
                    "params": normalize_generation_params(params) if params is not None else None,
                }
            )
        self.calls = 0

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "RecordedTeacher":
        source = Path(path)
        if not source.is_file():
            raise ValueError(f"recorded outputs file not found: {source}")
        records: List[Dict[str, Any]] = []
        for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source}:{line_number} is not valid JSON: {exc}") from exc
        return cls(records)

    def generate(self, prompt: str, params: Mapping[str, Any]) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        requested = normalize_generation_params(params)
        digest = _sha256_text(prompt)
        for record in self._records:
            if record["prompt_sha256"] != digest:
                continue
            if record["params"] is not None and record["params"] != requested:
                continue
            self.calls += 1
            return record["output"]
        raise KeyError(
            f"no recorded teacher output for prompt sha256 {digest} with params {requested}"
        )


class HuggingFaceTeacher:
    """Local-only teacher adapter; refuses unless the catalog entry is approved.

    :func:`require_approved_teacher` runs first, so an unapproved teacher is
    refused before any backend, model file or network code is touched.
    """

    def __init__(
        self,
        model_id: str,
        *,
        revision: Optional[str] = None,
        quantization: Optional[str] = None,
        device_map: str = "auto",
        allow_raw_prompt: bool = False,
    ):
        entry = require_approved_teacher(model_id)
        if revision is not None and revision != entry.revision:
            raise ValueError(
                f"requested revision {revision!r} does not match the pinned catalog "
                f"revision {entry.revision!r}"
            )
        if not entry.rights_review_ref.strip():
            raise ValueError(
                f"approved teacher {model_id!r} has no recorded license review reference"
            )
        from ml.foundation.hf_loader import HuggingFaceBackend

        self.entry: TeacherEntry = entry
        self._backend = HuggingFaceBackend(
            entry.model_id,
            revision=entry.revision or "main",
            quantization=quantization,
            device_map=device_map,
            allow_raw_prompt=allow_raw_prompt,
        )

    def generate(self, prompt: str, params: Mapping[str, Any]) -> str:
        normalized = normalize_generation_params(params)
        result = self._backend.generate(
            prompt,
            max_new_tokens=normalized.get("max_new_tokens", 256),
            temperature=normalized.get("temperature", 0.0),
            seed=normalized.get("seed"),
            system=normalized.get("system"),
        )
        output = result.get("output")
        if not isinstance(output, str):
            raise DistillationError("Hugging Face teacher returned no text output")
        return output


# ---------------------------------------------------------------------------
# Deterministic filters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FilterConfig:
    """Thresholds for the deterministic output filters."""

    min_words: int = 3
    repetition_ngram: int = 4
    max_repetition_ratio: float = 0.5
    dominant_token_ratio: float = 0.6
    near_duplicate_ngram: int = DEFAULT_NEAR_DUP_NGRAM
    near_duplicate_jaccard: float = DEFAULT_NEAR_DUP_JACCARD
    contamination_ngram: int = DEFAULT_CONTAMINATION_NGRAM

    def __post_init__(self) -> None:
        if self.min_words < 1:
            raise ValueError("min_words must be >= 1")
        if self.repetition_ngram < 2:
            raise ValueError("repetition_ngram must be >= 2")
        if not 0 < self.max_repetition_ratio <= 1:
            raise ValueError("max_repetition_ratio must be in (0, 1]")
        if not 0 < self.dominant_token_ratio <= 1:
            raise ValueError("dominant_token_ratio must be in (0, 1]")
        if self.near_duplicate_ngram < 1:
            raise ValueError("near_duplicate_ngram must be >= 1")
        if not 0 < self.near_duplicate_jaccard <= 1:
            raise ValueError("near_duplicate_jaccard must be in (0, 1]")
        if self.contamination_ngram < 1:
            raise ValueError("contamination_ngram must be >= 1")


@dataclass(frozen=True)
class FilterResult:
    """A keep/reject decision with every reason that fired."""

    decision: str
    reasons: Tuple[str, ...]

    @property
    def kept(self) -> bool:
        return self.decision == "kept"


def _is_repetitive(tokens: Sequence[str], config: FilterConfig) -> bool:
    if len(tokens) < 20:
        return False
    n = config.repetition_ngram
    if len(tokens) >= n:
        grams = [tuple(tokens[index:index + n]) for index in range(len(tokens) - n + 1)]
        if len(set(grams)) / len(grams) < config.max_repetition_ratio:
            return True
    most_common = Counter(tokens).most_common(1)[0][1]
    return most_common / len(tokens) > config.dominant_token_ratio


def _looks_like_refusal(text: str) -> bool:
    head = _normalized_text(text)[:400]
    return bool(_REFUSAL_RE.search(head))


class DeterministicFilter:
    """Stateful, order-dependent filter for teacher outputs.

    Checks run in a fixed order: empty, too short, corrupted, refusal,
    repetition, exact duplicate, near duplicate (normalized word n-gram
    Jaccard) and benchmark contamination. Only kept outputs enter the
    duplicate state, so a rejected output never blocks a later clean one.
    """

    def __init__(
        self,
        *,
        benchmark_texts: Iterable[str] = (),
        config: Optional[FilterConfig] = None,
    ):
        self.config = config or FilterConfig()
        texts = tuple(benchmark_texts)
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("benchmark_texts must be strings")
        self._benchmark_texts = texts
        self._seen_exact: set[str] = set()
        self._seen_ngrams: List[frozenset[str]] = []
        self.accepted = 0
        self.rejected = 0
        self.rejection_counts: Dict[str, int] = {}

    def _is_near_duplicate(self, text: str) -> bool:
        ngrams = _ngram_hashes(text, self.config.near_duplicate_ngram)
        if not ngrams:
            return False
        for seen in self._seen_ngrams:
            smaller, larger = sorted((len(ngrams), len(seen)))
            if larger and smaller / larger < self.config.near_duplicate_jaccard:
                continue
            union = ngrams | seen
            if union and len(ngrams & seen) / len(union) >= self.config.near_duplicate_jaccard:
                return True
        return False

    def evaluate(self, output: str) -> FilterResult:
        if not isinstance(output, str):
            raise TypeError(f"teacher output must be text, got {type(output).__name__}")
        reasons: List[str] = []
        stripped = output.strip()
        if not stripped:
            reasons.append(REASON_EMPTY)
        else:
            tokens = _WORD_RE.findall(stripped.casefold())
            if len(tokens) < self.config.min_words:
                reasons.append(REASON_TOO_SHORT)
            if detect_corruption(stripped)["corrupted"]:
                reasons.append(REASON_CORRUPTED)
            if _looks_like_refusal(stripped):
                reasons.append(REASON_REFUSAL)
            if _is_repetitive(tokens, self.config):
                reasons.append(REASON_REPETITIVE)
            exact = _sha256_text(_normalized_text(stripped))
            if exact in self._seen_exact:
                reasons.append(REASON_EXACT_DUPLICATE)
            elif self._is_near_duplicate(stripped):
                reasons.append(REASON_NEAR_DUPLICATE)
            if self._benchmark_texts and check_contamination(
                [stripped], self._benchmark_texts, self.config.contamination_ngram
            ):
                reasons.append(REASON_CONTAMINATION)
        decision = "rejected" if reasons else "kept"
        if reasons:
            self.rejected += 1
            for reason in reasons:
                self.rejection_counts[reason] = self.rejection_counts.get(reason, 0) + 1
        else:
            self.accepted += 1
            self._seen_exact.add(_sha256_text(_normalized_text(stripped)))
            self._seen_ngrams.append(_ngram_hashes(stripped, self.config.near_duplicate_ngram))
        return FilterResult(decision=decision, reasons=tuple(reasons))


# ---------------------------------------------------------------------------
# Generation records
# ---------------------------------------------------------------------------


def validate_generation_record(record: Mapping[str, Any]) -> List[str]:
    """Validate a record beyond the catalog schema; return a list of problems."""
    if not isinstance(record, Mapping):
        return [f"record must be an object, got {type(record).__name__}"]
    problems = list(validate_teacher_generation_record(dict(record)))
    decision = record.get("filter_decision")
    reasons = record.get("filter_reasons")
    if not isinstance(reasons, list) or any(not isinstance(reason, str) for reason in reasons):
        problems.append("filter_reasons must be a list of strings")
        reasons = []
    if decision == "rejected" and not reasons:
        problems.append("rejected record must record at least one filter reason")
    if decision == "kept" and reasons:
        problems.append("kept record must not have filter reasons")
    if decision == "rejected" and "output" in record:
        problems.append("rejected record must not persist the teacher output")
    if decision == "kept":
        prompt = record.get("prompt")
        output = record.get("output")
        if not isinstance(prompt, str) or not prompt.strip():
            problems.append("kept record is missing the prompt text")
        elif _sha256_text(prompt) != record.get("prompt_sha256"):
            problems.append("prompt_sha256 does not match the prompt text")
        if not isinstance(output, str):
            problems.append("kept record is missing the teacher output")
        elif not output.strip():
            problems.append("kept record has an empty teacher output")
        elif _sha256_text(output) != record.get("output_sha256"):
            problems.append("output_sha256 does not match the teacher output")
    return problems


def build_generation_record(
    *,
    teacher_model_id: str,
    teacher_revision: str,
    prompt_entry: PromptEntry,
    generation_params: Mapping[str, Any],
    output: str,
    created_utc: str,
    license_review_ref: str,
    filter_result: FilterResult,
) -> Dict[str, Any]:
    """Build one provenance record, validated before it can be written."""
    if not isinstance(prompt_entry, PromptEntry):
        raise TypeError("prompt_entry must be a PromptEntry")
    if _sha256_text(prompt_entry.prompt) != prompt_entry.prompt_sha256:
        raise ValueError("prompt_entry.prompt_sha256 does not match its prompt text")
    if not isinstance(teacher_model_id, str) or not teacher_model_id.strip():
        raise ValueError("teacher_model_id is required")
    if not isinstance(teacher_revision, str) or not _REVISION_RE.fullmatch(teacher_revision):
        raise ValueError("teacher_revision must be a full 40-character lowercase commit sha")
    if not isinstance(output, str):
        raise TypeError("output must be text")
    if not isinstance(license_review_ref, str) or not license_review_ref.strip():
        raise ValueError("license_review_ref is required")
    if not isinstance(filter_result, FilterResult):
        raise TypeError("filter_result must be a FilterResult")
    if filter_result.decision not in ("kept", "rejected"):
        raise ValueError("filter decision must be 'kept' or 'rejected'")
    if filter_result.decision == "rejected" and not filter_result.reasons:
        raise ValueError("a rejected generation must carry at least one reason")
    if filter_result.decision == "kept" and filter_result.reasons:
        raise ValueError("a kept generation cannot carry rejection reasons")
    record: Dict[str, Any] = {
        "schema": GENERATION_RECORD_SCHEMA,
        "teacher_model_id": teacher_model_id,
        "teacher_revision": teacher_revision,
        "prompt_id": prompt_entry.prompt_id,
        "prompt_sha256": prompt_entry.prompt_sha256,
        "generation_params": normalize_generation_params(generation_params),
        "created_utc": _require_utc_timestamp(created_utc),
        "output_sha256": _sha256_text(output),
        "license_review_ref": license_review_ref,
        "filter_decision": filter_result.decision,
        "filter_reasons": list(filter_result.reasons),
        "domain_tags": list(prompt_entry.domain_tags),
        "source_uris": sorted({source.uri for source in prompt_entry.sources}),
    }
    if filter_result.decision == "kept":
        record["prompt"] = prompt_entry.prompt
        record["output"] = output
    problems = validate_generation_record(record)
    if problems:
        raise ValueError("invalid teacher generation record: " + "; ".join(problems))
    return record


def collect_generations(
    prompt_pool: PromptPool,
    generator: TeacherGenerator,
    *,
    teacher_model_id: str,
    teacher_revision: str,
    generation_params: Mapping[str, Any],
    created_utc: str,
    license_review_ref: str,
    output_filter: Optional[DeterministicFilter] = None,
) -> List[Dict[str, Any]]:
    """Generate one filtered, provenance-validated record per prompt.

    Prompts are processed in the pool's deterministic order. A generator
    error aborts the run; nothing is fabricated or silently skipped.
    """
    params = normalize_generation_params(generation_params)
    active_filter = output_filter or DeterministicFilter()
    records: List[Dict[str, Any]] = []
    for entry in prompt_pool:
        output = generator.generate(entry.prompt, params)
        if not isinstance(output, str):
            raise TypeError(
                f"generator returned {type(output).__name__} for prompt {entry.prompt_id}, expected text"
            )
        result = active_filter.evaluate(output)
        records.append(
            build_generation_record(
                teacher_model_id=teacher_model_id,
                teacher_revision=teacher_revision,
                prompt_entry=entry,
                generation_params=params,
                output=output,
                created_utc=created_utc,
                license_review_ref=license_review_ref,
                filter_result=result,
            )
        )
    return records


# ---------------------------------------------------------------------------
# JSONL artifacts and dataset manifest
# ---------------------------------------------------------------------------


def _record_lines(records: Iterable[Mapping[str, Any]]) -> List[str]:
    return [canonical_json_bytes(dict(record)).decode("utf-8") for record in records]


def _atomic_write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = text.encode("utf-8")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return _sha256_bytes(payload)


def write_generation_records_jsonl(path: str | Path, records: Sequence[Mapping[str, Any]]) -> str:
    """Write every generation record (kept and rejected) and return its SHA-256."""
    validated: List[Dict[str, Any]] = []
    for index, record in enumerate(records):
        problems = validate_generation_record(record)
        if problems:
            raise ValueError(f"record[{index}] is invalid: " + "; ".join(problems))
        validated.append(dict(record))
    lines = _record_lines(validated)
    text = "".join(line + "\n" for line in lines)
    return _atomic_write_text(Path(path), text)


def write_demonstrations_jsonl(
    path: str | Path, records: Sequence[Mapping[str, Any]]
) -> str:
    """Write kept demonstrations (prompt + output) in input order; return SHA-256."""
    kept: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        problems = validate_generation_record(record)
        if problems:
            raise ValueError(f"record[{index}] is invalid: " + "; ".join(problems))
        if record.get("filter_decision") != "kept":
            continue
        prompt_id = str(record["prompt_id"])
        if prompt_id in seen:
            raise ValueError(f"duplicate kept prompt_id in demonstrations: {prompt_id}")
        seen.add(prompt_id)
        kept.append(
            {
                "schema": GENERATION_RECORD_SCHEMA,
                "prompt_id": prompt_id,
                "prompt": record["prompt"],
                "prompt_sha256": record["prompt_sha256"],
                "output": record["output"],
                "output_sha256": record["output_sha256"],
                "teacher_model_id": record["teacher_model_id"],
                "teacher_revision": record["teacher_revision"],
                "generation_params": record["generation_params"],
                "created_utc": record["created_utc"],
                "license_review_ref": record["license_review_ref"],
                "domain_tags": record["domain_tags"],
                "source_uris": record["source_uris"],
            }
        )
    text = "".join(line + "\n" for line in _record_lines(kept))
    return _atomic_write_text(Path(path), text)


def read_demonstrations_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """Read and re-validate demonstrations written by :func:`write_demonstrations_jsonl`."""
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"demonstrations file not found: {source}")
    records: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}:{line_number} is not valid JSON: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{source}:{line_number} is not a JSON object")
        problems = validate_generation_record({**record, "filter_reasons": [], "filter_decision": "kept"})
        # A demonstration carries no filter fields; validate its kept invariants.
        prompt_id = record.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            problems.append("prompt_id must be a non-empty string")
        elif prompt_id in seen:
            problems.append(f"duplicate prompt_id {prompt_id!r}")
        if _sha256_text(str(record.get("prompt", ""))) != record.get("prompt_sha256"):
            problems.append("prompt_sha256 does not match the prompt text")
        if _sha256_text(str(record.get("output", ""))) != record.get("output_sha256"):
            problems.append("output_sha256 does not match the output text")
        if problems:
            raise ValueError(f"{source}:{line_number} is not a valid demonstration: " + "; ".join(problems))
        if isinstance(prompt_id, str) and prompt_id:
            seen.add(prompt_id)
        records.append(record)
    return records


def _source_digests(prompt_pool: PromptPool) -> Dict[str, Dict[str, str]]:
    """Per-source content digest over the prompts drawn from that source."""
    per_source: Dict[str, List[Dict[str, str]]] = {}
    licenses: Dict[str, str] = {}
    for entry in prompt_pool:
        for source in entry.sources:
            per_source.setdefault(source.uri, []).append(
                {"prompt_id": entry.prompt_id, "prompt_sha256": entry.prompt_sha256}
            )
            licenses[source.uri] = source.license
    return {
        uri: {
            "license": licenses[uri],
            "sha256": _sha256_bytes(
                canonical_json_bytes({"uri": uri, "prompts": sorted(per_source[uri], key=lambda item: item["prompt_id"])})
            ),
        }
        for uri in sorted(per_source)
    }


def write_distillation_artifacts(
    output_dir: str | Path,
    *,
    prompt_pool: PromptPool,
    records: Sequence[Mapping[str, Any]],
    teacher_model_id: str,
    teacher_revision: str,
    license_review_ref: str,
    dataset_id: str,
    revision: Optional[str] = None,
    benchmark_ngram: int = DEFAULT_CONTAMINATION_NGRAM,
) -> Dict[str, Any]:
    """Write records, demonstrations, summary and a manifest; return the summary.

    The manifest goes through :func:`ml.data.soren_dataset_manifest.build_manifest`
    and :func:`~ml.data.soren_dataset_manifest.write_manifest`; teacher
    provenance (model id, revision and license review reference) is hashed into
    its license matrix. ``revision`` defaults to the demonstrations SHA-256, an
    immutable content identity.
    """
    destination = Path(output_dir)
    if len(prompt_pool) == 0:
        raise ValueError("cannot write a distillation manifest from an empty prompt pool")
    if not isinstance(teacher_model_id, str) or not teacher_model_id.strip():
        raise ValueError("teacher_model_id is required")
    if not isinstance(teacher_revision, str) or not _REVISION_RE.fullmatch(teacher_revision):
        raise ValueError("teacher_revision must be a full 40-character lowercase commit sha")
    if not isinstance(license_review_ref, str) or not license_review_ref.strip():
        raise ValueError("license_review_ref is required")
    entries = prompt_pool.by_id()
    clean_records: List[Dict[str, Any]] = []
    for index, record in enumerate(records):
        problems = validate_generation_record(record)
        if problems:
            raise ValueError(f"record[{index}] is invalid: " + "; ".join(problems))
        entry = entries.get(str(record.get("prompt_id") or ""))
        if entry is None:
            raise ValueError(f"record[{index}] prompt_id is not in the prompt pool")
        if record.get("prompt_sha256") != entry.prompt_sha256:
            raise ValueError(f"record[{index}] prompt_sha256 does not match the prompt pool")
        clean_records.append(dict(record))

    kept = [record for record in clean_records if record["filter_decision"] == "kept"]
    records_path = destination / "generation_records.jsonl"
    demonstrations_path = destination / "demonstrations.jsonl"
    records_sha256 = write_generation_records_jsonl(records_path, clean_records)
    demonstrations_sha256 = write_demonstrations_jsonl(demonstrations_path, clean_records)

    rejection_counts: Dict[str, int] = {}
    for record in clean_records:
        for reason in record.get("filter_reasons", []):
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1

    source_digests = _source_digests(prompt_pool)
    sources = [
        {"uri": uri, "license": info["license"], "sha256": info["sha256"]}
        for uri, info in source_digests.items()
    ]
    token_counts: Dict[str, int] = {}
    for record in kept:
        count = len(_WORD_RE.findall(record["output"]))
        for domain in record.get("domain_tags") or ["unattributed"]:
            token_counts[domain] = token_counts.get(domain, 0) + count

    contaminated = sum(
        1 for record in clean_records if REASON_CONTAMINATION in record.get("filter_reasons", [])
    )
    prompt_pool_sha256 = prompt_pool.sha256()
    dedup_report = {
        "schema": "soren.distillation_dedup_report.v1",
        "prompt_pool_sha256": prompt_pool_sha256,
        "prompts": len(prompt_pool),
        "records_total": len(clean_records),
        "kept": len(kept),
        "rejected": len(clean_records) - len(kept),
        "rejection_reasons": {reason: rejection_counts[reason] for reason in sorted(rejection_counts)},
        "near_duplicate_ngram": DEFAULT_NEAR_DUP_NGRAM,
        "near_duplicate_jaccard": DEFAULT_NEAR_DUP_JACCARD,
        "demonstrations_sha256": demonstrations_sha256,
        "generation_records_sha256": records_sha256,
    }
    contamination_report = {
        "schema": "soren.distillation_contamination_report.v1",
        "ngram_size": benchmark_ngram,
        "contaminated_outputs": contaminated,
        "clean": contaminated == 0,
    }
    license_matrix = {
        "schema": "soren.distillation_license_matrix.v1",
        "teacher": {
            "model_id": teacher_model_id,
            "revision": teacher_revision,
            "license_review_ref": license_review_ref,
        },
        "source_licenses": {uri: info["license"] for uri, info in source_digests.items()},
        "teacher_outputs_are_training_data_only": True,
    }
    resolved_revision = revision or demonstrations_sha256
    manifest = build_manifest(
        sources,
        {"train": len(kept), "validation": 0, "test": 0, "challenge": 0},
        dedup_report,
        contamination_report,
        token_counts,
        license_matrix,
        dataset_id=dataset_id,
        revision=resolved_revision,
    )
    manifest_path = destination / "dataset_manifest.json"
    dataset_manifest_sha256 = write_manifest(manifest_path, manifest)
    if dataset_manifest_sha256 != manifest_sha256(manifest):  # pragma: no cover - write_manifest verifies
        raise DistillationError("dataset manifest digest changed after writing")

    summary: Dict[str, Any] = {
        "schema": DISTILLATION_SUMMARY_SCHEMA,
        "teacher": {
            "model_id": teacher_model_id,
            "revision": teacher_revision,
            "license_review_ref": license_review_ref,
        },
        "dataset_id": dataset_id,
        "revision": resolved_revision,
        "prompt_pool_sha256": prompt_pool_sha256,
        "prompts": len(prompt_pool),
        "records": len(clean_records),
        "kept": len(kept),
        "rejected": len(clean_records) - len(kept),
        "rejection_reasons": {reason: rejection_counts[reason] for reason in sorted(rejection_counts)},
        "demonstrations_sha256": demonstrations_sha256,
        "generation_records_sha256": records_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "paths": {
            "demonstrations": str(demonstrations_path),
            "generation_records": str(records_path),
            "dataset_manifest": str(manifest_path),
        },
    }
    _atomic_write_text(
        destination / "distillation_summary.json",
        canonical_json_bytes(summary).decode("utf-8"),
    )
    return summary
