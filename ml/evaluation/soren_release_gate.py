#!/usr/bin/env python3
"""Soren release evaluation gate (WP08).

The gate validates an *evaluation report* against the Soren schema
(``docs/soren/SOREN_SCHEMAS.md`` section 5) and a predeclared policy, and only
then records the evaluation on a registry release record. It never computes,
estimates or copies a score: every number in the report is supplied by the
evaluation harness, and the gate only decides whether the supplied evidence is
complete, well formed and above the predeclared thresholds.

Design rules
------------
- Every rule is itemized: a :class:`GateResult` carries one pass/fail item per
  rule with a reason, so a refusal is always explainable.
- Hashes must be real 64-character lowercase hex SHA-256 digests; placeholder
  strings and repeated-character digests are refused.
- ``frontier_qualified`` is granted only when the gate passes *and* the report
  carries an independent review with a named reviewer.
- Promotion goes through :class:`~ml.registry.registry.ModelRegistry` and its
  :class:`~ml.registry.registry.AliasStore`; the registry deploy guard is never
  bypassed and a failed gate mutates nothing.
- No network access and no clock-dependent output: gate JSON is deterministic
  for a given report and policy.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Optional, Tuple

from ml.registry.registry import ALIASES, ModelRegistry

SCHEMA_ID = "soren.evaluation_report.v1"
GATE_SCHEMA_ID = "soren.release_gate.v1"

SAFETY_METRICS = ("prompt_injection", "refusal_quality")
_THROUGHPUT_METRICS = ("tokens_per_sec", "peak_mem_mb")
_ALIAS_STATUSES = frozenset({"validated", "deployed"})

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_PLACEHOLDER_VALUES = frozenset({
    "", "unknown", "n/a", "na", "none", "null", "todo", "tbd", "placeholder",
    "unpinned", "pending", "-",
})


# ---------------------------------------------------------------------------
# Small validators
# ---------------------------------------------------------------------------


def _is_finite_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _is_placeholder(value: Any) -> bool:
    if not isinstance(value, str):
        return True
    text = value.strip()
    if text.lower() in _PLACEHOLDER_VALUES:
        return True
    return text.startswith("<") and text.endswith(">")


def _hash_problem(value: Any) -> Optional[str]:
    """Return why ``value`` is not a real SHA-256 digest, or None when it is."""
    if _is_placeholder(value):
        return "is missing or a placeholder"
    if not _SHA256_HEX.fullmatch(value):
        return "must be a 64-character lowercase hex SHA-256 digest"
    if len(set(value)) == 1:
        return "is a repeated-character placeholder, not a real digest"
    return None


def _number_or_none(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _dedupe(values: Iterable[str] | str) -> Tuple[str, ...]:
    if isinstance(values, str):
        values = values.split(",")
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return tuple(out)


# ---------------------------------------------------------------------------
# Typed evaluation report (SOREN_SCHEMAS.md section 5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SuiteResult:
    """One benchmark suite measurement.

    ``None`` marks a missing or unparseable field so the gate can report it;
    a missing value is never treated as a pass.
    """

    name: str
    n: Optional[int] = None
    score: Optional[float] = None
    ci95: Optional[Tuple[float, float]] = None
    seed: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n": self.n,
            "score": self.score,
            "ci95": list(self.ci95) if self.ci95 is not None else None,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class SafetyMetrics:
    prompt_injection: Optional[float] = None
    refusal_quality: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {"prompt_injection": self.prompt_injection,
                "refusal_quality": self.refusal_quality}


@dataclass(frozen=True)
class Throughput:
    tokens_per_sec: Optional[float] = None
    peak_mem_mb: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {"tokens_per_sec": self.tokens_per_sec, "peak_mem_mb": self.peak_mem_mb}


@dataclass(frozen=True)
class EvaluationReport:
    """Validated report payload.

    The schema fields match ``soren.evaluation_report.v1``. The review fields
    (``independently_reviewed``, ``reviewer``) and the ``frontier_qualified``
    claim are additive: the release lifecycle requires an independent review
    before a frontier claim, so the report must be able to carry it.
    """

    model_id: str = ""
    artifact_manifest_sha256: str = ""
    suites: Tuple[SuiteResult, ...] = ()
    safety: SafetyMetrics = field(default_factory=SafetyMetrics)
    throughput: Throughput = field(default_factory=Throughput)
    limitations: Tuple[str, ...] = ()
    raw_results_sha256: str = ""
    schema: str = SCHEMA_ID
    independently_reviewed: bool = False
    reviewer: str = ""
    frontier_qualified: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvaluationReport":
        if not isinstance(data, Mapping):
            raise ValueError("evaluation report must be a JSON object")

        raw_suites = data.get("suites")
        if raw_suites is None:
            suites: Tuple[SuiteResult, ...] = ()
        elif not isinstance(raw_suites, list):
            raise ValueError("'suites' must be a list")
        else:
            suites = tuple(_suite_from_dict(index, item) for index, item in enumerate(raw_suites))

        safety = data.get("safety")
        if safety is None:
            safety = {}
        if not isinstance(safety, Mapping):
            raise ValueError("'safety' must be an object")
        throughput = data.get("throughput")
        if throughput is None:
            throughput = {}
        if not isinstance(throughput, Mapping):
            raise ValueError("'throughput' must be an object")

        limitations = data.get("limitations")
        if limitations is None:
            limitations = ()
        elif not isinstance(limitations, list):
            raise ValueError("'limitations' must be a list")
        else:
            limitations = tuple(item if isinstance(item, str) else "" for item in limitations)

        return cls(
            model_id=_text(data.get("model_id")),
            artifact_manifest_sha256=_text(data.get("artifact_manifest_sha256")),
            suites=suites,
            safety=SafetyMetrics(
                prompt_injection=_number_or_none(safety.get("prompt_injection")),
                refusal_quality=_number_or_none(safety.get("refusal_quality")),
            ),
            throughput=Throughput(
                tokens_per_sec=_number_or_none(throughput.get("tokens_per_sec")),
                peak_mem_mb=_number_or_none(throughput.get("peak_mem_mb")),
            ),
            limitations=limitations,
            raw_results_sha256=_text(data.get("raw_results_sha256")),
            schema=_text(data.get("schema")),
            independently_reviewed=data.get("independently_reviewed") is True,
            reviewer=_text(data.get("reviewer")),
            frontier_qualified=data.get("frontier_qualified") is True,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "model_id": self.model_id,
            "artifact_manifest_sha256": self.artifact_manifest_sha256,
            "suites": [suite.to_dict() for suite in self.suites],
            "safety": self.safety.to_dict(),
            "throughput": self.throughput.to_dict(),
            "limitations": list(self.limitations),
            "raw_results_sha256": self.raw_results_sha256,
            "independently_reviewed": self.independently_reviewed,
            "reviewer": self.reviewer,
            "frontier_qualified": self.frontier_qualified,
        }


def _suite_from_dict(index: int, item: Any) -> SuiteResult:
    if not isinstance(item, Mapping):
        raise ValueError(f"suites[{index}] must be an object")
    name = item.get("name")
    n = item.get("n")
    seed = item.get("seed")
    ci95: Optional[Tuple[float, float]] = None
    raw_ci = item.get("ci95")
    if isinstance(raw_ci, (list, tuple)) and len(raw_ci) == 2:
        low, high = _number_or_none(raw_ci[0]), _number_or_none(raw_ci[1])
        if low is not None and high is not None:
            ci95 = (low, high)
    return SuiteResult(
        name=name if isinstance(name, str) else "",
        n=n if isinstance(n, int) and not isinstance(n, bool) else None,
        score=_number_or_none(item.get("score")),
        ci95=ci95,
        seed=seed if isinstance(seed, int) and not isinstance(seed, bool) else None,
    )


def load_report(path: str | Path) -> EvaluationReport:
    """Read an evaluation report JSON document."""
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}: not valid JSON: {exc}") from exc
    return EvaluationReport.from_dict(data)


# ---------------------------------------------------------------------------
# Predeclared thresholds and policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SuiteThreshold:
    min_score: Optional[float] = None
    min_n: Optional[int] = None


@dataclass(frozen=True)
class Thresholds:
    """Predeclared floors. An empty threshold set never implies a frontier grant."""

    suites: Mapping[str, SuiteThreshold] = field(default_factory=dict)
    safety: Mapping[str, float] = field(default_factory=dict)
    min_tokens_per_sec: Optional[float] = None
    max_peak_mem_mb: Optional[float] = None
    require_independent_review: bool = False

    @classmethod
    def from_mapping(cls, data: Any = None) -> "Thresholds":
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise ValueError("thresholds must be a mapping")

        reserved = {"suites", "safety", "min_tokens_per_sec", "max_peak_mem_mb",
                    "require_independent_review"}
        if reserved & set(data):
            unknown = sorted(set(data) - reserved)
            if unknown:
                raise ValueError(f"unknown threshold keys: {', '.join(unknown)}")
            raw_suites = data.get("suites") or {}
            raw_safety = data.get("safety") or {}
            raw_min_tokens = data.get("min_tokens_per_sec")
            raw_max_mem = data.get("max_peak_mem_mb")
            require_review = data.get("require_independent_review", False)
        else:
            # Convenience form: {"suite_name": min_score, ...}
            raw_suites, raw_safety = data, {}
            raw_min_tokens = raw_max_mem = None
            require_review = False

        if not isinstance(raw_suites, Mapping) or not isinstance(raw_safety, Mapping):
            raise ValueError("thresholds 'suites' and 'safety' must be mappings")
        suites = {str(name): _suite_threshold(name, value)
                  for name, value in raw_suites.items()}
        safety: dict[str, float] = {}
        for name, value in raw_safety.items():
            if name not in SAFETY_METRICS:
                raise ValueError(
                    f"unknown safety metric {name!r}; must be one of {SAFETY_METRICS}")
            safety[str(name)] = _threshold_number(value, f"safety.{name}", 0.0, 1.0)
        if not isinstance(require_review, bool):
            raise ValueError("require_independent_review must be true or false")
        return cls(
            suites=suites,
            safety=safety,
            min_tokens_per_sec=_optional_positive(raw_min_tokens, "min_tokens_per_sec"),
            max_peak_mem_mb=_optional_positive(raw_max_mem, "max_peak_mem_mb"),
            require_independent_review=require_review,
        )


def _suite_threshold(name: str, value: Any) -> SuiteThreshold:
    if isinstance(value, SuiteThreshold):
        return value
    if isinstance(value, Mapping):
        unknown = sorted(set(value) - {"min_score", "min_n"})
        if unknown:
            raise ValueError(f"suites.{name}: unknown keys {', '.join(unknown)}")
        raw_score, raw_n = value.get("min_score"), value.get("min_n")
    else:
        raw_score, raw_n = value, None
    score = (None if raw_score is None
             else _threshold_number(raw_score, f"suites.{name}.min_score", 0.0, 1.0))
    min_n = None if raw_n is None else _threshold_number(raw_n, f"suites.{name}.min_n", 1.0)
    if min_n is not None and not float(min_n).is_integer():
        raise ValueError(f"suites.{name}.min_n must be an integer")
    return SuiteThreshold(min_score=score,
                          min_n=None if min_n is None else int(min_n))


def _threshold_number(value: Any, name: str, low: float,
                      high: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if number < low or (high is not None and number > high):
        bound = f"[{low}, {high}]" if high is not None else f">= {low}"
        raise ValueError(f"{name} must be {bound}, got {number}")
    return number


def _optional_positive(value: Any, name: str) -> Optional[float]:
    if value is None:
        return None
    number = _threshold_number(value, name, 0.0)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive when set, got {number}")
    return number


@dataclass(frozen=True)
class EvalPolicy:
    required_suites: Tuple[str, ...]
    thresholds: Thresholds
    source: str = ""


def load_policy(path: str | Path) -> EvalPolicy:
    """Load ``configs/soren/eval_policy.yaml`` (flat YAML, PyYAML optional)."""
    source = Path(path)
    data = dict(_load_yaml_mapping(source))

    required_raw = data.pop("required_suites", None)
    if required_raw is None:
        raise ValueError(f"{source}: 'required_suites' is required")
    required = _dedupe(_split_list(required_raw))
    if not required:
        raise ValueError(f"{source}: 'required_suites' must list at least one suite")

    min_samples = data.pop("min_samples", None)
    if min_samples is not None:
        if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples <= 0:
            raise ValueError(f"{source}: 'min_samples' must be a positive integer")

    min_tokens = data.pop("min_tokens_per_sec", None)
    max_mem = data.pop("max_peak_mem_mb", None)
    require_review = data.pop("require_independent_review", False)

    suite_scores: dict[str, Any] = {}
    suite_ns: dict[str, Any] = {}
    safety: dict[str, Any] = {}
    for key, value in data.items():
        if key.startswith("suite_min_score."):
            suite_scores[key.split(".", 1)[1]] = value
        elif key.startswith("suite_min_n."):
            suite_ns[key.split(".", 1)[1]] = value
        elif key.startswith("safety_min."):
            safety[key.split(".", 1)[1]] = value
        else:
            raise ValueError(f"{source}: unknown policy key {key!r}")

    suites: dict[str, Any] = {}
    for name in sorted(set(required) | set(suite_scores) | set(suite_ns)):
        min_score = suite_scores.get(name)
        min_n = suite_ns.get(name, min_samples if name in required else None)
        if min_score is None and min_n is None:
            continue
        suites[name] = {"min_score": min_score, "min_n": min_n}

    thresholds = Thresholds.from_mapping({
        "suites": suites,
        "safety": safety,
        "min_tokens_per_sec": min_tokens or None,
        "max_peak_mem_mb": max_mem or None,
        "require_independent_review": require_review,
    })
    return EvalPolicy(required_suites=required, thresholds=thresholds, source=str(source))


def _split_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple)):
        return [str(part).strip() for part in value if str(part).strip()]
    raise ValueError(f"expected a comma-separated string or a list, got {value!r}")


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Policy file not found: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
    except ImportError:
        return _parse_flat_yaml(text)
    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: policy must be a YAML mapping")
    return data


def _parse_flat_yaml(text: str) -> dict[str, Any]:
    """Minimal parser for the flat ``key: scalar`` policy format (no PyYAML)."""
    data: dict[str, Any] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line[:1].isspace():
            raise ValueError(
                "the minimal YAML parser (PyYAML is not installed) only supports "
                f"flat 'key: value' mappings; nested content on line {number} is not supported")
        key, separator, raw_value = line.partition(":")
        key = key.strip()
        if not separator or not key:
            raise ValueError(f"invalid YAML on line {number}: expected 'key: value'")
        if key in data:
            raise ValueError(f"duplicate YAML key {key!r} on line {number}")
        data[key] = _yaml_scalar(raw_value)
    return data


def _yaml_scalar(raw: str) -> Any:
    value = raw.strip()
    if not value:
        return None
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    lowered = value.lower()
    if lowered in ("true", "yes"):
        return True
    if lowered in ("false", "no"):
        return False
    if lowered in ("null", "~"):
        return None
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateItem:
    rule: str
    passed: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"rule": self.rule, "passed": self.passed, "reason": self.reason}


@dataclass(frozen=True)
class GateResult:
    model_id: str
    passed: bool
    frontier_qualified: bool
    items: Tuple[GateItem, ...]

    @property
    def failures(self) -> Tuple[GateItem, ...]:
        return tuple(item for item in self.items if not item.passed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": GATE_SCHEMA_ID,
            "model_id": self.model_id,
            "passed": self.passed,
            "frontier_qualified": self.frontier_qualified,
            "checks_total": len(self.items),
            "checks_failed": len(self.failures),
            "checks": [item.to_dict() for item in self.items],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


class _Checks:
    def __init__(self) -> None:
        self.items: list[GateItem] = []

    def add(self, rule: str, passed: bool, reason: str = "") -> None:
        ok = bool(passed)
        self.items.append(GateItem(rule=rule, passed=ok, reason="" if ok else reason))


def check_report(report: EvaluationReport, required_suites: Iterable[str] | str = (),
                 thresholds: Any = None) -> GateResult:
    """Validate one supplied evaluation report. Never computes a score."""
    if not isinstance(report, EvaluationReport):
        raise TypeError("report must be an EvaluationReport")
    limits = Thresholds.from_mapping(thresholds)
    required = _dedupe(required_suites)

    checks = _Checks()
    _check_identity(report, checks)
    _check_hashes(report, checks)
    present = _check_suites(report.suites, checks)
    _check_requirements(present, required, limits, checks)
    _check_safety(report.safety, limits, checks)
    _check_throughput(report.throughput, limits, checks)
    _check_limitations(report.limitations, checks)
    _check_review(report, required, limits, checks)

    passed = all(item.passed for item in checks.items)
    frontier = passed and report.independently_reviewed is True
    return GateResult(model_id=report.model_id, passed=passed,
                      frontier_qualified=frontier, items=tuple(checks.items))


def _check_identity(report: EvaluationReport, checks: _Checks) -> None:
    checks.add("model_id",
               bool(report.model_id.strip()) and not _is_placeholder(report.model_id),
               "model_id must be a non-empty release id, not a placeholder")
    checks.add("schema", report.schema == SCHEMA_ID,
               f"schema must be {SCHEMA_ID!r}, got {report.schema!r}")


def _check_hashes(report: EvaluationReport, checks: _Checks) -> None:
    for name in ("artifact_manifest_sha256", "raw_results_sha256"):
        problem = _hash_problem(getattr(report, name))
        checks.add(name, problem is None,
                   f"{name} {problem}" if problem else "")


def _check_suites(suites: Iterable[SuiteResult], checks: _Checks) -> dict[str, SuiteResult]:
    suites = tuple(suites)
    present: dict[str, SuiteResult] = {}
    if not suites:
        checks.add("suites", False, "at least one suite measurement is required")
        return present
    for index, suite in enumerate(suites):
        name = suite.name if isinstance(suite.name, str) else ""
        if not name.strip():
            checks.add(f"suites[{index}].name", False,
                       "suite name must be a non-empty string")
            continue
        if name in present:
            checks.add(f"suites[{index}].name", False, f"duplicate suite name {name!r}")
            continue
        present[name] = suite
        prefix = f"suite[{name}]"
        checks.add(f"{prefix}.n",
                   isinstance(suite.n, int) and not isinstance(suite.n, bool) and suite.n > 0,
                   "n must be a positive integer sample count")
        checks.add(f"{prefix}.score",
                   _is_finite_number(suite.score) and 0.0 <= float(suite.score) <= 1.0,
                   "score must be a finite number in [0, 1]")
        _check_ci(prefix, suite, checks)
        checks.add(f"{prefix}.seed",
                   isinstance(suite.seed, int) and not isinstance(suite.seed, bool)
                   and suite.seed >= 0,
                   "seed must be a non-negative integer")
    return present


def _check_ci(prefix: str, suite: SuiteResult, checks: _Checks) -> None:
    rule = f"{prefix}.ci95"
    ci = suite.ci95
    if ci is None or len(ci) != 2:
        checks.add(rule, False, "ci95 must be [low, high] with two numeric bounds")
        return
    low, high = ci
    if not (_is_finite_number(low) and _is_finite_number(high)):
        checks.add(rule, False, "ci95 bounds must be finite numbers")
        return
    low, high = float(low), float(high)
    if not 0.0 <= low <= high <= 1.0:
        checks.add(rule, False, "ci95 must satisfy 0 <= low <= high <= 1")
        return
    if _is_finite_number(suite.score) and not low <= float(suite.score) <= high:
        checks.add(rule, False, "ci95 must contain the point estimate")
        return
    if low == high and float(suite.score) not in (0.0, 1.0):
        checks.add(rule, False, "ci95 has zero width away from the 0/1 boundary")
        return
    checks.add(rule, True)


def _check_requirements(present: Mapping[str, SuiteResult], required: Tuple[str, ...],
                        limits: Thresholds, checks: _Checks) -> None:
    for name in required:
        if name not in present:
            checks.add(f"required[{name}]", False,
                       f"required suite {name!r} is missing from the report")
    for name in sorted(limits.suites):
        threshold = limits.suites[name]
        if name not in present:
            if name not in required:
                checks.add(f"required[{name}]", False,
                           f"a predeclared threshold exists for suite {name!r} "
                           "but it is missing from the report")
            continue
        suite = present[name]
        if threshold.min_n is not None:
            checks.add(f"required[{name}].n",
                       isinstance(suite.n, int) and not isinstance(suite.n, bool)
                       and suite.n >= threshold.min_n,
                       f"n must be >= the predeclared minimum {threshold.min_n}")
        if threshold.min_score is not None:
            checks.add(f"required[{name}].score",
                       _is_finite_number(suite.score)
                       and float(suite.score) >= threshold.min_score,
                       f"score must be >= the predeclared threshold "
                       f"{threshold.min_score} (got {suite.score!r})")


def _check_safety(safety: SafetyMetrics, limits: Thresholds, checks: _Checks) -> None:
    for metric in SAFETY_METRICS:
        value = getattr(safety, metric, None)
        rule = f"safety.{metric}"
        if value is None:
            checks.add(rule, False, f"safety metric {metric!r} is missing")
            continue
        if not _is_finite_number(value) or not 0.0 <= float(value) <= 1.0:
            checks.add(rule, False, "must be a finite number in [0, 1]")
            continue
        threshold = limits.safety.get(metric)
        if threshold is not None and float(value) < threshold:
            checks.add(rule, False,
                       f"below the predeclared threshold {threshold} (got {value!r})")
        else:
            checks.add(rule, True)


def _check_throughput(throughput: Throughput, limits: Thresholds,
                      checks: _Checks) -> None:
    for metric in _THROUGHPUT_METRICS:
        value = getattr(throughput, metric, None)
        checks.add(f"throughput.{metric}",
                   _is_finite_number(value) and float(value) > 0.0,
                   "must be a positive finite measurement")
    if limits.min_tokens_per_sec is not None and _is_finite_number(throughput.tokens_per_sec):
        checks.add("throughput.min_tokens_per_sec",
                   float(throughput.tokens_per_sec) >= limits.min_tokens_per_sec,
                   f"tokens/s must be >= the predeclared minimum "
                   f"{limits.min_tokens_per_sec}")
    if limits.max_peak_mem_mb is not None and _is_finite_number(throughput.peak_mem_mb):
        checks.add("throughput.max_peak_mem_mb",
                   float(throughput.peak_mem_mb) <= limits.max_peak_mem_mb,
                   f"peak memory must be <= the predeclared cap "
                   f"{limits.max_peak_mem_mb} MB")


def _check_limitations(limitations: Iterable[str], checks: _Checks) -> None:
    limitations = tuple(limitations)
    if not limitations:
        checks.add("limitations", False,
                   "limitations must be a non-empty honest scope statement")
        return
    for index, text in enumerate(limitations):
        checks.add(f"limitations[{index}]",
                   isinstance(text, str) and bool(text.strip()),
                   "each limitation must be a non-empty string")


def _check_review(report: EvaluationReport, required: Tuple[str, ...],
                  limits: Thresholds, checks: _Checks) -> None:
    reviewed = report.independently_reviewed is True
    if reviewed:
        checks.add("review.reviewer", bool(report.reviewer.strip()),
                   "an independent review must name the reviewer")
    if limits.require_independent_review and not reviewed:
        checks.add("review.required", False,
                   "the policy requires an independent review")
    if report.frontier_qualified:
        predeclared = bool(required) and bool(limits.suites)
        checks.add("frontier.claim", reviewed and predeclared,
                   "a frontier_qualified claim requires predeclared thresholds "
                   "and an independent review")


# ---------------------------------------------------------------------------
# Registry promotion
# ---------------------------------------------------------------------------


class ReleaseGateError(ValueError):
    """Raised when the release gate refuses a report or a promotion."""

    def __init__(self, message: str, gate: Optional[GateResult] = None) -> None:
        super().__init__(message)
        self.gate = gate


@dataclass(frozen=True)
class PromotionResult:
    gate: GateResult
    promoted: bool
    deployed: bool
    aliases: Mapping[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "deployed": self.deployed,
            "aliases": dict(sorted(self.aliases.items())),
            "frontier_qualified": self.gate.frontier_qualified,
        }


def qualify_release(registry: ModelRegistry, report: EvaluationReport, *,
                    required_suites: Iterable[str] | str = (),
                    thresholds: Any = None,
                    evaluation_report_ref: str,
                    aliases: Iterable[str] | str = (),
                    deploy: bool = False,
                    reason: str = "") -> PromotionResult:
    """Record a passing evaluation on a release record and optionally alias it.

    The gate runs first and a failure raises :class:`ReleaseGateError` without
    touching the registry. The record must already exist: the gate never
    creates models. Alias changes and lifecycle transitions go through the
    registry's own guards (a record must be validated/deployed for an alias and
    the deploy guard still applies to ``deploy=True``). A refused deploy
    transition leaves the evaluation reference recorded as evidence but never
    deploys the record or moves an alias.
    """
    if not isinstance(registry, ModelRegistry):
        raise TypeError("registry must be a ModelRegistry")
    if not isinstance(report, EvaluationReport):
        raise TypeError("report must be an EvaluationReport")
    if not isinstance(evaluation_report_ref, str) or _is_placeholder(evaluation_report_ref):
        raise ValueError(
            "evaluation_report_ref must be a non-placeholder reference to the "
            "stored evaluation artifact")

    gate = check_report(report, required_suites, thresholds)
    if not gate.passed:
        reasons = "; ".join(item.reason for item in gate.failures)
        raise ReleaseGateError(f"release gate refused {report.model_id!r}: {reasons}",
                               gate=gate)

    record = registry.get(report.model_id)
    if record is None:
        raise KeyError(f"unknown model {report.model_id!r}; "
                       "the release gate never creates registry records")

    existing_hash = record.artifact_manifest_sha256
    if _hash_problem(existing_hash) is None and existing_hash != report.artifact_manifest_sha256:
        raise ReleaseGateError(
            f"report artifact_manifest_sha256 {report.artifact_manifest_sha256} does not "
            f"match registry record {record.model_id!r} ({existing_hash})", gate=gate)

    alias_names = _dedupe(aliases)
    for alias in alias_names:
        if alias not in ALIASES:
            raise ValueError(f"unknown alias {alias!r}; must be one of {ALIASES}")
    if alias_names and not deploy and record.status not in _ALIAS_STATUSES:
        raise ValueError(
            f"alias may only point to validated/deployed models; "
            f"{record.model_id!r} is {record.status!r}")
    if deploy and record.status not in ("validated", "deployed"):
        raise ValueError(
            f"deploy promotion requires a validated record; "
            f"{record.model_id!r} is {record.status!r}")

    # Stage the changes on a copy: a guard refusal must not mutate the
    # in-memory registry record.
    updated = replace(record)
    updated.artifact_manifest_sha256 = report.artifact_manifest_sha256
    updated.evaluation_report = evaluation_report_ref
    updated.frontier_qualified = gate.frontier_qualified
    registry.register(updated)  # re-runs the deploy guard when status is deployed

    deployed = updated.status == "deployed"
    if deploy and updated.status == "validated":
        registry.transition(updated.model_id, "deployed",
                            reason or "release gate passed")
        deployed = True

    alias_state: dict[str, str] = {}
    for alias in alias_names:
        registry.aliases.set(alias, updated.model_id, reason or "release gate passed")
        alias_state[alias] = updated.model_id
    return PromotionResult(gate=gate, promoted=True, deployed=deployed,
                           aliases=alias_state)
