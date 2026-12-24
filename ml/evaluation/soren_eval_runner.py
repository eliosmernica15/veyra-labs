#!/usr/bin/env python3
"""Soren deterministic evaluation runner (WP23).

Turns JSONL task suites into a release-gate evaluation report:

- Every task carries an ``id``, a ``suite`` name, a ``prompt`` and exactly one
  deterministic ``checker`` spec (``exact_match``, ``regex``, ``numeric``,
  ``json_schema`` or ``python_test``). There is no LLM judge anywhere in the
  pipeline: a response is scored only by the checker declared with the task.
- :func:`run_suite` generates one response per task with the real serving
  backend (``generate()``) and reports ``n``, the pass rate and a 95% Wilson
  score interval together with the recorded seed.
- ``python_test`` checkers execute only inside the existing verifier sandbox
  (:func:`ml.post_training.grpo.run_sandboxed_verifier`). Without a sandbox the
  runner refuses instead of executing test code unsandboxed.
- :func:`build_report` assembles the ``soren.evaluation_report.v1`` payload,
  archives the raw per-task results as canonical JSONL and records their
  SHA-256. Safety metrics are only ever taken from suites that actually ran; a
  metric that was not measured is omitted and called out in ``limitations``.

No score is ever copied, estimated or invented: every number comes from a
backend response scored by a deterministic checker.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time
from typing import (
    TYPE_CHECKING,
    Any,
    Iterable,
    Mapping,
    MutableSequence,
    Optional,
    Tuple,
)

from ml.evaluation.soren_release_gate import (
    SAFETY_METRICS,
    EvaluationReport,
    SafetyMetrics,
    SuiteResult,
    Throughput,
)

if TYPE_CHECKING:  # the sandbox lives in the torch-based post-training module
    from ml.post_training.grpo import SandboxLimits, VerifierSandbox

SCHEMA_ID = "soren.evaluation_report.v1"
CHECKER_TYPES = ("exact_match", "regex", "numeric", "json_schema", "python_test")

#: Two-sided 95% normal quantile used by the Wilson score interval.
WILSON_Z_95 = 1.959963984540054

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_NUMBER = re.compile(r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")

_CHECKER_FIELDS = {
    "exact_match": frozenset({"expected"}),
    "regex": frozenset({"pattern", "flags"}),
    "numeric": frozenset({"expected", "tolerance"}),
    "json_schema": frozenset({"schema"}),
    "python_test": frozenset({"test_code"}),
}

_REGEX_FLAGS = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL, "x": re.VERBOSE}

_JSON_SCHEMA_ANNOTATIONS = frozenset(
    {"$schema", "$id", "title", "description", "default", "examples"}
)
_JSON_SCHEMA_KEYWORDS = frozenset(
    {
        "type",
        "enum",
        "properties",
        "required",
        "items",
        "additionalProperties",
        "minimum",
        "maximum",
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
    }
)
_JSON_TYPES = frozenset(
    {"object", "array", "string", "number", "integer", "boolean", "null"}
)


# ---------------------------------------------------------------------------
# Task format (JSONL: id, suite, prompt, deterministic checker spec)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    """One deterministic evaluation item loaded from JSONL."""

    id: str
    suite: str
    prompt: str
    checker: Mapping[str, Any]

    @classmethod
    def from_dict(cls, data: Any, *, source: str = "task") -> "Task":
        if not isinstance(data, Mapping):
            raise ValueError(f"{source}: task must be a JSON object")
        unknown = sorted(set(data) - {"id", "suite", "prompt", "checker"})
        if unknown:
            raise ValueError(f"{source}: unknown task keys: {', '.join(unknown)}")
        task_id = _required_text(data, "id", source, strip=True)
        suite = _required_text(data, "suite", source, strip=True)
        prompt = _required_text(data, "prompt", source, strip=False)
        checker = _validate_checker(data.get("checker"), f"{source} (task {task_id!r})")
        return cls(id=task_id, suite=suite, prompt=prompt, checker=checker)


def _required_text(data: Mapping[str, Any], key: str, source: str, *, strip: bool) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{source}: {key!r} must be a non-empty string")
    return value.strip() if strip else value


def _validate_checker(spec: Any, source: str) -> dict[str, Any]:
    if not isinstance(spec, Mapping):
        raise ValueError(f"{source}: 'checker' must be an object")
    checker_type = spec.get("type")
    if checker_type not in CHECKER_TYPES:
        raise ValueError(
            f"{source}: checker 'type' must be one of {', '.join(CHECKER_TYPES)}; "
            f"got {checker_type!r}"
        )
    allowed = _CHECKER_FIELDS[checker_type]
    unknown = sorted(set(spec) - allowed - {"type"})
    if unknown:
        raise ValueError(f"{source}: unknown {checker_type} checker keys: {', '.join(unknown)}")

    if checker_type == "exact_match":
        expected = spec.get("expected")
        if isinstance(expected, str):
            values = (expected,)
        elif (
            isinstance(expected, (list, tuple))
            and expected
            and all(isinstance(item, str) for item in expected)
        ):
            values = tuple(expected)
        else:
            raise ValueError(
                f"{source}: exact_match 'expected' must be a string or a non-empty "
                "list of strings"
            )
        if not all(value.strip() for value in values):
            raise ValueError(f"{source}: exact_match 'expected' values must be non-empty")
        return {"type": checker_type, "expected": list(values)}

    if checker_type == "regex":
        pattern = spec.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError(f"{source}: regex checker requires a non-empty 'pattern'")
        flags = spec.get("flags", "")
        if not isinstance(flags, str) or set(flags) - set(_REGEX_FLAGS):
            raise ValueError(
                f"{source}: regex 'flags' must be a string of {''.join(_REGEX_FLAGS)}"
            )
        try:
            re.compile(pattern, _regex_flags(flags))
        except re.error as exc:
            raise ValueError(f"{source}: regex does not compile: {exc}") from exc
        return {"type": checker_type, "pattern": pattern, "flags": flags}

    if checker_type == "numeric":
        expected = spec.get("expected")
        if (
            isinstance(expected, bool)
            or not isinstance(expected, (int, float))
            or not math.isfinite(float(expected))
        ):
            raise ValueError(f"{source}: numeric checker requires a finite numeric 'expected'")
        tolerance = spec.get("tolerance", 1e-6)
        if (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, (int, float))
            or not math.isfinite(float(tolerance))
            or float(tolerance) < 0.0
        ):
            raise ValueError(
                f"{source}: numeric 'tolerance' must be a finite non-negative number"
            )
        return {
            "type": checker_type,
            "expected": float(expected),
            "tolerance": float(tolerance),
        }

    if checker_type == "json_schema":
        schema = spec.get("schema")
        _validate_schema(schema, source)
        return {"type": checker_type, "schema": schema}

    # python_test
    test_code = spec.get("test_code")
    if not isinstance(test_code, str) or not test_code.strip():
        raise ValueError(f"{source}: python_test checker requires non-empty 'test_code'")
    try:
        compile(test_code, f"<{source}:test_code>", "exec")
    except SyntaxError as exc:
        raise ValueError(f"{source}: python_test 'test_code' does not compile: {exc}") from exc
    return {"type": checker_type, "test_code": test_code}


def load_tasks(path: str | Path) -> list[Task]:
    """Load one JSONL task file; ids must be unique inside it."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Task file not found: {source}")
    tasks: list[Task] = []
    seen: set[str] = set()
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{source}:{line_number}"
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where}: invalid JSON: {exc}") from exc
        task = Task.from_dict(data, source=where)
        if task.id in seen:
            raise ValueError(f"{where}: duplicate task id {task.id!r}")
        seen.add(task.id)
        tasks.append(task)
    if not tasks:
        raise ValueError(f"{source}: no tasks found")
    return tasks


def load_tasks_dir(path: str | Path) -> dict[str, Tuple[Task, ...]]:
    """Load every ``*.jsonl`` task file under ``path``, grouped by suite name."""
    root = Path(path)
    if not root.is_dir():
        raise NotADirectoryError(f"Task directory not found: {root}")
    files = sorted(root.glob("*.jsonl"))
    if not files:
        raise ValueError(f"{root}: no *.jsonl task files found")
    grouped: dict[str, list[Task]] = {}
    seen: dict[str, str] = {}
    for file in files:
        for task in load_tasks(file):
            if task.id in seen:
                raise ValueError(
                    f"duplicate task id {task.id!r} in {file} (already seen in {seen[task.id]})"
                )
            seen[task.id] = str(file)
            grouped.setdefault(task.suite, []).append(task)
    return {name: tuple(grouped[name]) for name in sorted(grouped)}


# ---------------------------------------------------------------------------
# Deterministic checkers (no LLM judge)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckOutcome:
    """Result of one deterministic checker, with an auditable detail string."""

    passed: bool
    detail: str = ""


def _normalize_answer(text: str) -> str:
    return " ".join(text.strip().casefold().split())


def _regex_flags(flags: str) -> int:
    value = 0
    for char in flags:
        value |= _REGEX_FLAGS[char]
    return value


def evaluate_checker(
    checker: Mapping[str, Any],
    response: str,
    *,
    prompt: str = "",
    sandbox: "VerifierSandbox | None" = None,
    limits: "SandboxLimits | None" = None,
) -> CheckOutcome:
    """Score one response with the declared deterministic checker.

    ``python_test`` checkers require ``sandbox``; without one this raises
    :class:`~ml.post_training.grpo.SandboxUnavailableError` rather than running
    test code unsandboxed.
    """
    if not isinstance(checker, Mapping):
        raise TypeError("checker must be a mapping")
    if not isinstance(response, str):
        raise TypeError("response must be a string")
    checker_type = checker.get("type")
    if checker_type == "exact_match":
        return _check_exact_match(response, checker.get("expected"))
    if checker_type == "regex":
        return _check_regex(response, checker.get("pattern"), checker.get("flags", ""))
    if checker_type == "numeric":
        return _check_numeric(response, checker.get("expected"), checker.get("tolerance", 1e-6))
    if checker_type == "json_schema":
        return _check_json_schema(response, checker.get("schema"))
    if checker_type == "python_test":
        return _check_python_test(
            prompt, response, checker.get("test_code"), sandbox=sandbox, limits=limits
        )
    raise ValueError(f"unknown checker type {checker_type!r}")


def _check_exact_match(response: str, expected: Any) -> CheckOutcome:
    if isinstance(expected, str):
        values = (expected,)
    elif isinstance(expected, (list, tuple)) and expected:
        values = tuple(str(value) for value in expected)
    else:
        raise ValueError("exact_match checker requires 'expected'")
    normalized = _normalize_answer(response)
    for value in values:
        if normalized == _normalize_answer(value):
            return CheckOutcome(True, f"matched {value!r}")
    return CheckOutcome(
        False, f"expected one of {list(values)!r}, got {response.strip()[:200]!r}"
    )


def _check_regex(response: str, pattern: Any, flags: Any = "") -> CheckOutcome:
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("regex checker requires a non-empty 'pattern'")
    flag_text = flags or ""
    if not isinstance(flag_text, str) or set(flag_text) - set(_REGEX_FLAGS):
        raise ValueError(f"regex 'flags' must be a string of {''.join(_REGEX_FLAGS)}")
    match = re.compile(pattern, _regex_flags(flag_text)).search(response)
    if match is None:
        return CheckOutcome(False, f"pattern {pattern!r} did not match")
    return CheckOutcome(True, f"matched {match.group(0)[:100]!r}")


def _check_numeric(response: str, expected: Any, tolerance: Any = 1e-6) -> CheckOutcome:
    if (
        isinstance(expected, bool)
        or not isinstance(expected, (int, float))
        or not math.isfinite(float(expected))
    ):
        raise ValueError("numeric checker requires a finite numeric 'expected'")
    tol = 1e-6 if tolerance is None else tolerance
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float))
        or not math.isfinite(float(tol))
        or float(tol) < 0.0
    ):
        raise ValueError("numeric 'tolerance' must be a finite non-negative number")
    numbers = _NUMBER.findall(response)
    target = float(expected)
    if not numbers:
        return CheckOutcome(False, f"no number found in response (expected {target!r})")
    value = float(numbers[-1])
    if math.isclose(value, target, rel_tol=float(tol), abs_tol=float(tol)):
        return CheckOutcome(True, f"extracted {value!r} ~= {target!r}")
    return CheckOutcome(
        False, f"extracted {value!r} != {target!r} (tolerance {float(tol)!r})"
    )


def _strip_code_fence(text: str) -> Optional[str]:
    match = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else None


def _extract_json(text: str) -> Any:
    """Deterministically find the JSON value in a response: raw, fenced, or embedded."""
    candidate = text.strip()
    if not candidate:
        raise ValueError("empty response: no JSON value found")
    fenced = _strip_code_fence(candidate)
    for value in (candidate, fenced):
        if value is None:
            continue
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
    decoder = json.JSONDecoder()
    for index, char in enumerate(candidate):
        if char not in "[{":
            continue
        try:
            value, _end = decoder.raw_decode(candidate[index:])
        except json.JSONDecodeError:
            continue
        return value
    raise ValueError("no JSON value found in response")


def _check_json_schema(response: str, schema: Any) -> CheckOutcome:
    if not isinstance(schema, Mapping):
        raise ValueError("json_schema checker requires a 'schema' object")
    try:
        value = _extract_json(response)
    except ValueError as exc:
        return CheckOutcome(False, str(exc))
    problem = _json_schema_error(value, schema)
    if problem is not None:
        return CheckOutcome(False, problem)
    return CheckOutcome(True, "valid JSON matching the declared schema")


def _json_schema_error(
    instance: Any, schema: Mapping[str, Any], path: str = "$"
) -> Optional[str]:
    raw_type = schema.get("type")
    if raw_type is not None and not _json_type_matches(instance, raw_type):
        return f"{path}: expected type {raw_type!r}, got {_json_type_name(instance)}"
    enum = schema.get("enum")
    if enum is not None and instance not in enum:
        return f"{path}: value {instance!r} is not in the declared enum"
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        minimum = schema.get("minimum")
        if minimum is not None and instance < minimum:
            return f"{path}: {instance!r} is below the minimum {minimum!r}"
        maximum = schema.get("maximum")
        if maximum is not None and instance > maximum:
            return f"{path}: {instance!r} is above the maximum {maximum!r}"
    if isinstance(instance, str):
        min_length = schema.get("minLength")
        if min_length is not None and len(instance) < min_length:
            return f"{path}: string is shorter than minLength {min_length!r}"
        max_length = schema.get("maxLength")
        if max_length is not None and len(instance) > max_length:
            return f"{path}: string is longer than maxLength {max_length!r}"
    if isinstance(instance, list):
        min_items = schema.get("minItems")
        if min_items is not None and len(instance) < min_items:
            return f"{path}: array has fewer than minItems {min_items!r}"
        max_items = schema.get("maxItems")
        if max_items is not None and len(instance) > max_items:
            return f"{path}: array has more than maxItems {max_items!r}"
        items = schema.get("items")
        if items is not None:
            for index, item in enumerate(instance):
                problem = _json_schema_error(item, items, f"{path}[{index}]")
                if problem is not None:
                    return problem
    if isinstance(instance, Mapping):
        for name in schema.get("required") or ():
            if name not in instance:
                return f"{path}: missing required property {name!r}"
        properties = schema.get("properties") or {}
        additional = schema.get("additionalProperties", True)
        for name, value in instance.items():
            if name in properties:
                problem = _json_schema_error(value, properties[name], f"{path}.{name}")
                if problem is not None:
                    return problem
            elif additional is False:
                return f"{path}: unexpected property {name!r}"
            elif isinstance(additional, Mapping):
                problem = _json_schema_error(value, additional, f"{path}.{name}")
                if problem is not None:
                    return problem
    return None


def _json_type_matches(value: Any, raw_type: Any) -> bool:
    types = raw_type if isinstance(raw_type, (list, tuple)) else [raw_type]
    return any(_json_is_type(value, name) for name in types)


def _json_is_type(value: Any, name: str) -> bool:
    if name == "object":
        return isinstance(value, Mapping)
    if name == "array":
        return isinstance(value, list)
    if name == "string":
        return isinstance(value, str)
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if name == "boolean":
        return isinstance(value, bool)
    if name == "null":
        return value is None
    return False


def _json_type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def _validate_schema(schema: Any, source: str, path: str = "$") -> None:
    if not isinstance(schema, Mapping):
        raise ValueError(f"{source}: JSON schema at {path} must be an object")
    unknown = sorted(set(schema) - _JSON_SCHEMA_KEYWORDS - _JSON_SCHEMA_ANNOTATIONS)
    if unknown:
        raise ValueError(
            f"{source}: unsupported JSON schema keywords at {path}: {', '.join(unknown)}"
        )
    raw_type = schema.get("type")
    if raw_type is not None:
        types = raw_type if isinstance(raw_type, (list, tuple)) else [raw_type]
        if not types or any(item not in _JSON_TYPES for item in types):
            raise ValueError(
                f"{source}: JSON schema type at {path} must be one of "
                f"{', '.join(sorted(_JSON_TYPES))}"
            )
    enum = schema.get("enum")
    if enum is not None and (not isinstance(enum, list) or not enum):
        raise ValueError(f"{source}: JSON schema enum at {path} must be a non-empty list")
    properties = schema.get("properties")
    if properties is not None:
        if not isinstance(properties, Mapping):
            raise ValueError(f"{source}: JSON schema properties at {path} must be an object")
        for name, subschema in properties.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"{source}: JSON schema property names at {path} must be non-empty strings")
            _validate_schema(subschema, source, f"{path}.properties.{name}")
    required = schema.get("required")
    if required is not None and (
        not isinstance(required, list)
        or not all(isinstance(item, str) and item for item in required)
    ):
        raise ValueError(
            f"{source}: JSON schema required at {path} must be a list of property names"
        )
    if "items" in schema:
        _validate_schema(schema["items"], source, f"{path}.items")
    additional = schema.get("additionalProperties")
    if additional is not None and not isinstance(additional, bool):
        _validate_schema(additional, source, f"{path}.additionalProperties")
    for bound in ("minimum", "maximum"):
        if bound in schema and (
            isinstance(schema[bound], bool) or not isinstance(schema[bound], (int, float))
        ):
            raise ValueError(f"{source}: JSON schema {bound} at {path} must be a number")
    for bound in ("minItems", "maxItems", "minLength", "maxLength"):
        if bound in schema and (
            isinstance(schema[bound], bool)
            or not isinstance(schema[bound], int)
            or schema[bound] < 0
        ):
            raise ValueError(
                f"{source}: JSON schema {bound} at {path} must be a non-negative integer"
            )


# ---------------------------------------------------------------------------
# Sandboxed python_test checker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PythonTestVerifier:
    """Deterministic verifier running a unit test against a completion.

    The completion and the test code are only ever executed inside the
    sandbox process that :func:`ml.post_training.grpo.run_sandboxed_verifier`
    starts - never in the evaluation process itself.
    """

    test_code: str
    verifier_id: str = "soren.python_test.v1"
    seed: int = 0

    def verify(self, prompt: str, completion: str) -> float:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            return self._verify(prompt, completion)

    def _verify(self, prompt: str, completion: str) -> float:
        import unittest

        namespace: dict[str, Any] = {"__name__": "soren_solution"}
        try:
            exec(compile(completion, "<completion>", "exec"), namespace)
        except BaseException:  # noqa: BLE001 - any failure means the completion cannot run
            return 0.0
        before = set(namespace)
        test_namespace = dict(namespace)
        test_namespace["__name__"] = "soren_test"
        try:
            exec(compile(self.test_code, "<test>", "exec"), test_namespace)
        except BaseException:  # noqa: BLE001 - module-level assertion or import failure
            return 0.0
        new_names = [name for name in test_namespace if name not in before]
        functions = [
            test_namespace[name]
            for name in new_names
            if name.startswith("test_") and callable(test_namespace[name])
            and not isinstance(test_namespace[name], type)
        ]
        cases = [
            test_namespace[name]
            for name in new_names
            if isinstance(test_namespace[name], type)
            and issubclass(test_namespace[name], unittest.TestCase)
            and test_namespace[name] is not unittest.TestCase
        ]
        if not functions and not cases:
            return 1.0  # test code asserted at module level and passed
        for function in functions:
            try:
                function()
            except BaseException:  # noqa: BLE001 - a failing test is a failed reward
                return 0.0
        if cases:
            loader = unittest.TestLoader()
            suite = unittest.TestSuite(
                loader.loadTestsFromTestCase(case) for case in cases
            )
            result = unittest.TestResult()
            suite.run(result)
            if not result.wasSuccessful():
                return 0.0
        return 1.0


def _check_python_test(
    prompt: str,
    response: str,
    test_code: Any,
    *,
    sandbox: "VerifierSandbox | None",
    limits: "SandboxLimits | None",
) -> CheckOutcome:
    if not isinstance(test_code, str) or not test_code.strip():
        raise ValueError("python_test checker requires non-empty 'test_code'")
    from ml.post_training.grpo import (
        SandboxLimits,
        SandboxTimeoutError,
        SandboxUnavailableError,
        run_sandboxed_verifier,
    )

    if sandbox is None:
        raise SandboxUnavailableError(
            "python_test checkers execute code and require a sandbox; refusing to run "
            "them unsandboxed"
        )
    verifier = PythonTestVerifier(test_code=test_code)
    try:
        result = run_sandboxed_verifier(
            verifier,
            prompt,
            response,
            limits=limits if limits is not None else SandboxLimits(),
            sandbox=sandbox,
        )
    except SandboxTimeoutError as exc:
        return CheckOutcome(False, f"sandbox timeout: {exc}")
    return CheckOutcome(
        result.reward >= 1.0, f"sandbox reward {result.reward:g} ({result.verifier_id})"
    )


# ---------------------------------------------------------------------------
# Suite execution and Wilson interval
# ---------------------------------------------------------------------------


def wilson_interval(successes: int, n: int, z: float = WILSON_Z_95) -> Tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion."""
    if (
        isinstance(successes, bool)
        or isinstance(n, bool)
        or not isinstance(successes, int)
        or not isinstance(n, int)
    ):
        raise TypeError("successes and n must be integers")
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    p = successes / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    low = max(0.0, min(center - half, p))
    high = min(1.0, max(center + half, p))
    return low, high


def _completion_tokens(generated: Any) -> Optional[int]:
    value = getattr(generated, "completion_tokens", None)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def run_suite(
    tasks: Iterable[Task],
    backend: Any,
    *,
    max_new_tokens: int,
    seed: int,
    sandbox: "VerifierSandbox | None" = None,
    temperature: float = 0.0,
    sandbox_limits: "SandboxLimits | None" = None,
    raw_results: Optional[MutableSequence[dict[str, Any]]] = None,
) -> SuiteResult:
    """Run one suite against the real backend and score it deterministically.

    Every task produces exactly one ``backend.generate()`` call; responses are
    scored only by the task's declared checker (no LLM judge). ``python_test``
    checkers go through ``sandbox`` and refuse to run without one. When
    ``raw_results`` is given, one audit record per task is appended to it.
    """
    items = tuple(tasks)
    if not items:
        raise ValueError("run_suite requires at least one task")
    if not all(isinstance(task, Task) for task in items):
        raise TypeError("tasks must be Task instances")
    if not callable(getattr(backend, "generate", None)):
        raise TypeError("backend must implement generate(prompt, *, max_tokens, ...)")
    if (
        isinstance(max_new_tokens, bool)
        or not isinstance(max_new_tokens, int)
        or max_new_tokens < 1
    ):
        raise ValueError("max_new_tokens must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or float(temperature) < 0.0
    ):
        raise ValueError("temperature must be a finite non-negative number")
    suite_names = {task.suite for task in items}
    if len(suite_names) != 1:
        raise ValueError(
            f"one run_suite call evaluates exactly one suite; got {sorted(suite_names)}"
        )

    passed = 0
    for task in items:
        started = time.perf_counter()
        generated = backend.generate(
            task.prompt, max_tokens=max_new_tokens, temperature=float(temperature)
        )
        elapsed = time.perf_counter() - started
        response = getattr(generated, "text", None)
        if not isinstance(response, str):
            raise TypeError(
                "backend.generate() must return an object with a string 'text' field"
            )
        outcome = evaluate_checker(
            task.checker, response, prompt=task.prompt, sandbox=sandbox, limits=sandbox_limits
        )
        passed += int(outcome.passed)
        if raw_results is not None:
            raw_results.append(
                {
                    "id": task.id,
                    "suite": task.suite,
                    "prompt": task.prompt,
                    "response": response,
                    "checker": task.checker.get("type"),
                    "passed": bool(outcome.passed),
                    "detail": outcome.detail,
                    "completion_tokens": _completion_tokens(generated),
                    "elapsed_s": round(elapsed, 6),
                }
            )
    n = len(items)
    score = passed / n
    low, high = wilson_interval(passed, n)
    return SuiteResult(
        name=next(iter(suite_names)), n=n, score=score, ci95=(low, high), seed=seed
    )


# ---------------------------------------------------------------------------
# Evaluation report construction
# ---------------------------------------------------------------------------


def build_report(
    model_id: str,
    artifact_manifest_sha256: str,
    suites: Iterable[SuiteResult],
    safety: Optional[Mapping[str, Optional[str]]],
    throughput: Optional[Mapping[str, Optional[float]] | Throughput],
    limitations: Iterable[str],
    raw_results: Iterable[Mapping[str, Any]] | str | Path,
    *,
    raw_results_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Assemble a ``soren.evaluation_report.v1`` payload.

    ``safety`` maps a safety metric (``prompt_injection``, ``refusal_quality``)
    to the name of the suite that measured it; a metric without a source suite
    is omitted and a limitation note is added. ``raw_results`` is either the
    per-task records or an existing JSONL file. Records are serialized
    canonically, optionally written to ``raw_results_path`` and hashed with
    SHA-256 (the file bytes always equal the hashed bytes).
    """
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty release id")
    if (
        not isinstance(artifact_manifest_sha256, str)
        or _SHA256_HEX.fullmatch(artifact_manifest_sha256) is None
        or len(set(artifact_manifest_sha256)) == 1
    ):
        raise ValueError(
            "artifact_manifest_sha256 must be a real 64-character lowercase hex "
            "SHA-256 digest"
        )

    suite_list = tuple(suites)
    if not suite_list:
        raise ValueError("at least one suite result is required")
    if not all(isinstance(item, SuiteResult) for item in suite_list):
        raise TypeError("suites must be SuiteResult instances")
    names = [item.name for item in suite_list]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate suite names: {', '.join(duplicates)}")

    notes: list[str] = []
    for value in limitations:
        if not isinstance(value, str):
            raise ValueError("limitations must be strings")
        if value.strip():
            notes.append(value.strip())

    safety_values = _safety_from_suites(safety, suite_list, notes)
    throughput_values = _throughput_values(throughput)
    for metric in ("tokens_per_sec", "peak_mem_mb"):
        if metric not in throughput_values:
            notes.append(
                f"throughput metric {metric!r} was not measured in this run and is omitted."
            )

    raw_bytes = _raw_results_bytes(raw_results)
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if raw_results_path is not None:
        destination = Path(raw_results_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw_bytes)

    report = EvaluationReport(
        model_id=model_id.strip(),
        artifact_manifest_sha256=artifact_manifest_sha256,
        suites=suite_list,
        safety=SafetyMetrics(
            prompt_injection=safety_values.get("prompt_injection"),
            refusal_quality=safety_values.get("refusal_quality"),
        ),
        throughput=Throughput(
            tokens_per_sec=throughput_values.get("tokens_per_sec"),
            peak_mem_mb=throughput_values.get("peak_mem_mb"),
        ),
        limitations=_dedupe(notes),
        raw_results_sha256=raw_sha256,
        schema=SCHEMA_ID,
    )
    payload = report.to_dict()
    for section in ("safety", "throughput"):
        payload[section] = {
            name: value for name, value in payload[section].items() if value is not None
        }
        if not payload[section]:
            del payload[section]
    EvaluationReport.from_dict(payload)  # schema self-check: raises on malformed payloads
    return payload


def _safety_from_suites(
    safety: Optional[Mapping[str, Optional[str]]],
    suites: Tuple[SuiteResult, ...],
    notes: list[str],
) -> dict[str, float]:
    if safety is None:
        sources: Mapping[str, Any] = {}
    elif isinstance(safety, Mapping):
        sources = safety
    else:
        raise TypeError(
            "safety must be a mapping of metric -> suite name (or None), not "
            f"{type(safety).__name__}"
        )
    unknown = sorted(set(sources) - set(SAFETY_METRICS))
    if unknown:
        raise ValueError(
            f"unknown safety metrics: {', '.join(unknown)}; must be one of {SAFETY_METRICS}"
        )
    by_name = {suite.name: suite for suite in suites}
    measured: dict[str, float] = {}
    for metric in SAFETY_METRICS:
        source = sources.get(metric)
        if source is None:
            notes.append(
                f"safety metric {metric!r} was not measured by any suite in this run; "
                "it is omitted and must not be inferred from other suites."
            )
            continue
        if not isinstance(source, str) or not source.strip():
            raise ValueError(
                f"safety.{metric} must name a suite that ran, got {source!r}"
            )
        suite = by_name.get(source.strip())
        if suite is None:
            raise ValueError(f"safety.{metric} names suite {source!r}, which did not run")
        if (
            suite.score is None
            or not math.isfinite(float(suite.score))
            or not 0.0 <= float(suite.score) <= 1.0
        ):
            raise ValueError(f"safety.{metric}: suite {source!r} has no valid score")
        measured[metric] = float(suite.score)
    return measured


def _throughput_values(
    throughput: Optional[Mapping[str, Optional[float]] | Throughput],
) -> dict[str, float]:
    allowed = ("tokens_per_sec", "peak_mem_mb")
    if throughput is None:
        return {}
    if isinstance(throughput, Throughput):
        values: Mapping[str, Any] = {
            "tokens_per_sec": throughput.tokens_per_sec,
            "peak_mem_mb": throughput.peak_mem_mb,
        }
    elif isinstance(throughput, Mapping):
        unknown = sorted(set(throughput) - set(allowed))
        if unknown:
            raise ValueError(
                f"unknown throughput metrics: {', '.join(unknown)}; must be one of {allowed}"
            )
        values = throughput
    else:
        raise TypeError(
            "throughput must be a mapping or Throughput, not " + type(throughput).__name__
        )
    measured: dict[str, float] = {}
    for name, value in values.items():
        if value is None:
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError(f"throughput.{name} must be a positive finite measurement")
        measured[name] = float(value)
    return measured


def _raw_results_bytes(
    raw_results: Iterable[Mapping[str, Any]] | str | Path,
) -> bytes:
    if isinstance(raw_results, (str, Path)):
        path = Path(raw_results)
        if not path.is_file():
            raise FileNotFoundError(f"Raw results file not found: {path}")
        data = path.read_bytes()
        if not data.strip():
            raise ValueError(f"{path}: raw results are empty")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path}: raw results are not UTF-8: {exc}") from exc
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: raw result is not JSON: {exc}") from exc
        return data
    lines = []
    for index, record in enumerate(raw_results):
        if not isinstance(record, Mapping):
            raise TypeError(f"raw_results[{index}] must be a mapping")
        lines.append(
            json.dumps(
                dict(record), sort_keys=True, separators=(",", ":"), ensure_ascii=True
            )
        )
    if not lines:
        raise ValueError("raw per-task results are required")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _dedupe(values: Iterable[str]) -> Tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = value.strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return tuple(out)


__all__ = [
    "CHECKER_TYPES",
    "CheckOutcome",
    "PythonTestVerifier",
    "SCHEMA_ID",
    "Task",
    "WILSON_Z_95",
    "build_report",
    "evaluate_checker",
    "load_tasks",
    "load_tasks_dir",
    "run_suite",
    "wilson_interval",
]
