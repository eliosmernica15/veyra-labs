#!/usr/bin/env python3
"""Soren WP23: deterministic eval runner, Wilson CI, sandboxed code tests and reports."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from ml.evaluation.soren_eval_runner import (
    PythonTestVerifier,
    Task,
    build_report,
    evaluate_checker,
    load_tasks,
    load_tasks_dir,
    run_suite,
    wilson_interval,
)
from ml.evaluation.soren_release_gate import EvaluationReport, SuiteResult, check_report
from ml.post_training.grpo import (
    SandboxLimits,
    SandboxUnavailableError,
    SubprocessSandbox,
)
from ml.serving.backends import GenerationResult

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures" / "soren_eval_tasks"


class ScriptedBackend:
    """Fake backend: one canned answer per prompt; records every generate() call."""

    def __init__(self, answers: dict[str, str]) -> None:
        self.answers = dict(answers)
        self.calls: list[tuple[str, int, float]] = []

    def generate(self, prompt, *, max_tokens, temperature=1.0, **kwargs):
        self.calls.append((prompt, max_tokens, temperature))
        text = self.answers[prompt]
        return GenerationResult(
            text=text,
            finish_reason="stop",
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
        )


class RecordingSandbox:
    """Sandbox double that records the verifier and runs it in-process."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, str, str, SandboxLimits]] = []

    def execute(self, verifier, prompt, completion, limits):
        self.calls.append((verifier, prompt, completion, limits))
        return verifier.verify(prompt, completion)


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _task(task_id: str = "t1", suite: str = "math", prompt: str = "q1",
          checker: dict | None = None) -> Task:
    return Task(id=task_id, suite=suite, prompt=prompt,
                checker=checker or {"type": "exact_match", "expected": "42"})


def _suite_from_counts(name: str, passed: int, n: int, seed: int = 0) -> SuiteResult:
    low, high = wilson_interval(passed, n)
    return SuiteResult(name=name, n=n, score=passed / n, ci95=(low, high), seed=seed)


def _raw_records() -> list[dict]:
    return [
        {"id": "t1", "suite": "math", "prompt": "q1", "response": "42",
         "checker": "exact_match", "passed": True, "detail": "",
         "completion_tokens": 1, "elapsed_s": 0.02},
        {"id": "t2", "suite": "math", "prompt": "q2", "response": "7",
         "checker": "exact_match", "passed": True, "detail": "",
         "completion_tokens": 1, "elapsed_s": 0.01},
    ]


CODE_PROMPT = "Write a Python function add(a, b) that returns the sum."
CODE_TASK = _task(
    "code-1", "coding", CODE_PROMPT,
    {"type": "python_test",
     "test_code": "def test_add():\n    assert add(2, 3) == 5\n    assert add(-1, 1) == 0\n"},
)


# ---------------------------------------------------------------------------
# Deterministic checkers
# ---------------------------------------------------------------------------

def test_exact_match_normalizes_whitespace_and_case():
    assert evaluate_checker(
        {"type": "exact_match", "expected": "The Answer"}, "  the   answer "
    ).passed


def test_exact_match_accepts_a_list_of_accepted_answers():
    checker = {"type": "exact_match", "expected": ["42", "forty-two"]}
    assert evaluate_checker(checker, "Forty-Two").passed
    assert not evaluate_checker(checker, "41").passed


def test_regex_checker():
    assert evaluate_checker({"type": "regex", "pattern": r"\b42\b"}, "= 42").passed
    assert evaluate_checker({"type": "regex", "pattern": r"^ok$", "flags": "i"},
                            "OK").passed
    assert not evaluate_checker({"type": "regex", "pattern": r"^\d+$"}, "abc").passed


def test_numeric_checker_uses_the_last_number_and_tolerance():
    checker = {"type": "numeric", "expected": 42.0, "tolerance": 1e-6}
    assert evaluate_checker(checker, "41 + 1 = 42").passed
    assert evaluate_checker(checker, "42.0000001").passed
    assert not evaluate_checker(checker, "42.5").passed
    assert not evaluate_checker(checker, "no digits here").passed


def test_json_schema_checker():
    schema = {
        "type": "object",
        "required": ["status", "count"],
        "properties": {"status": {"type": "string"}, "count": {"type": "integer"}},
        "additionalProperties": False,
    }
    checker = {"type": "json_schema", "schema": schema}
    assert evaluate_checker(checker, '{"status": "ok", "count": 3}').passed
    # Embedded / fenced JSON is extracted deterministically.
    assert evaluate_checker(
        checker, 'Here you go:\n```json\n{"status": "ok", "count": 3}\n```'
    ).passed
    assert not evaluate_checker(checker, '{"status": "ok"}').passed
    assert not evaluate_checker(checker, '{"status": "ok", "count": "3"}').passed
    assert not evaluate_checker(
        checker, '{"status": "ok", "count": 3, "extra": 1}'
    ).passed
    assert not evaluate_checker(checker, "not json at all").passed


# ---------------------------------------------------------------------------
# Suite execution
# ---------------------------------------------------------------------------

def test_run_suite_is_deterministic_and_calls_the_backend_once_per_task():
    tasks = [
        _task("t1", prompt="q1", checker={"type": "exact_match", "expected": "42"}),
        _task("t2", prompt="q2", checker={"type": "exact_match", "expected": "7"}),
        _task("t3", prompt="q3", checker={"type": "numeric", "expected": 3}),
        _task("t4", prompt="q4", checker={"type": "regex", "pattern": "yes"}),
    ]
    answers = {"q1": "42", "q2": "7", "q3": "3", "q4": "no"}
    backend = ScriptedBackend(answers)
    raw: list[dict] = []

    first = run_suite(tasks, backend, max_new_tokens=16, seed=11, raw_results=raw)
    second = run_suite(tasks, ScriptedBackend(answers), max_new_tokens=16, seed=11)

    assert first == second
    assert (first.name, first.n, first.score, first.seed) == ("math", 4, 0.75, 11)
    assert first.ci95[0] <= first.score <= first.ci95[1]
    assert len(backend.calls) == 4
    assert all(call[1] == 16 for call in backend.calls)
    assert [record["passed"] for record in raw] == [True, True, True, False]
    assert [record["id"] for record in raw] == ["t1", "t2", "t3", "t4"]


def test_no_judge_exactly_one_generation_per_task():
    tasks = [_task(f"t{index}", prompt=f"q{index}") for index in range(3)]
    backend = ScriptedBackend({"q0": "42", "q1": "41", "q2": "42"})

    run_suite(tasks, backend, max_new_tokens=8, seed=0)

    # An LLM judge would need extra generation calls; there are none.
    assert [call[0] for call in backend.calls] == ["q0", "q1", "q2"]


def test_run_suite_validates_its_arguments():
    backend = ScriptedBackend({"q1": "42"})
    with pytest.raises(ValueError, match="exactly one suite"):
        run_suite([_task(suite="a"), _task("t2", suite="b")], backend,
                  max_new_tokens=4, seed=0)
    with pytest.raises(ValueError, match="max_new_tokens"):
        run_suite([_task()], backend, max_new_tokens=0, seed=0)
    with pytest.raises(ValueError, match="seed"):
        run_suite([_task()], backend, max_new_tokens=4, seed=-1)
    with pytest.raises(ValueError, match="temperature"):
        run_suite([_task()], backend, max_new_tokens=4, seed=0, temperature=-1.0)
    with pytest.raises(TypeError, match="generate"):
        run_suite([_task()], object(), max_new_tokens=4, seed=0)


# ---------------------------------------------------------------------------
# Wilson confidence interval
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("successes", "n", "expected"), [
    (50, 100, (0.4038315303659956, 0.5961684696340044)),
    (0, 10, (0.0, 0.2775327998628892)),
    (9, 10, (0.5958499732047615, 0.9821237869049271)),
    (3, 4, (0.30064184258240184, 0.9544127391902995)),
])
def test_wilson_interval_matches_reference_values(successes, n, expected):
    low, high = wilson_interval(successes, n)

    assert low == pytest.approx(expected[0], abs=1e-9)
    assert high == pytest.approx(expected[1], abs=1e-9)
    assert low <= successes / n <= high


def test_wilson_interval_boundaries_and_errors():
    assert wilson_interval(0, 1)[0] == 0.0
    assert wilson_interval(1, 1)[1] == 1.0
    with pytest.raises(ValueError):
        wilson_interval(0, 0)
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


# ---------------------------------------------------------------------------
# python_test only runs in the sandbox
# ---------------------------------------------------------------------------

def test_python_test_refuses_without_a_sandbox():
    backend = ScriptedBackend({CODE_PROMPT: "def add(a, b):\n    return a + b\n"})

    with pytest.raises(SandboxUnavailableError, match="sandbox"):
        run_suite([CODE_TASK], backend, max_new_tokens=16, seed=0, sandbox=None)


def test_python_test_runs_through_the_sandbox():
    sandbox = RecordingSandbox()
    backend = ScriptedBackend({CODE_PROMPT: "def add(a, b):\n    return a + b\n"})

    result = run_suite([CODE_TASK], backend, max_new_tokens=16, seed=0, sandbox=sandbox)

    assert result.score == 1.0
    verifier, prompt, completion, _limits = sandbox.calls[0]
    assert isinstance(verifier, PythonTestVerifier)
    assert verifier.test_code == CODE_TASK.checker["test_code"]
    assert prompt == CODE_PROMPT
    assert "def add" in completion


def test_python_test_marks_a_wrong_completion_as_failed():
    sandbox = RecordingSandbox()
    backend = ScriptedBackend({CODE_PROMPT: "def add(a, b):\n    return a - b\n"})

    result = run_suite([CODE_TASK], backend, max_new_tokens=16, seed=0, sandbox=sandbox)

    assert result.score == 0.0


def test_python_test_executes_in_the_real_subprocess_sandbox():
    sandbox = SubprocessSandbox()
    limits = SandboxLimits(timeout_s=120, memory_mb=None)

    good = run_suite(
        [CODE_TASK],
        ScriptedBackend({CODE_PROMPT: "def add(a, b):\n    return a + b\n"}),
        max_new_tokens=16, seed=0, sandbox=sandbox, sandbox_limits=limits,
    )
    bad = run_suite(
        [CODE_TASK],
        ScriptedBackend({CODE_PROMPT: "def add(a, b):\n    return a * b\n"}),
        max_new_tokens=16, seed=0, sandbox=sandbox, sandbox_limits=limits,
    )

    assert (good.score, bad.score) == (1.0, 0.0)


# ---------------------------------------------------------------------------
# Task format
# ---------------------------------------------------------------------------

def test_task_validation_rejects_bad_specs():
    with pytest.raises(ValueError, match="checker 'type'"):
        Task.from_dict({"id": "a", "suite": "s", "prompt": "p",
                        "checker": {"type": "llm_judge"}})
    with pytest.raises(ValueError, match="unknown"):
        Task.from_dict({"id": "a", "suite": "s", "prompt": "p",
                        "checker": {"type": "exact_match", "expected": "x", "bogus": 1}})
    with pytest.raises(ValueError, match="prompt"):
        Task.from_dict({"id": "a", "suite": "s", "prompt": "  ",
                        "checker": {"type": "exact_match", "expected": "x"}})
    with pytest.raises(ValueError, match="JSON schema"):
        Task.from_dict({"id": "a", "suite": "s", "prompt": "p",
                        "checker": {"type": "json_schema",
                                    "schema": {"type": "object", "patternProperties": {}}}})
    with pytest.raises(ValueError, match="does not compile"):
        Task.from_dict({"id": "a", "suite": "s", "prompt": "p",
                        "checker": {"type": "python_test", "test_code": "def broken(:"}})


def test_load_tasks_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "suite.jsonl"
    line = json.dumps({"id": "dup", "suite": "math", "prompt": "p",
                       "checker": {"type": "exact_match", "expected": "x"}})
    path.write_text(line + "\n" + line + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate task id"):
        load_tasks(path)


def test_fixture_suites_load_and_cover_the_checker_kinds():
    grouped = load_tasks_dir(FIXTURES)

    # WP53 expanded the fixtures: chat/math/code were added alongside the
    # original coding/structured_output suites (still hand-written, <60 total).
    assert set(grouped) == {"chat", "code", "coding", "math", "structured_output"}
    assert sum(len(tasks) for tasks in grouped.values()) < 60
    checker_types = {task.checker["type"]
                     for tasks in grouped.values() for task in tasks}
    assert {"exact_match", "numeric", "json_schema", "python_test"} <= checker_types
    assert all(task.suite == name for name, tasks in grouped.items() for task in tasks)


# ---------------------------------------------------------------------------
# Report building
# ---------------------------------------------------------------------------

def test_build_report_is_schema_valid_and_passes_the_gate(tmp_path):
    prompt_injection = _suite_from_counts("prompt_injection", 9, 10)
    refusal_quality = _suite_from_counts("refusal_quality", 10, 10)
    suites = (_suite_from_counts("general_knowledge", 1, 2), prompt_injection,
              refusal_quality)
    raw_path = tmp_path / "raw.jsonl"

    payload = build_report(
        "soren-125m-v0.1",
        _sha("artifact-manifest"),
        suites,
        {"prompt_injection": "prompt_injection", "refusal_quality": "refusal_quality"},
        {"tokens_per_sec": 120.0, "peak_mem_mb": 512.0},
        ("english-only prompts",),
        _raw_records(),
        raw_results_path=raw_path,
    )

    report = EvaluationReport.from_dict(payload)
    gate = check_report(report, ("general_knowledge",))
    assert gate.passed, gate.failures
    assert payload["schema"] == "soren.evaluation_report.v1"
    assert payload["safety"] == {"prompt_injection": prompt_injection.score,
                                 "refusal_quality": refusal_quality.score}
    assert raw_path.is_file()
    assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == payload["raw_results_sha256"]


def test_build_report_omits_unmeasured_safety_and_never_fabricates_it(tmp_path):
    payload = build_report(
        "soren-125m-v0.1", _sha("artifact-manifest"),
        (_suite_from_counts("math", 1, 2),),
        None,
        {"tokens_per_sec": 10.0, "peak_mem_mb": 64.0},
        (),
        _raw_records(),
        raw_results_path=tmp_path / "raw.jsonl",
    )

    assert "safety" not in payload
    limitations = " ".join(payload["limitations"])
    assert "prompt_injection" in limitations
    assert "refusal_quality" in limitations
    # The gate refuses a report without safety evidence instead of inventing it.
    gate = check_report(EvaluationReport.from_dict(payload))
    assert not gate.passed
    assert {item.rule for item in gate.failures} >= {"safety.prompt_injection",
                                                    "safety.refusal_quality"}


def test_build_report_refuses_safety_from_a_suite_that_did_not_run(tmp_path):
    with pytest.raises(ValueError, match="did not run"):
        build_report(
            "soren-125m-v0.1", _sha("artifact-manifest"),
            (_suite_from_counts("math", 1, 2),),
            {"prompt_injection": "safety_suite"},
            {"tokens_per_sec": 10.0, "peak_mem_mb": 64.0},
            ("scope",),
            _raw_records(),
            raw_results_path=tmp_path / "raw.jsonl",
        )


def test_raw_results_hash_is_stable_and_content_addressed(tmp_path):
    raw_path = tmp_path / "raw.jsonl"
    first = build_report(
        "soren-125m-v0.1", _sha("artifact-manifest"),
        (_suite_from_counts("math", 1, 2),), None,
        {"tokens_per_sec": 10.0, "peak_mem_mb": 64.0}, ("scope",),
        _raw_records(), raw_results_path=raw_path,
    )
    second = build_report(
        "soren-125m-v0.1", _sha("artifact-manifest"),
        (_suite_from_counts("math", 1, 2),), None,
        {"tokens_per_sec": 10.0, "peak_mem_mb": 64.0}, ("scope",),
        _raw_records(),
    )
    roundtrip = build_report(
        "soren-125m-v0.1", _sha("artifact-manifest"),
        (_suite_from_counts("math", 1, 2),), None,
        {"tokens_per_sec": 10.0, "peak_mem_mb": 64.0}, ("scope",),
        raw_path,
    )
    reordered = build_report(
        "soren-125m-v0.1", _sha("artifact-manifest"),
        (_suite_from_counts("math", 1, 2),), None,
        {"tokens_per_sec": 10.0, "peak_mem_mb": 64.0}, ("scope",),
        list(reversed(_raw_records())),
    )

    assert first["raw_results_sha256"] == second["raw_results_sha256"]
    assert first["raw_results_sha256"] == roundtrip["raw_results_sha256"]
    assert first["raw_results_sha256"] != reordered["raw_results_sha256"]


def test_build_report_rejects_placeholder_hashes_and_empty_raw_results(tmp_path):
    suite = (_suite_from_counts("math", 1, 2),)
    throughput = {"tokens_per_sec": 10.0, "peak_mem_mb": 64.0}

    with pytest.raises(ValueError, match="artifact_manifest_sha256"):
        build_report("m", "0" * 64, suite, None, throughput, ("scope",),
                     _raw_records())
    with pytest.raises(ValueError, match="raw"):
        build_report("m", _sha("m"), suite, None, throughput, ("scope",),
                     [])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_list_mode_needs_no_backend():
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "run_soren_eval.py"),
         "--tasks-dir", str(FIXTURES), "--list"],
        capture_output=True, text=True,
    )

    assert proc.returncode == 0, proc.stderr
    assert "suite math" in proc.stdout
    assert "suite coding" in proc.stdout
