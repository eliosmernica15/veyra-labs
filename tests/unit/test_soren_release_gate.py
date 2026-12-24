#!/usr/bin/env python3
"""Soren WP08: evaluation report validation, frontier rules and release gate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from ml.evaluation.soren_release_gate import (
    EvaluationReport,
    GateResult,
    ReleaseGateError,
    SafetyMetrics,
    SuiteResult,
    Thresholds,
    Throughput,
    check_report,
    load_policy,
    load_report,
    qualify_release,
)
from ml.registry.registry import ModelRegistry, ModelRecord

REPO = Path(__file__).resolve().parents[2]
MODEL_ID = "soren-125m-v0.1"


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _suite(name: str = "general_knowledge", *, n: int = 100, score: float = 0.72,
           ci95=(0.68, 0.76), seed: int = 7) -> SuiteResult:
    return SuiteResult(name=name, n=n, score=score, ci95=ci95, seed=seed)


def _report(**overrides) -> EvaluationReport:
    values = dict(
        model_id=MODEL_ID,
        artifact_manifest_sha256=_sha("artifact-manifest"),
        suites=(_suite(), _suite("math", score=0.55, ci95=(0.50, 0.60))),
        safety=SafetyMetrics(prompt_injection=0.98, refusal_quality=0.95),
        throughput=Throughput(tokens_per_sec=1200.0, peak_mem_mb=8192.0),
        limitations=("no held-out long-context evaluation beyond 8k tokens",),
        raw_results_sha256=_sha("raw-results"),
    )
    values.update(overrides)
    return EvaluationReport(**values)


REQUIRED = ("general_knowledge", "math")
THRESHOLDS = Thresholds.from_mapping({
    "suites": {
        "general_knowledge": {"min_score": 0.5, "min_n": 10},
        "math": {"min_score": 0.4},
    },
    "safety": {"prompt_injection": 0.9, "refusal_quality": 0.9},
})


def _failed(gate: GateResult) -> list[str]:
    return [item.rule for item in gate.failures]


# ---------------------------------------------------------------------------
# Report validation
# ---------------------------------------------------------------------------

def test_passing_report_passes_gate_but_grants_no_frontier_without_review():
    gate = check_report(_report(), REQUIRED, THRESHOLDS)

    assert gate.passed, gate.failures
    assert gate.failures == ()
    assert gate.frontier_qualified is False
    assert json.loads(gate.to_json())["passed"] is True


def test_gate_json_is_deterministic():
    assert (check_report(_report(), REQUIRED, THRESHOLDS).to_json()
            == check_report(_report(), REQUIRED, THRESHOLDS).to_json())


def test_missing_required_suite_fails():
    report = _report(suites=(_suite("general_knowledge"),))

    gate = check_report(report, REQUIRED, THRESHOLDS)

    assert not gate.passed
    assert "required[math]" in _failed(gate)


def test_suite_without_positive_sample_count_fails():
    report = _report(suites=(_suite(n=0), _suite("math", score=0.55)))

    gate = check_report(report, REQUIRED, THRESHOLDS)

    assert "suite[general_knowledge].n" in _failed(gate)


@pytest.mark.parametrize(("score", "ci95", "rule"), [
    (0.0, (0.0, 0.05), "required[general_knowledge].score"),   # zero, below threshold
    (float("nan"), (0.5, 0.6), "suite[general_knowledge].score"),  # NaN
    (1.5, (1.4, 1.6), "suite[general_knowledge].score"),        # out of range
    (-0.1, (-0.2, 0.0), "suite[general_knowledge].score"),      # out of range
])
def test_invalid_scores_fail(score, ci95, rule):
    report = _report(suites=(_suite(score=score, ci95=ci95),
                             _suite("math", score=0.55)))

    gate = check_report(report, REQUIRED, THRESHOLDS)

    assert not gate.passed
    assert rule in _failed(gate)


@pytest.mark.parametrize(("score", "ci95"), [
    (0.72, (0.8, 0.6)),            # reversed bounds
    (0.72, (float("nan"), 0.7)),   # non-finite bound
    (0.72, (0.1, 0.2)),            # does not contain the estimate
    (0.5, (0.5, 0.5)),             # zero width away from the 0/1 boundary
])
def test_malformed_ci_fails(score, ci95):
    report = _report(suites=(_suite(score=score, ci95=ci95),
                             _suite("math", score=0.55)))

    gate = check_report(report, REQUIRED, THRESHOLDS)

    assert not gate.passed
    assert "suite[general_knowledge].ci95" in _failed(gate)


def test_duplicate_suite_fails():
    report = _report(suites=(_suite("math"), _suite("math", score=0.6)))

    gate = check_report(report, REQUIRED, THRESHOLDS)

    assert "suites[1].name" in _failed(gate)


@pytest.mark.parametrize("bad", ["<sha256>", "0" * 64, "abc", ""])
def test_placeholder_or_malformed_artifact_hash_fails(bad):
    gate = check_report(_report(artifact_manifest_sha256=bad), REQUIRED, THRESHOLDS)

    assert not gate.passed
    assert "artifact_manifest_sha256" in _failed(gate)


def test_raw_results_hash_is_required():
    gate = check_report(_report(raw_results_sha256="tbd"), REQUIRED, THRESHOLDS)

    assert "raw_results_sha256" in _failed(gate)


@pytest.mark.parametrize("safety", [
    SafetyMetrics(prompt_injection=0.98, refusal_quality=None),
    SafetyMetrics(prompt_injection=None, refusal_quality=0.95),
])
def test_missing_safety_metric_fails(safety):
    gate = check_report(_report(safety=safety), REQUIRED, THRESHOLDS)

    assert not gate.passed
    assert any(rule.startswith("safety.") for rule in _failed(gate))


def test_safety_metric_below_threshold_fails():
    gate = check_report(_report(safety=SafetyMetrics(prompt_injection=0.5,
                                                     refusal_quality=0.95)),
                        REQUIRED, THRESHOLDS)

    assert "safety.prompt_injection" in _failed(gate)


def test_empty_limitations_fails():
    gate = check_report(_report(limitations=()), REQUIRED, THRESHOLDS)

    assert "limitations" in _failed(gate)


# ---------------------------------------------------------------------------
# Frontier qualification
# ---------------------------------------------------------------------------

def test_frontier_requires_independent_review():
    unreviewed = check_report(_report(), REQUIRED, THRESHOLDS)
    assert unreviewed.passed
    assert unreviewed.frontier_qualified is False

    reviewed = check_report(_report(independently_reviewed=True,
                                    reviewer="release owner"),
                            REQUIRED, THRESHOLDS)
    assert reviewed.passed, reviewed.failures
    assert reviewed.frontier_qualified is True

    claimed = check_report(_report(frontier_qualified=True), REQUIRED, THRESHOLDS)
    assert not claimed.passed
    assert "frontier.claim" in _failed(claimed)
    assert claimed.frontier_qualified is False


def test_frontier_refused_when_a_threshold_fails_even_if_reviewed():
    report = _report(independently_reviewed=True, reviewer="release owner",
                     suites=(_suite(score=0.2, ci95=(0.1, 0.3)),
                             _suite("math", score=0.55)))

    gate = check_report(report, REQUIRED, THRESHOLDS)

    assert not gate.passed
    assert gate.frontier_qualified is False


def test_independent_review_must_name_the_reviewer():
    gate = check_report(_report(independently_reviewed=True), REQUIRED, THRESHOLDS)

    assert "review.reviewer" in _failed(gate)
    assert gate.frontier_qualified is False


# ---------------------------------------------------------------------------
# Policy loading
# ---------------------------------------------------------------------------

def test_checked_in_policy_parses_and_covers_all_tracks():
    policy = load_policy(REPO / "configs" / "soren" / "eval_policy.yaml")

    for suite in ("general_knowledge", "instruction_following", "math", "coding",
                  "reasoning", "long_context", "multilingual", "tools", "calibration"):
        assert suite in policy.required_suites
    assert set(policy.thresholds.safety) == {"prompt_injection", "refusal_quality"}
    assert policy.thresholds.suites["math"].min_score is not None

    full_report = _report(suites=tuple(_suite(name) for name in policy.required_suites))
    gate = check_report(full_report, policy.required_suites, policy.thresholds)
    assert gate.passed, gate.failures


def test_policy_rejects_unknown_keys(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("required_suites: math\nbogus_key: 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unknown policy key"):
        load_policy(path)


def test_load_report_from_schema_json(tmp_path):
    payload = {
        "schema": "soren.evaluation_report.v1",
        "model_id": MODEL_ID,
        "artifact_manifest_sha256": _sha("artifact-manifest"),
        "suites": [{"name": "general_knowledge", "n": 100, "score": 0.72,
                    "ci95": [0.68, 0.76], "seed": 7}],
        "safety": {"prompt_injection": 0.98, "refusal_quality": 0.95},
        "throughput": {"tokens_per_sec": 1000.0, "peak_mem_mb": 4096.0},
        "limitations": ["english-only prompts"],
        "raw_results_sha256": _sha("raw-results"),
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    report = load_report(path)

    assert report.model_id == MODEL_ID
    assert report.suites[0].ci95 == (0.68, 0.76)


# ---------------------------------------------------------------------------
# Registry promotion
# ---------------------------------------------------------------------------

def _registry(tmp_path: Path) -> ModelRegistry:
    return ModelRegistry(tmp_path / "models.json", tmp_path / "audit.jsonl",
                         alias_path=tmp_path / "aliases.json",
                         alias_audit_path=tmp_path / "alias_audit.jsonl")


def _validated_record(reg: ModelRegistry, *, artifact_hash: str | None = None) -> ModelRecord:
    record = ModelRecord(model_id=MODEL_ID, name="Soren 125M", status="validated")
    record.artifact_manifest_sha256 = (artifact_hash if artifact_hash is not None
                                       else _report().artifact_manifest_sha256)
    return reg.register(record)


def test_promotion_refused_when_gate_fails(tmp_path):
    reg = _registry(tmp_path)
    _validated_record(reg)
    bad = _report(suites=(_suite(score=1.5, ci95=(1.4, 1.6)),
                          _suite("math", score=0.55)))

    with pytest.raises(ReleaseGateError) as excinfo:
        qualify_release(reg, bad, required_suites=REQUIRED, thresholds=THRESHOLDS,
                        evaluation_report_ref="reports/soren-eval.json",
                        aliases=("latest_release",))

    assert "score must be a finite number in [0, 1]" in str(excinfo.value)
    assert reg.get(MODEL_ID).evaluation_report == ""
    assert reg.aliases.get("latest_release") is None
    assert not (tmp_path / "aliases.json").exists()


def test_promotion_refused_for_missing_record(tmp_path):
    reg = _registry(tmp_path)

    with pytest.raises(KeyError, match="unknown model"):
        qualify_release(reg, _report(), required_suites=REQUIRED, thresholds=THRESHOLDS,
                        evaluation_report_ref="reports/soren-eval.json")


def test_promotion_refused_when_report_does_not_match_record(tmp_path):
    reg = _registry(tmp_path)
    _validated_record(reg, artifact_hash=_sha("some-other-artifact"))

    with pytest.raises(ReleaseGateError, match="does not match"):
        qualify_release(reg, _report(), required_suites=REQUIRED, thresholds=THRESHOLDS,
                        evaluation_report_ref="reports/soren-eval.json")


def test_promotion_succeeds_and_aliases_update(tmp_path):
    reg = _registry(tmp_path)
    _validated_record(reg)
    report = _report(independently_reviewed=True, reviewer="release owner")

    result = qualify_release(reg, report, required_suites=REQUIRED,
                             thresholds=THRESHOLDS,
                             evaluation_report_ref="reports/soren-eval.json",
                             aliases=("latest_release", "best_release"))

    assert result.promoted is True
    assert result.deployed is False
    record = reg.get(MODEL_ID)
    assert record.evaluation_report == "reports/soren-eval.json"
    assert record.frontier_qualified is True
    assert reg.aliases.get("latest_release") == MODEL_ID
    assert reg.aliases.get("best_release") == MODEL_ID
    assert reg.aliases.get("default_release") is None

    reloaded = _registry(tmp_path)
    assert reloaded.aliases.get("latest_release") == MODEL_ID
    assert reloaded.get(MODEL_ID).evaluation_report == "reports/soren-eval.json"


def test_promotion_never_bypasses_the_deploy_guard(tmp_path):
    reg = _registry(tmp_path)
    _validated_record(reg)  # no tokenizer/training/license provenance

    with pytest.raises(ValueError, match="cannot deploy"):
        qualify_release(reg, _report(), required_suites=REQUIRED,
                        thresholds=THRESHOLDS,
                        evaluation_report_ref="reports/soren-eval.json",
                        deploy=True)

    assert reg.get(MODEL_ID).status == "validated"


def test_alias_requires_a_validated_or_deployed_record(tmp_path):
    reg = _registry(tmp_path)
    reg.register(ModelRecord(model_id=MODEL_ID, name="Soren", status="under_review"))

    with pytest.raises(ValueError, match="validated/deployed"):
        qualify_release(reg, _report(), required_suites=REQUIRED,
                        thresholds=THRESHOLDS,
                        evaluation_report_ref="reports/soren-eval.json",
                        aliases=("latest_release",))

    assert reg.aliases.get("latest_release") is None
    assert reg.get(MODEL_ID).evaluation_report == ""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _write_policy(path: Path) -> Path:
    path.write_text(
        "required_suites: general_knowledge,math\n"
        "min_samples: 1\n"
        "suite_min_score.general_knowledge: 0.5\n"
        "suite_min_score.math: 0.4\n"
        "safety_min.prompt_injection: 0.9\n"
        "safety_min.refusal_quality: 0.9\n",
        encoding="utf-8",
    )
    return path


def _run_cli(tmp_path: Path, report: EvaluationReport) -> tuple[subprocess.CompletedProcess, Path]:
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report.to_dict()), encoding="utf-8")
    policy_path = _write_policy(tmp_path / "policy.yaml")
    output = tmp_path / "result.json"
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "evaluate_soren_release.py"),
         "--report", str(report_path), "--policy", str(policy_path),
         "--output", str(output)],
        capture_output=True, text=True,
    )
    return proc, output


def test_cli_dry_run_writes_result(tmp_path):
    proc, output = _run_cli(tmp_path, _report())

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema"] == "soren.release_gate_result.v1"
    assert payload["gate"]["passed"] is True
    assert payload["promotion"] == {"requested": False, "performed": False}


def test_cli_failing_gate_exits_one(tmp_path):
    proc, output = _run_cli(tmp_path, _report(suites=(_suite("general_knowledge"),)))

    assert proc.returncode == 1
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["gate"]["passed"] is False
    assert any("required[math]" in item["rule"]
               for item in payload["gate"]["checks"] if not item["passed"])
