#!/usr/bin/env python3
"""Soren WP53: held-out fixture suites, offline checkpoint evaluation, GGUF stub.

Everything here is offline and uses only tiny fixtures:

- the ``--list`` CLIs load no backend and touch no network;
- fixture-suite scoring is exercised on a *scripted* backend whose canned
  answers are labelled as such (those scores measure the deterministic
  checkers, never a model);
- the real-backend path is exercised on a tiny locally-saved checkpoint
  through ``NativeVeyraBackend`` + ``ModelService``;
- the GGUF exporter is a documented stub: tests assert it writes an honest
  export manifest (validated against the safetensors header) and refuses
  to fake a ``.gguf`` binary.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from typing import Mapping, Sequence

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from ml.evaluation.soren_eval_runner import evaluate_checker, load_tasks_dir
from ml.evaluation.soren_release_gate import (
    EvaluationReport,
    check_report,
    load_policy,
)
from ml.models.loader import save_safetensors_checkpoint
from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
from ml.serving.backends import GenerationResult, manifest_sha256
from ml.tokenizer.artifacts import sha256_file

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures" / "soren_eval_tasks"
EVAL_SCRIPT = REPO / "scripts" / "eval_soren_checkpoint.py"
EXPORT_SCRIPT = REPO / "scripts" / "export_gguf.py"
RUN_EVAL_SCRIPT = REPO / "scripts" / "run_soren_eval.py"
DEFAULT_POLICY = REPO / "configs" / "soren" / "eval_policy.yaml"


def _load_script_module(name: str, filename: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


eval_checkpoint = _load_script_module("eval_soren_checkpoint", "eval_soren_checkpoint.py")
export_gguf = _load_script_module("export_gguf", "export_gguf.py")


# ---------------------------------------------------------------------------
# Scripted backend (labelled test double - NOT a model)
# ---------------------------------------------------------------------------

#: Correct canned answer per fixture task id, for the scripted backend only.
CORRECT_BY_ID: dict[str, str] = {
    "chat-greeting-01": "Hello! How can I help you today?",
    "chat-capital-france-02": "Paris",
    "chat-capital-japan-03": "Tokyo",
    "chat-water-04": "Water is made of hydrogen and oxygen, with the formula H2O.",
    "chat-photosynthesis-05": "Photosynthesis is how plants use sunlight to make food energy.",
    "chat-thanks-06": "You're welcome!",
    "code-add-01": "def add(a, b):\n    return a + b\n",
    "code-reverse-01": "def reverse_text(s):\n    return s[::-1]\n",
    "code-is-even-02": "def is_even(n):\n    return n % 2 == 0\n",
    "code-square-03": "def square(x):\n    return x * x\n",
    "code-larger-of-two-04": "def larger_of_two(a, b):\n    return a if a >= b else b\n",
    "math-sum-01": "42",
    "math-product-02": "42",
    "math-difference-03": "42",
    "math-notebooks-04": "8",
    "math-apples-05": "23",
    "math-tram-06": "41",
    "math-cookies-07": "12",
    "math-library-08": "106",
    "math-garden-09": "62",
    "json-status-01": '{"status": "ok", "count": 3}',
}


class ScriptedBackend:
    """Fake backend returning one canned answer per prompt (test double)."""

    def __init__(self, answers: Mapping[str, str]) -> None:
        self.answers = dict(answers)
        self.calls: list[str] = []

    def generate(self, prompt, *, max_tokens, temperature=1.0, **kwargs):
        self.calls.append(prompt)
        text = self.answers.get(prompt, "wrong")
        return GenerationResult(
            text=text,
            finish_reason="stop",
            prompt_tokens=len(prompt.split()),
            completion_tokens=max(1, len(text.split())),
        )


def _correct_scripted_backend(grouped: Mapping[str, Sequence]) -> ScriptedBackend:
    answers = {}
    for tasks in grouped.values():
        for task in tasks:
            # KeyError here means a new fixture task has no scripted answer yet.
            answers[task.prompt] = CORRECT_BY_ID[task.id]
    return ScriptedBackend(answers)


# ---------------------------------------------------------------------------
# eval CLI --list (offline, no backend loaded)
# ---------------------------------------------------------------------------


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args], capture_output=True, text=True, cwd=REPO, timeout=300
    )


def test_run_soren_eval_list_shows_expanded_suites_offline() -> None:
    proc = _run_cli([str(RUN_EVAL_SCRIPT), "--tasks-dir", str(FIXTURES), "--list"])

    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("5 suite(s), 21 task(s)")
    for suite in ("chat", "code", "coding", "math", "structured_output"):
        assert f"suite {suite}:" in proc.stdout


def test_eval_checkpoint_list_shows_expanded_suites_offline() -> None:
    proc = _run_cli([str(EVAL_SCRIPT), "--tasks-dir", str(FIXTURES), "--list"])

    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("5 suite(s), 21 task(s)")
    for suite in ("chat", "code", "coding", "math", "structured_output"):
        assert f"suite {suite}:" in proc.stdout
    assert "chat-capital-france-02" in proc.stdout
    assert "code-reverse-01 (python_test)" in proc.stdout


def test_eval_checkpoint_without_checkpoint_or_list_is_an_error() -> None:
    proc = _run_cli([str(EVAL_SCRIPT), "--tasks-dir", str(FIXTURES)])

    assert proc.returncode == 2
    assert "--checkpoint is required" in proc.stderr


# ---------------------------------------------------------------------------
# Fixture suites: parse, shape, deterministic checkers on a scripted backend
# ---------------------------------------------------------------------------


def test_fixture_suites_parse_and_cover_the_wp53_tracks() -> None:
    for name in ("chat.jsonl", "math.jsonl", "code.jsonl"):
        assert (FIXTURES / name).is_file(), name

    grouped = load_tasks_dir(FIXTURES)
    total = sum(len(tasks) for tasks in grouped.values())

    assert set(grouped) >= {"chat", "math", "code", "coding", "structured_output"}
    assert total < 60
    assert all(task.suite == name for name, tasks in grouped.items() for task in tasks)
    # chat uses only exact/regex checkers; code is entirely sandboxed python_test.
    assert {task.checker["type"] for task in grouped["chat"]} <= {"exact_match", "regex"}
    assert {task.checker["type"] for task in grouped["code"]} == {"python_test"}
    assert {task.checker["type"] for task in grouped["coding"]} == {"python_test"}
    # Original GSM-style word problems were added to math (numeric checkers).
    math_ids = {task.id for task in grouped["math"]}
    assert {"math-notebooks-04", "math-apples-05", "math-tram-06",
            "math-cookies-07", "math-library-08", "math-garden-09"} <= math_ids
    added_math_ids = {"math-notebooks-04", "math-apples-05", "math-tram-06",
                      "math-cookies-07", "math-library-08", "math-garden-09"}
    assert {task.checker["type"] for task in grouped["math"]
            if task.id in added_math_ids} == {"numeric"}


def test_checkers_are_deterministic_on_the_scripted_backend() -> None:
    grouped = load_tasks_dir(FIXTURES)
    backend = _correct_scripted_backend(grouped)

    suites, raw, throughput = eval_checkpoint.evaluate_backend(
        backend, grouped, seed=7, max_new_tokens=64
    )

    # Scripted (canned) correct answers pass every deterministic checker,
    # including the sandboxed python_test suites. This measures the
    # checkers against known-good completions - it is NOT a model score.
    assert {suite.name: suite.score for suite in suites} == {
        name: 1.0 for name in grouped
    }
    assert {suite.name: suite.n for suite in suites} == {
        name: len(tasks) for name, tasks in grouped.items()
    }
    assert all(suite.seed == 7 for suite in suites)
    assert all(suite.ci95[0] <= suite.score <= suite.ci95[1] for suite in suites)
    assert len(backend.calls) == sum(len(tasks) for tasks in grouped.values())
    assert len(raw) == len(backend.calls)
    assert throughput.get("tokens_per_sec", 0.0) > 0.0

    # Same checker + same response -> same outcome, every time.
    checker = {"type": "regex", "pattern": r"\b42\b"}
    outcomes = [evaluate_checker(checker, "the answer is 42") for _ in range(3)]
    assert len(set(outcomes)) == 1 and outcomes[0].passed


def test_scripted_wrong_answers_fail_deterministically() -> None:
    grouped = load_tasks_dir(FIXTURES)
    subset = {
        "chat": grouped["chat"],
        "math": grouped["math"],
        "code": grouped["code"][:1],
    }
    backend = ScriptedBackend({})  # every prompt gets the canned "wrong"

    suites, _raw, _throughput = eval_checkpoint.evaluate_backend(
        backend, subset, seed=0, max_new_tokens=16
    )

    assert {suite.name: suite.score for suite in suites} == {
        "chat": 0.0,
        "math": 0.0,
        "code": 0.0,
    }


# ---------------------------------------------------------------------------
# Report: gate *schema* validation (not policy thresholds)
# ---------------------------------------------------------------------------


def test_report_passes_gate_schema_validation_not_thresholds(tmp_path: Path) -> None:
    grouped = load_tasks_dir(FIXTURES)
    # Labelled scripted backend: this report measures the checkers only.
    backend = _correct_scripted_backend(grouped)
    artifact_hashes = {
        "weights": hashlib.sha256(b"wp53 tiny weights fixture").hexdigest(),
        "tokenizer": hashlib.sha256(b"wp53 tiny tokenizer fixture").hexdigest(),
    }
    raw_path = tmp_path / "eval.raw.jsonl"

    payload, raw = eval_checkpoint.evaluate_to_report(
        backend,
        grouped,
        model_id="soren-tiny-scripted-test",
        artifact_hashes=artifact_hashes,
        seed=3,
        max_new_tokens=64,
        limitations=(
            "SCRIPTED TEST BACKEND labelled as such: scores measure the deterministic "
            "checkers against canned answers, not any model.",
        ),
        raw_results_path=raw_path,
    )

    assert payload["schema"] == "soren.evaluation_report.v1"
    assert payload["model_id"] == "soren-tiny-scripted-test"
    assert payload["artifact_manifest_sha256"] == manifest_sha256(artifact_hashes)
    for suite in payload["suites"]:
        assert suite["n"] == len(grouped[suite["name"]])
        assert 0.0 <= suite["score"] <= 1.0
        assert suite["ci95"][0] <= suite["score"] <= suite["ci95"][1]
        assert suite["seed"] == 3
    assert payload["throughput"]["tokens_per_sec"] > 0.0
    assert payload["limitations"], "limitations must be a non-empty honest scope statement"
    assert any("SCRIPTED TEST BACKEND" in text for text in payload["limitations"])
    assert any("near zero" in text for text in payload["limitations"])
    assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == payload["raw_results_sha256"]
    assert len(raw) == sum(len(tasks) for tasks in grouped.values())

    # Schema validation proper: the payload parses as an EvaluationReport...
    report = EvaluationReport.from_dict(payload)
    gate = check_report(report)  # no required suites / thresholds supplied
    # ...and every schema rule passes. The only allowed failures are the
    # honestly-unmeasured safety metrics (no fixture suite measures them,
    # so they are omitted, never inferred) and, on platforms that cannot
    # report it, peak memory. Policy thresholds are NOT asserted here.
    allowed_failures = {
        "safety.prompt_injection",
        "safety.refusal_quality",
        "throughput.peak_mem_mb",
    }
    failed_rules = {item.rule for item in gate.failures}
    assert failed_rules <= allowed_failures, gate.failures
    assert "safety" not in payload or payload["safety"] == {}

    # With the predeclared policy the same report fails on missing required
    # suites - that is threshold/policy enforcement, a separate concern.
    policy = load_policy(DEFAULT_POLICY)
    policy_gate = check_report(report, policy.required_suites, policy.thresholds)
    assert not policy_gate.passed
    assert any(
        item.rule.startswith("required[") for item in policy_gate.failures
    )


# ---------------------------------------------------------------------------
# Tiny real checkpoint: NativeVeyraBackend + ModelService, offline
# ---------------------------------------------------------------------------

TINY_RELEASE_ID = "soren-tiny-wp53-test"
TINY_REVISION = "a" * 40
TINY_VOCAB = (
    "<unk>", "</s>", "<pad>", "hello", "world", "the", "quick", "brown", "fox", "jumps",
)


def _write_wordlevel_tokenizer(path: Path, *, extra: tuple[str, ...] = ()) -> Tokenizer:
    tokens = TINY_VOCAB + tuple(extra)
    tokenizer = Tokenizer(
        models.WordLevel(
            vocab={token: index for index, token in enumerate(tokens)},
            unk_token="<unk>",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path))
    return tokenizer


@pytest.fixture()
def tiny_checkpoint(tmp_path: Path) -> dict:
    tokenizer_path = tmp_path / "tokenizer.json"
    _write_wordlevel_tokenizer(tokenizer_path)
    config = Veyra007Config(
        architecture_version="veyra-007",
        vocab_size=len(TINY_VOCAB),
        context_length=64,
        embed_dim=32,
        num_layers=1,
        num_heads=4,
        num_kv_heads=2,
        intermediate_dim=64,
        qk_norm=True,
        tie_word_embeddings=True,
        mtp_num_heads=0,
    )
    torch.manual_seed(0)
    model = Veyra007ForCausalLM(config).eval()
    checkpoint = tmp_path / "checkpoint"
    save_safetensors_checkpoint(
        checkpoint,
        model,
        {
            "architecture_version": config.architecture_version,
            "config": config.to_dict(),
            "vocab_size": config.vocab_size,
            "model_id": TINY_RELEASE_ID,
            "revision": TINY_REVISION,
            "license": "Apache-2.0",
            "step": 1,
            "tokenizer_sha256": sha256_file(tokenizer_path),
        },
    )
    return {"checkpoint": checkpoint, "tokenizer": tokenizer_path, "config": config}


def test_checkpoint_backend_loads_tiny_checkpoint_offline(
    tiny_checkpoint: dict, tmp_path: Path
) -> None:
    backend, service, record = eval_checkpoint.build_checkpoint_backend(
        tiny_checkpoint["checkpoint"],
        tiny_checkpoint["tokenizer"],
        registry_dir=tmp_path / "eval-registry",
    )
    try:
        assert record.model_id == TINY_RELEASE_ID
        assert backend.ready()
        assert backend.metadata.model_id == TINY_RELEASE_ID
        assert backend.metadata.is_local is True
        # Resolved through the ModelService catalog, exactly as serving does.
        assert service.backend_for(TINY_RELEASE_ID) is backend
        assert service.entry(TINY_RELEASE_ID).selectable is True
        assert backend.metadata.artifact_manifest["weights"] == record.sha256
        assert backend.metadata.artifact_manifest["tokenizer"] == record.tokenizer_sha256

        grouped = load_tasks_dir(FIXTURES)
        suites, raw, throughput = eval_checkpoint.evaluate_backend(
            backend, grouped, seed=0, max_new_tokens=4
        )
        # The pipeline runs end-to-end offline on the real (tiny, untrained)
        # backend. Scores are whatever this checkpoint earns - expected
        # near zero - so only n/seed/CI well-formedness is asserted.
        assert {suite.name: suite.n for suite in suites} == {
            name: len(tasks) for name, tasks in grouped.items()
        }
        assert all(0.0 <= suite.score <= 1.0 for suite in suites)
        assert all(suite.ci95[0] <= suite.score <= suite.ci95[1] for suite in suites)
        assert len(raw) == sum(len(tasks) for tasks in grouped.values())
        assert throughput.get("tokens_per_sec", 0.0) > 0.0
    finally:
        backend.unload()


# ---------------------------------------------------------------------------
# GGUF export stub: honest manifest, no fake binary
# ---------------------------------------------------------------------------


def test_export_stub_manifest_matches_safetensors_header(
    tiny_checkpoint: dict, tmp_path: Path
) -> None:
    from safetensors import safe_open

    checkpoint = tiny_checkpoint["checkpoint"]
    output = tmp_path / "gguf_export_manifest.json"

    manifest = export_gguf.write_export_manifest(
        checkpoint, output, tiny_checkpoint["tokenizer"], quantization="Q8_0"
    )

    assert json.loads(output.read_text(encoding="utf-8")) == manifest
    # Stub honesty: explicitly no GGUF artifact.
    assert manifest["status"] == "stub_no_gguf_produced"
    assert manifest["gguf_produced"] is False
    assert manifest["gguf_path"] is None
    assert "llama.cpp" in manifest["reason"]
    assert manifest["quantization_plan"]["applied"] is False
    assert manifest["quantization_plan"]["status"] == "planned_not_applied"
    assert list(tmp_path.rglob("*.gguf")) == []

    # Tensor inventory is accurate against the safetensors header.
    weights = checkpoint / "model.safetensors"
    with safe_open(str(weights), framework="pt") as handle:
        expected = {
            name: (list(handle.get_slice(name).get_shape()), str(handle.get_slice(name).get_dtype()))
            for name in handle.keys()
        }
        header_metadata = handle.metadata() or {}
    described = {
        tensor["name"]: (tensor["shape"], tensor["dtype"]) for tensor in manifest["tensors"]
    }
    assert described == expected
    assert manifest["tensor_count"] == len(expected)
    assert manifest["stored_tensor_numel"] == sum(
        int(torch.Size(shape).numel()) if shape else 1 for shape, _dtype in expected.values()
    )
    assert manifest["safetensors_metadata"]["architecture_version"] == (
        header_metadata.get("architecture_version")
    )

    # Manifest/tokenizer binding is verified against the actual files.
    assert manifest["weights"]["sha256"] == sha256_file(weights)
    assert manifest["tokenizer"]["sha256"] == sha256_file(tiny_checkpoint["tokenizer"])
    assert manifest["tokenizer"]["vocab_size"] == tiny_checkpoint["config"].vocab_size
    assert manifest["artifact_manifest_sha256"] == manifest_sha256(
        manifest["artifact_manifest"]
    )
    assert manifest["model_id"] == TINY_RELEASE_ID


def test_export_stub_refuses_fake_gguf_output(
    tiny_checkpoint: dict, tmp_path: Path
) -> None:
    fake = tmp_path / "model.gguf"

    with pytest.raises(export_gguf.GgufExportRefusedError, match="refusing to fake a .gguf"):
        export_gguf.write_export_manifest(
            tiny_checkpoint["checkpoint"], fake, tiny_checkpoint["tokenizer"]
        )
    assert not fake.exists()

    proc = _run_cli([
        str(EXPORT_SCRIPT),
        "--checkpoint", str(tiny_checkpoint["checkpoint"]),
        "--tokenizer", str(tiny_checkpoint["tokenizer"]),
        "--output", str(fake),
    ])
    assert proc.returncode == 2
    assert "refusing to fake a .gguf" in proc.stderr
    assert not fake.exists()
    assert list(tmp_path.rglob("*.gguf")) == []


def test_export_stub_cli_writes_manifest_and_says_so(
    tiny_checkpoint: dict, tmp_path: Path
) -> None:
    output = tmp_path / "manifest.json"
    proc = _run_cli([
        str(EXPORT_SCRIPT),
        "--checkpoint", str(tiny_checkpoint["checkpoint"]),
        "--tokenizer", str(tiny_checkpoint["tokenizer"]),
        "--output", str(output),
    ])

    assert proc.returncode == 0, proc.stderr
    assert "STUB: no .gguf binary was produced" in proc.stdout
    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert manifest["gguf_produced"] is False
    assert list(tmp_path.rglob("*.gguf")) == []


def test_export_stub_refuses_swapped_tokenizer(
    tiny_checkpoint: dict, tmp_path: Path
) -> None:
    other = tmp_path / "other-tokenizer.json"
    _write_wordlevel_tokenizer(other, extra=("different",))

    with pytest.raises(ValueError, match="tokenizer"):
        export_gguf.inspect_checkpoint(tiny_checkpoint["checkpoint"], other)
