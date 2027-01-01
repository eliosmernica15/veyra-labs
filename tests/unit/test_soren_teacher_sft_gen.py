#!/usr/bin/env python3
"""Soren WP52: teacher SFT generation script (scripts/gen_teacher_sft.py).

All generation here uses mock generator objects only: no model is loaded, no
weights are downloaded and the network is never touched. The real CPU teacher
is exercised only by the manually dispatched workflow
``.github/workflows/gen-teacher-sft.yml``.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import pytest

import scripts.gen_teacher_sft as gen
from ml.data.soren_dataset_manifest import verify_manifest
from ml.foundation.teacher_catalog import get_teacher, validate_teacher_generation_record
from ml.foundation.teacher_distillation import (
    SealedPromptRefused,
    read_demonstrations_jsonl,
    validate_generation_record,
)
from scripts.gen_teacher_sft import (
    DOMAINS,
    SEED_PROMPTS,
    build_parser,
    build_pool,
    evaluate_output,
    expanded_prompt_tasks,
    is_echo,
    load_prompts_file,
    main,
    resolve_teacher,
    run_generation,
    seed_prompt_tasks,
    select_prompts,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TEACHER_ID = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
REF = "license-review-wp52-2026-12-27"
CREATED = "2026-12-27T00:00:00Z"
PARAMS = {"max_new_tokens": 64, "temperature": 0.0, "seed": 0}


def _good_output(prompt: str) -> str:
    """A unique, clean mock answer per prompt (never an echo of the prompt)."""
    return (
        f"A clear and helpful explanation about {prompt} that gives practical "
        "detail and a concrete example for the reader to follow."
    )


class MockGenerator:
    """TeacherGenerator-protocol mock: dict-, callable- or list-backed."""

    def __init__(self, outputs):
        self._outputs = outputs
        self.calls = []

    def generate(self, prompt, params):
        self.calls.append((prompt, dict(params)))
        if isinstance(self._outputs, dict):
            return self._outputs[prompt]
        if callable(self._outputs):
            return self._outputs(prompt)
        return self._outputs[len(self.calls) - 1]


def _boom(*args, **kwargs):
    raise AssertionError("the real CPU teacher must never be constructed in tests")


# ---------------------------------------------------------------------------
# Seed prompt pool
# ---------------------------------------------------------------------------


def test_seed_pool_shape_and_dedup():
    assert len(SEED_PROMPTS) == 120
    assert Counter(domain for domain, _ in SEED_PROMPTS) == {name: 24 for name in DOMAINS}
    prompts = [prompt for _, prompt in SEED_PROMPTS]
    assert len({prompt.casefold() for prompt in prompts}) == 120
    assert all(prompt.strip() and len(prompt) < 400 for prompt in prompts)

    pool = build_pool(120)
    assert len(pool) == 120
    digests = [entry.prompt_sha256 for entry in pool]
    assert len(set(digests)) == 120
    for entry in pool:
        assert entry.prompt_sha256 == hashlib.sha256(entry.prompt.encode()).hexdigest()
        assert {source.uri for source in entry.sources} == {gen.SEED_SOURCE_URI}

    # A duplicate of a seed prompt (sorted first in its domain, so both copies
    # are selected) folds into one pool entry instead of duplicating it.
    first_greeting = sorted(p for d, p in SEED_PROMPTS if d == "greeting")[0]
    duplicate = {
        "prompt": first_greeting,
        "domain": "greeting",
        "source_uri": "prompts-file:dup.jsonl",
        "source_license": "CC0-1.0",
    }
    assert len(build_pool(120, [duplicate])) == 119


def test_selection_is_balanced_and_deterministic():
    selected = select_prompts(seed_prompt_tasks(), 10)
    assert Counter(task["domain"] for task in selected) == {name: 2 for name in DOMAINS}
    seven = select_prompts(seed_prompt_tasks(), 7)
    counts = Counter(task["domain"] for task in seven)
    assert max(counts.values()) - min(counts.get(name, 0) for name in DOMAINS) <= 1
    assert select_prompts(seed_prompt_tasks(), 25) == select_prompts(seed_prompt_tasks(), 25)
    with pytest.raises(ValueError, match="exceeds"):
        build_pool(121)
    with pytest.raises(ValueError, match="positive"):
        build_pool(0)


# ---------------------------------------------------------------------------
# Teacher resolution: catalog pin + CPU gate + required review reference
# ---------------------------------------------------------------------------


def test_resolve_teacher_gates():
    entry = resolve_teacher(TEACHER_ID, REF)
    assert entry.revision == REVISION == get_teacher(TEACHER_ID).revision
    assert resolve_teacher("Qwen/Qwen3-1.7B", REF).revision  # also CPU-feasible
    # The run-scoped confirmation never upgrades the catalog entry.
    assert get_teacher(TEACHER_ID).license_verified is False

    with pytest.raises(ValueError, match="i-confirm-review"):
        resolve_teacher(TEACHER_ID, "")
    with pytest.raises(ValueError, match="i-confirm-review"):
        resolve_teacher(TEACHER_ID, "   ")
    with pytest.raises(ValueError, match="CPU-feasible"):
        resolve_teacher("Qwen/Qwen3-4B-Instruct-2507", REF)
    with pytest.raises(ValueError, match="pinned"):
        resolve_teacher("Qwen/Qwen4-35B-A3B", REF)
    with pytest.raises(KeyError):
        resolve_teacher("example/nope", REF)


def test_cli_refuses_without_review_ref_and_loads_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gen, "load_cpu_teacher", _boom)
    out = tmp_path / "out" / "demonstrations.jsonl"
    assert main([
        "--teacher", TEACHER_ID,
        "--output", str(out),
        "--execute",
    ]) == 2
    assert "i-confirm-review" in capsys.readouterr().err
    assert not out.exists()
    assert not out.parent.exists()


def test_cpu_teacher_refuses_unpinned_revision_before_download():
    with pytest.raises(ValueError, match="40-character"):
        gen.CpuTeacherGenerator(TEACHER_ID, "main")


# ---------------------------------------------------------------------------
# Record schema + deterministic filters (mock generator only)
# ---------------------------------------------------------------------------


def test_record_schema_validation_with_mock_generator():
    pool = build_pool(5)
    generator = MockGenerator(_good_output)
    records = run_generation(
        pool,
        generator,
        entry=resolve_teacher(TEACHER_ID, REF),
        license_review_ref=REF,
        generation_params=PARAMS,
        created_utc=CREATED,
    )
    assert len(generator.calls) == 5
    assert len(records) == 5
    for record in records:
        assert validate_generation_record(record) == []
        assert validate_teacher_generation_record(record) == []
        assert record["teacher_model_id"] == TEACHER_ID
        assert record["teacher_revision"] == REVISION
        assert record["license_review_ref"] == REF
        assert record["filter_decision"] == "kept"
        assert record["filter_reasons"] == []
        assert record["prompt_sha256"] == hashlib.sha256(record["prompt"].encode()).hexdigest()
        assert record["output_sha256"] == hashlib.sha256(record["output"].encode()).hexdigest()


def test_filter_decisions_empty_echo_repetition_refusal():
    pool = build_pool(4)
    prompts = [entry.prompt for entry in pool]
    outputs = {
        prompts[0]: "",
        prompts[1]: prompts[1],  # exact echo of the prompt
        prompts[2]: "word " * 60,
        prompts[3]: "I'm sorry, but I cannot assist with that request.",
    }
    records = run_generation(
        pool,
        MockGenerator(outputs),
        entry=resolve_teacher(TEACHER_ID, REF),
        license_review_ref=REF,
        generation_params=PARAMS,
        created_utc=CREATED,
    )
    expected = ["empty_output", "echo_output", "repetitive_output", "refusal_detected"]
    for record, reason in zip(records, expected):
        assert validate_generation_record(record) == []
        assert record["filter_decision"] == "rejected"
        assert reason in record["filter_reasons"]
        assert "output" not in record  # rejected outputs are never persisted
    assert is_echo("Hello   there", "hello there") is True
    assert evaluate_output("q?", "q?", gen.DeterministicFilter()).decision == "rejected"


# ---------------------------------------------------------------------------
# CLI modes
# ---------------------------------------------------------------------------


def test_dry_run_executes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gen, "load_cpu_teacher", _boom)
    out = tmp_path / "out" / "demonstrations.jsonl"
    assert main([
        "--teacher", TEACHER_ID,
        "--i-confirm-review", REF,
        "--num-prompts", "5",
        "--output", str(out),
    ]) == 0
    printed = capsys.readouterr().out
    assert "dry-run" in printed
    assert TEACHER_ID in printed
    assert REF in printed
    assert not out.exists()
    assert not out.parent.exists()


def test_execute_with_mock_writes_demonstrations_and_manifest(tmp_path, monkeypatch, capsys):
    loaded = {}

    def fake_load(entry, *, cache_dir=None):
        loaded["entry"] = entry
        loaded["cache_dir"] = cache_dir
        return MockGenerator(_good_output)

    monkeypatch.setattr(gen, "load_cpu_teacher", fake_load)
    out_dir = tmp_path / "run"
    out = out_dir / "demonstrations.jsonl"
    assert main([
        "--teacher", TEACHER_ID,
        "--i-confirm-review", REF,
        "--num-prompts", "5",
        "--output", str(out),
        "--created-utc", CREATED,
        "--execute",
    ]) == 0
    assert loaded["entry"].model_id == TEACHER_ID
    assert loaded["entry"].revision == REVISION

    printed = capsys.readouterr().out
    assert "kept=5 rejected=0" in printed
    for name in ("demonstrations.jsonl", "generation_records.jsonl", "dataset_manifest.json", "distillation_summary.json"):
        assert (out_dir / name).is_file(), name
    rows = read_demonstrations_jsonl(out)
    assert len(rows) == 5
    assert all(row["license_review_ref"] == REF for row in rows)
    assert all(row["teacher_revision"] == REVISION for row in rows)
    summary = json.loads((out_dir / "distillation_summary.json").read_text(encoding="utf-8"))
    assert summary["teacher"] == {"model_id": TEACHER_ID, "revision": REVISION, "license_review_ref": REF}
    verify_manifest(out_dir / "dataset_manifest.json", summary["dataset_manifest_sha256"])


def test_cli_has_no_token_argument_and_caps_tokens():
    parser = build_parser()
    option_strings = set(parser._option_string_actions)
    assert not option_strings & {"--token", "--hf-token", "--huggingface-token", "--api-token", "--api-key"}
    assert main([
        "--teacher", TEACHER_ID,
        "--i-confirm-review", REF,
        "--num-prompts", "5",
        "--max-new-tokens", "9999",
        "--output", "unused.jsonl",
    ]) == 2


# ---------------------------------------------------------------------------
# Optional prompts file
# ---------------------------------------------------------------------------


def test_prompts_file_minimal_objects_and_sealed_refusal(tmp_path, capsys):
    prompts = tmp_path / "extra.jsonl"
    prompts.write_text(
        json.dumps({"prompt": "Explain why leaves rustle in a light breeze.", "domain": "general"})
        + "\n"
        + json.dumps("Name a primary colour and describe it briefly.")
        + "\n",
        encoding="utf-8",
    )
    tasks = load_prompts_file(prompts)
    assert len(tasks) == 2
    assert tasks[0]["source_uri"] == "prompts-file:extra.jsonl"
    assert main([
        "--teacher", TEACHER_ID,
        "--i-confirm-review", REF,
        "--num-prompts", "122",
        "--prompts-file", str(prompts),
        "--output", str(tmp_path / "out" / "demonstrations.jsonl"),
    ]) == 0
    assert "prompts: 122" in capsys.readouterr().out

    sealed = tmp_path / "sealed.jsonl"
    sealed.write_text(
        json.dumps({"prompt": "A held-out question.", "split": "test"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(SealedPromptRefused):
        build_pool(121, load_prompts_file(sealed))
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_prompts_file(bad)


# ---------------------------------------------------------------------------
# Source / workflow safety scans
# ---------------------------------------------------------------------------


def test_no_remote_code_and_no_committed_weights():
    script_text = Path(gen.__file__).read_text(encoding="utf-8")
    assert "trust_remote_code=False" in script_text
    assert "trust_remote_code=True" not in script_text
    assert "local_files_only=True" in script_text  # load only after download
    assert "snapshot_download" in script_text

    workflow_text = (REPO_ROOT / ".github" / "workflows" / "gen-teacher-sft.yml").read_text(encoding="utf-8")
    assert "timeout-minutes: 330" in workflow_text
    assert "secrets.HF_TOKEN" in workflow_text
    assert "eliosmernica15/soren-datasets" in workflow_text
    assert "sft/${{ inputs.teacher }}/${{ github.run_id }}" in workflow_text
    assert "${{ runner.temp }}/hf-cache" in workflow_text  # weights live in runner temp
    assert "trust_remote_code=True" not in workflow_text

    result = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60, check=False
    )
    if result.returncode == 0:
        tracked = [line for line in result.stdout.splitlines() if line.strip()]
        # Teacher-weight formats / Hub-cache paths only: the repo legitimately
        # tracks its own native Soren checkpoints, which are not teacher weights.
        committed_weights = [
            p
            for p in tracked
            if p.lower().endswith((".safetensors", ".gguf")) or "models--qwen" in p.lower()
        ]
        assert committed_weights == []


# --- WP62 expanded prompt pool ----------------------------------------------


def _held_out_prompts() -> set:
    prompts = set()
    for path in (REPO_ROOT / "tests" / "fixtures" / "soren_eval_tasks").rglob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            task = json.loads(line)
            for key in ("prompt", "instruction", "input", "question", "user"):
                if isinstance(task.get(key), str):
                    prompts.add(" ".join(task[key].split()))
    return prompts


def test_expanded_prompt_tasks_deterministic_unique_disjoint():
    tasks = expanded_prompt_tasks()
    assert tasks == expanded_prompt_tasks()  # deterministic, no randomness
    assert len(tasks) >= 350  # seed pool is 120; expanded adds several hundred
    texts = [task["prompt"] for task in tasks]
    assert len(set(texts)) == len(texts)  # unique by text
    seed_texts = {task["prompt"] for task in seed_prompt_tasks()}
    assert not (set(texts) & seed_texts)  # disjoint from the seed pool
    assert not (set(texts) & _held_out_prompts())  # no sealed held-out prompts
    for task in tasks:
        assert task["domain"] in DOMAINS
        assert task["source_uri"].startswith("repo:scripts/gen_teacher_sft.py#expanded-prompts-v2")
        assert task["sealed"] is False
        assert task["split"] == "train"


def test_expanded_prompt_tasks_cover_every_domain():
    counts = Counter(task["domain"] for task in expanded_prompt_tasks())
    for domain in DOMAINS:
        assert counts[domain] >= 40, (domain, counts)


def test_build_pool_prompt_sets():
    # Default seed behavior unchanged: 120 available, 121 refused.
    assert len(build_pool(120)) == 120
    with pytest.raises(ValueError, match="exceeds the 120 available prompts"):
        build_pool(121)
    # Expanded set: seed + templated prompts, round-robin selected.
    pool = build_pool(300, prompt_set="expanded")
    assert len(pool) == 300
    with pytest.raises(ValueError, match="unknown prompt set"):
        build_pool(10, prompt_set="bogus")


def test_prompt_offset_selects_remaining_without_duplicates():
    first = build_pool(320, prompt_set="expanded")
    rest = build_pool(196, prompt_set="expanded", prompt_offset=320)
    first_prompts = {e.prompt for e in first}
    rest_prompts = {e.prompt for e in rest}
    assert len(rest) == 196
    assert not (first_prompts & rest_prompts)
    # Offset beyond the pool is refused, not silently empty.
    with pytest.raises(ValueError, match="exceeds the"):
        build_pool(10, prompt_set="expanded", prompt_offset=9999)


def test_parser_accepts_prompt_set():
    args = build_parser().parse_args(
        ["--teacher", TEACHER_ID, "--output", "out.jsonl"]
    )
    assert args.prompt_set == "seed"  # historical default
    args = build_parser().parse_args(
        ["--teacher", TEACHER_ID, "--output", "out.jsonl", "--prompt-set", "expanded"]
    )
    assert args.prompt_set == "expanded"
