#!/usr/bin/env python3
"""Soren WP14: distillation prompt pool, provenance records, filters and manifest.

All generation in this file is offline: :class:`RecordedTeacher` replays saved
outputs and the Hugging Face adapter is exercised only through a fake backend
behind an approved catalog entry. No network is used.
"""
from __future__ import annotations

import hashlib
import json
import socket
from pathlib import Path

import pytest

from ml.data.soren_dataset_manifest import (
    canonical_json_bytes,
    manifest_sha256,
    verify_manifest,
)
from ml.foundation.teacher_catalog import (
    TeacherEntry,
    TeacherNotApproved,
    validate_teacher_generation_record,
)
from ml.foundation.teacher_distillation import (
    DeterministicFilter,
    DistillationError,
    FilterConfig,
    HuggingFaceTeacher,
    PromptPool,
    RecordedTeacher,
    SealedPromptRefused,
    build_generation_record,
    build_prompt_pool,
    collect_generations,
    read_demonstrations_jsonl,
    validate_generation_record,
    write_demonstrations_jsonl,
    write_distillation_artifacts,
    write_generation_records_jsonl,
)
from scripts.run_soren_distillation import build_parser
from scripts.run_soren_distillation import main as cli_main

# Qwen3-0.6B is pinned in the shipped catalog but not rights-approved.
TEACHER_ID = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
LICENSE_REF = "license-review-2026-12-23"
CREATED = "2026-12-23T00:00:00Z"
PARAMS = {"max_new_tokens": 64, "temperature": 0.0, "seed": 0}

SKY = (
    "The sky appears blue because air molecules scatter shorter wavelengths of "
    "sunlight much more strongly than longer ones, so blue light reaches your "
    "eyes from every direction of the daytime sky."
)
PHOTOSYNTHESIS = (
    "Photosynthesis converts light energy into chemical energy inside chloroplasts, "
    "producing glucose and releasing oxygen as a byproduct of the reaction. Plants, "
    "algae and some bacteria use this process to store energy from sunlight in the "
    "chemical bonds of sugars they build from carbon dioxide and water."
)
BENCHMARK = (
    "The ancient library of Alexandria accumulated scrolls from across the "
    "Mediterranean, and scholars there catalogued poetry, mathematics, astronomy "
    "and medicine before successive fires destroyed much of the collection."
)


def _task(**overrides):
    task = {
        "prompt": "Explain why the sky is blue.",
        "domain": "science",
        "source_uri": "datasets/processed/science",
        "source_license": "CC-BY-4.0",
    }
    task.update(overrides)
    return task


def _approve(monkeypatch, model_id: str = "example/teacher") -> TeacherEntry:
    """Register a fully approved teacher for CLI/adapter tests only."""
    import ml.foundation.teacher_catalog as catalog

    entry = TeacherEntry(
        model_id=model_id,
        family="example",
        parameter_count=10,
        context_length=1024,
        revision="a" * 40,
        license_claimed="Apache-2.0",
        license_verified=True,
        rights_review="approved",
        rights_review_ref=LICENSE_REF,
    )
    monkeypatch.setattr(catalog, "TEACHER_CATALOG", catalog.TEACHER_CATALOG + [entry])
    return entry


def _prompts_file(tmp_path: Path, tasks) -> Path:
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps(list(tasks)), encoding="utf-8")
    return path


def _records(pool: PromptPool, outputs, *, params=PARAMS, benchmark_texts=()):
    return collect_generations(
        pool,
        RecordedTeacher(outputs),
        teacher_model_id=TEACHER_ID,
        teacher_revision=REVISION,
        generation_params=params,
        created_utc=CREATED,
        license_review_ref=LICENSE_REF,
        output_filter=DeterministicFilter(benchmark_texts=benchmark_texts),
    )


# ---------------------------------------------------------------------------
# Teacher approval gates
# ---------------------------------------------------------------------------


def test_unapproved_teacher_is_refused_before_any_backend(monkeypatch):
    import ml.foundation.hf_loader as hf_loader

    def _boom(*args, **kwargs):
        raise AssertionError("the backend must never be constructed for an unapproved teacher")

    monkeypatch.setattr(hf_loader, "HuggingFaceBackend", _boom)
    with pytest.raises(TeacherNotApproved, match="license has not been verified"):
        HuggingFaceTeacher(TEACHER_ID)


def test_unpinned_teacher_is_refused(monkeypatch):
    # Qwen3-1.7B is pinned (WP47, from HF API metadata) but still unapproved:
    # pinning is not approval, and the license gate must refuse it.
    with pytest.raises(TeacherNotApproved, match="license has not been verified"):
        HuggingFaceTeacher("Qwen/Qwen3-1.7B")


def test_approved_teacher_adapter_uses_pinned_revision(monkeypatch):
    import ml.foundation.hf_loader as hf_loader

    entry = _approve(monkeypatch)
    captured = {}

    class FakeBackend:
        def __init__(self, model_id, **kwargs):
            captured["model_id"] = model_id
            captured.update(kwargs)

        def generate(self, prompt, **kwargs):
            captured["generate"] = {"prompt": prompt, **kwargs}
            return {"output": "A real answer from the fake local backend."}

    monkeypatch.setattr(hf_loader, "HuggingFaceBackend", FakeBackend)
    teacher = HuggingFaceTeacher(entry.model_id, revision=entry.revision)
    assert teacher.generate("question", {"max_new_tokens": 8, "temperature": 0.0, "seed": 3}) == (
        "A real answer from the fake local backend."
    )
    assert captured["model_id"] == entry.model_id
    assert captured["revision"] == entry.revision
    assert captured["generate"]["max_new_tokens"] == 8
    assert captured["generate"]["seed"] == 3


def test_revision_mismatch_is_refused(monkeypatch):
    entry = _approve(monkeypatch)
    with pytest.raises(ValueError, match="does not match the pinned"):
        HuggingFaceTeacher(entry.model_id, revision="b" * 40)


def test_cli_refuses_unapproved_teacher(tmp_path, capsys):
    prompts = _prompts_file(tmp_path, [_task()])
    out = tmp_path / "out"
    assert cli_main([
        "--teacher", TEACHER_ID,
        "--prompts", str(prompts),
        "--output-dir", str(out),
    ]) == 2
    assert "not approved" in capsys.readouterr().err
    assert not out.exists()


# ---------------------------------------------------------------------------
# Prompt pool
# ---------------------------------------------------------------------------


def test_prompt_pool_is_deterministic_and_deduplicated():
    first = build_prompt_pool([
        _task(prompt=SKY, domain="science", tags=["qa"]),
        _task(prompt=SKY, domain="reasoning", source_uri="datasets/other", source_license="MIT"),
        _task(prompt=PHOTOSYNTHESIS, domain="biology"),
    ])
    second = build_prompt_pool([
        _task(prompt=PHOTOSYNTHESIS, domain="biology"),
        _task(prompt=SKY, domain="reasoning", source_uri="datasets/other", source_license="MIT"),
        _task(prompt=SKY, domain="science", tags=["qa"]),
    ])
    assert first.to_payload() == second.to_payload()
    assert first.sha256() == second.sha256()
    assert len(first) == 2
    sky = first.by_id()[f"p-{hashlib.sha256(SKY.encode()).hexdigest()[:16]}"]
    assert sky.prompt_sha256 == hashlib.sha256(SKY.encode()).hexdigest()
    assert sky.domain_tags == ("reasoning", "science")
    assert [source.uri for source in sky.sources] == ["datasets/other", "datasets/processed/science"]


@pytest.mark.parametrize(
    "task",
    [
        _task(split="test"),
        _task(split="challenge"),
        _task(split="validation"),
        _task(sealed=True),
    ],
)
def test_sealed_or_held_out_prompts_are_refused(task):
    with pytest.raises(SealedPromptRefused, match="sealed|held out|only train"):
        build_prompt_pool([task])


def test_configured_sealed_source_is_refused():
    with pytest.raises(SealedPromptRefused, match="sealed"):
        build_prompt_pool(
            [_task(source_uri="benchmarks/gsm8k")], sealed_sources=["benchmarks/gsm8k"]
        )


def test_prompt_pool_rejects_unapproved_rights_and_bad_metadata():
    with pytest.raises(DistillationError, match="rights_status"):
        build_prompt_pool([_task(rights_status="pending")])
    with pytest.raises(ValueError, match="source_license"):
        build_prompt_pool([_task(source_license="unknown")])
    with pytest.raises(ValueError, match="conflicting licenses"):
        build_prompt_pool([
            _task(source_uri="datasets/x", source_license="MIT"),
            _task(prompt=PHOTOSYNTHESIS, source_uri="datasets/x", source_license="CC-BY-4.0"),
        ])
    with pytest.raises(ValueError, match="unknown keys"):
        build_prompt_pool([_task(prompt_text="typo")])


def test_cli_refuses_sealed_prompt(tmp_path, monkeypatch, capsys):
    _approve(monkeypatch)
    prompts = _prompts_file(tmp_path, [_task(split="test")])
    out = tmp_path / "out"
    assert cli_main([
        "--teacher", "example/teacher",
        "--prompts", str(prompts),
        "--output-dir", str(out),
    ]) == 2
    assert "sealed" in capsys.readouterr().err
    assert not out.exists()


# ---------------------------------------------------------------------------
# Generation records
# ---------------------------------------------------------------------------


def test_recorded_teacher_produces_valid_records():
    pool = build_prompt_pool([_task(prompt=SKY), _task(prompt=PHOTOSYNTHESIS, domain="biology")])
    records = _records(pool, {SKY: SKY, PHOTOSYNTHESIS: PHOTOSYNTHESIS})
    assert len(records) == 2
    for record in records:
        assert validate_teacher_generation_record(record) == []
        assert record["teacher_model_id"] == TEACHER_ID
        assert record["teacher_revision"] == REVISION
        assert record["license_review_ref"] == LICENSE_REF
        assert record["filter_decision"] == "kept"
        assert record["filter_reasons"] == []
        assert record["output_sha256"] == hashlib.sha256(record["output"].encode()).hexdigest()
        assert record["prompt_sha256"] == hashlib.sha256(record["prompt"].encode()).hexdigest()


def test_invalid_records_are_rejected():
    pool = build_prompt_pool([_task(prompt=SKY)])
    entry = pool.entries[0]
    good = _records(pool, {SKY: SKY})[0]

    with pytest.raises(ValueError, match="40-character"):
        build_generation_record(
            teacher_model_id=TEACHER_ID,
            teacher_revision="main",
            prompt_entry=entry,
            generation_params=PARAMS,
            output=SKY,
            created_utc=CREATED,
            license_review_ref=LICENSE_REF,
            filter_result=DeterministicFilter().evaluate(SKY),
        )
    with pytest.raises(ValueError, match="license_review_ref"):
        build_generation_record(
            teacher_model_id=TEACHER_ID,
            teacher_revision=REVISION,
            prompt_entry=entry,
            generation_params=PARAMS,
            output=SKY,
            created_utc=CREATED,
            license_review_ref="",
            filter_result=DeterministicFilter().evaluate(SKY),
        )
    tampered = {**good, "output_sha256": "b" * 64}
    assert "output_sha256 does not match the teacher output" in " ".join(
        validate_generation_record(tampered)
    )
    with pytest.raises(ValueError, match="invalid"):
        write_generation_records_jsonl(Path("unused.jsonl"), [tampered])
    missing = {**good, "prompt_id": ""}
    assert "missing prompt_id" in validate_teacher_generation_record(missing)


def test_rejected_record_keeps_reason_but_not_output(tmp_path):
    pool = build_prompt_pool([_task(prompt=SKY)])
    records = _records(pool, {SKY: "I'm sorry, but I can't help with that."})
    record = records[0]
    assert record["filter_decision"] == "rejected"
    assert "refusal_detected" in record["filter_reasons"]
    assert "output" not in record
    path = tmp_path / "records.jsonl"
    write_generation_records_jsonl(path, records)
    written = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert written["filter_reasons"] == record["filter_reasons"]
    assert "output" not in written


# ---------------------------------------------------------------------------
# Deterministic filters
# ---------------------------------------------------------------------------


def test_exact_duplicate_is_filtered():
    pool = build_prompt_pool([
        _task(prompt="Explain photosynthesis."),
        _task(prompt="Describe photosynthesis for a student."),
    ])
    records = _records(pool, {
        "Explain photosynthesis.": PHOTOSYNTHESIS,
        "Describe photosynthesis for a student.": PHOTOSYNTHESIS,
    })
    assert records[0]["filter_decision"] == "kept"
    assert "exact_duplicate" in records[1]["filter_reasons"]


def test_near_duplicate_is_filtered():
    pool = build_prompt_pool([
        _task(prompt="Explain photosynthesis."),
        _task(prompt="Describe photosynthesis for a student."),
    ])
    near = PHOTOSYNTHESIS + " This extra sentence adds context for the reader."
    records = _records(pool, {
        "Explain photosynthesis.": PHOTOSYNTHESIS,
        "Describe photosynthesis for a student.": near,
    })
    assert records[0]["filter_decision"] == "kept"
    assert "near_duplicate" in records[1]["filter_reasons"]


def test_contaminated_output_is_filtered():
    pool = build_prompt_pool([_task(prompt="Summarize the library of Alexandria."), _task(prompt="Explain scattering.")])
    records = _records(
        pool,
        {"Summarize the library of Alexandria.": BENCHMARK, "Explain scattering.": SKY},
        benchmark_texts=[BENCHMARK],
    )
    assert "benchmark_contamination" in records[0]["filter_reasons"]
    assert records[1]["filter_decision"] == "kept"


@pytest.mark.parametrize(
    "output, reason",
    [
        ("", "empty_output"),
        ("Too short.", "too_short"),
        ("word " * 60, "repetitive_output"),
        ("I'm sorry, but I cannot assist with that request.", "refusal_detected"),
    ],
)
def test_quality_filters_record_reasons(output, reason):
    result = DeterministicFilter().evaluate(output)
    assert result.decision == "rejected"
    assert reason in result.reasons


def test_filter_is_deterministic_and_only_kept_outputs_enter_state():
    config = FilterConfig()
    first = DeterministicFilter(config=config)
    second = DeterministicFilter(config=config)
    outputs = [PHOTOSYNTHESIS, PHOTOSYNTHESIS, SKY]
    assert [first.evaluate(text) for text in outputs] == [second.evaluate(text) for text in outputs]
    # The duplicate rejection did not add a second entry to the duplicate state.
    assert first.accepted == 2 and first.rejected == 1


def test_recorded_teacher_never_fabricates() -> None:
    teacher = RecordedTeacher({"known prompt": "known output"})
    assert teacher.generate("known prompt", {"temperature": 0.0}) == "known output"
    with pytest.raises(KeyError, match="no recorded teacher output"):
        teacher.generate("unknown prompt", {"temperature": 0.0})
    pinned = RecordedTeacher([{"prompt": "p", "output": "o", "params": {"temperature": 0.7}}])
    with pytest.raises(KeyError):
        pinned.generate("p", {"temperature": 0.0})
    assert pinned.generate("p", {"temperature": 0.7}) == "o"


def test_recorded_teacher_is_offline(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "create_connection", _boom)
    pool = build_prompt_pool([_task(prompt=SKY)])
    records = _records(pool, {SKY: SKY})
    assert records[0]["filter_decision"] == "kept"


# ---------------------------------------------------------------------------
# JSONL artifacts and dataset manifest
# ---------------------------------------------------------------------------


def test_demonstrations_jsonl_round_trip(tmp_path):
    pool = build_prompt_pool([
        _task(prompt=SKY),
        _task(prompt=PHOTOSYNTHESIS, domain="biology"),
        _task(prompt="Give a one word answer."),
    ])
    records = _records(pool, {
        SKY: SKY,
        PHOTOSYNTHESIS: PHOTOSYNTHESIS,
        "Give a one word answer.": "",  # rejected, must not be written
    })
    path = tmp_path / "demonstrations.jsonl"
    digest = write_demonstrations_jsonl(path, records)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = read_demonstrations_jsonl(path)
    kept = [record for record in records if record["filter_decision"] == "kept"]
    assert [item["prompt_id"] for item in loaded] == [item["prompt_id"] for item in kept]
    for original, round_tripped in zip(kept, loaded):
        assert round_tripped["prompt"] == original["prompt"]
        assert round_tripped["output"] == original["output"]
        assert round_tripped["output_sha256"] == original["output_sha256"]
        assert round_tripped["teacher_revision"] == REVISION


def test_manifest_hash_is_deterministic_and_verifiable(tmp_path):
    tasks = [_task(prompt=SKY), _task(prompt=PHOTOSYNTHESIS, domain="biology")]
    pool = build_prompt_pool(tasks)
    records = _records(pool, {SKY: SKY, PHOTOSYNTHESIS: PHOTOSYNTHESIS})
    kwargs = dict(
        prompt_pool=pool,
        records=records,
        teacher_model_id=TEACHER_ID,
        teacher_revision=REVISION,
        license_review_ref=LICENSE_REF,
        dataset_id="soren-distill-test",
    )
    first = write_distillation_artifacts(tmp_path / "a", **kwargs)
    second = write_distillation_artifacts(tmp_path / "b", **kwargs)
    assert first["dataset_manifest_sha256"] == second["dataset_manifest_sha256"]
    assert first["demonstrations_sha256"] == second["demonstrations_sha256"]
    assert first["generation_records_sha256"] == second["generation_records_sha256"]
    assert first["teacher"] == {
        "model_id": TEACHER_ID, "revision": REVISION, "license_review_ref": LICENSE_REF,
    }
    manifest_path = tmp_path / "a" / "dataset_manifest.json"
    assert verify_manifest(manifest_path, first["dataset_manifest_sha256"]) == first["dataset_manifest_sha256"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_sha256(manifest) == first["dataset_manifest_sha256"]
    assert manifest["dataset_id"] == "soren-distill-test"
    assert manifest["splits"] == {"train": 2, "validation": 0, "test": 0, "challenge": 0}
    assert {source["uri"] for source in manifest["sources"]} == {"datasets/processed/science"}
    # Reordering input tasks cannot change the prompt pool or the manifest.
    reordered = write_distillation_artifacts(
        tmp_path / "c", **{**kwargs, "prompt_pool": build_prompt_pool(list(reversed(tasks)))}
    )
    assert reordered["dataset_manifest_sha256"] == first["dataset_manifest_sha256"]


def test_manifest_carries_teacher_provenance_and_rejection_counts(tmp_path):
    pool = build_prompt_pool([_task(prompt=SKY), _task(prompt=PHOTOSYNTHESIS)])
    records = _records(pool, {SKY: SKY, PHOTOSYNTHESIS: SKY})
    summary = write_distillation_artifacts(
        tmp_path / "out",
        prompt_pool=pool,
        records=records,
        teacher_model_id=TEACHER_ID,
        teacher_revision=REVISION,
        license_review_ref=LICENSE_REF,
        dataset_id="soren-distill-test",
    )
    assert summary["kept"] == 1 and summary["rejected"] == 1
    assert summary["rejection_reasons"] == {"exact_duplicate": 1}
    manifest = json.loads((tmp_path / "out" / "dataset_manifest.json").read_text(encoding="utf-8"))
    license_matrix = {
        "schema": "soren.distillation_license_matrix.v1",
        "teacher": {
            "model_id": TEACHER_ID,
            "revision": REVISION,
            "license_review_ref": LICENSE_REF,
        },
        "source_licenses": {"datasets/processed/science": "CC-BY-4.0"},
        "teacher_outputs_are_training_data_only": True,
    }

    assert manifest["license_matrix_sha256"] == hashlib.sha256(
        canonical_json_bytes(license_matrix)
    ).hexdigest()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_has_no_token_argument():
    parser = build_parser()
    option_strings = set(parser._option_string_actions)
    # Generation limits like --max-new-tokens are fine; authentication secrets are not.
    assert not option_strings & {"--token", "--hf-token", "--huggingface-token", "--api-token", "--api-key"}
    with pytest.raises(SystemExit):
        parser.parse_args([
            "--teacher", TEACHER_ID,
            "--prompts", "prompts.json",
            "--output-dir", "out",
            "--token", "secret",
        ])


def test_cli_dry_run_writes_nothing(tmp_path, monkeypatch, capsys):
    _approve(monkeypatch)
    prompts = _prompts_file(tmp_path, [_task(prompt=SKY)])
    out = tmp_path / "out"
    assert cli_main([
        "--teacher", "example/teacher",
        "--prompts", str(prompts),
        "--output-dir", str(out),
    ]) == 0
    printed = capsys.readouterr().out
    assert "dry-run" in printed
    assert "example/teacher" in printed
    assert not out.exists()


def test_cli_executes_with_recorded_outputs(tmp_path, monkeypatch, capsys):
    _approve(monkeypatch)
    prompts = _prompts_file(tmp_path, [_task(prompt=SKY)])
    recorded = tmp_path / "recorded.jsonl"
    recorded.write_text(json.dumps({"prompt": SKY, "output": SKY}) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    assert cli_main([
        "--teacher", "example/teacher",
        "--prompts", str(prompts),
        "--output-dir", str(out),
        "--recorded-outputs", str(recorded),
        "--created-utc", CREATED,
        "--execute",
    ]) == 0
    printed = capsys.readouterr().out
    assert "kept=1 rejected=0" in printed
    assert "dataset manifest sha256:" in printed
    for name in ("demonstrations.jsonl", "generation_records.jsonl", "dataset_manifest.json"):
        assert (out / name).is_file()
    summary = json.loads((out / "distillation_summary.json").read_text(encoding="utf-8"))
    verify_manifest(out / "dataset_manifest.json", summary["dataset_manifest_sha256"])
