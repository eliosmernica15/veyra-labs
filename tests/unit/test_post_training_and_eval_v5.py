#!/usr/bin/env python3
"""Unit tests for Phase 6 (multi-turn SFT, EOS collapse, DPO/ORPO, verifiable reasoning) & Phase 7 (benchmark suite & promotion gates)."""
from __future__ import annotations

from pathlib import Path
import pytest
import torch

from ml.data.corpus_registry import ModularCorpusRegistry, SourceDocumentRecord
from ml.evaluation.benchmark_suite import (
    ModelBenchmarkHarness,
    PromotionGateEngine,
    check_corpus_contamination_against_suite,
)
from ml.evaluation.coding_eval import evaluate_generated_code
from ml.instruction_tuning.sft_pipeline import (
    prepare_multiturn_sft_dataset,
    run_preference_optimization,
    run_sft_experiment,
)
from ml.models.veyra005 import Veyra005Config
from ml.reasoning.engine import (
    ConstraintSatisfactionVerifier,
    SandboxedCodeVerifier,
    VeyraReasoningEngine,
)
from ml.tokenizer.schema import build_versioned_bpe_tokenizer, save_versioned_tokenizer
from ml.training.train_loop import train


def test_verifiable_reasoning_engine_math_code_csp_and_citations():
    engine = VeyraReasoningEngine()

    # 1. Math verification & draft self-correction
    out_math = engine.solve("Calculate (18 * 12) + 34", model_draft="The answer is 999")
    assert out_math.task_type == "mathematical_reasoning"
    assert out_math.correction_applied is True
    assert out_math.final_verified_answer.endswith("= 250")
    assert out_math.uncertainty_level == "verified_deterministic"

    # 2. Constraint satisfaction solver
    csp_sol = ConstraintSatisfactionVerifier.solve(
        variables={"A": [1, 2, 3], "B": [1, 2, 3], "C": [1, 2, 3]},
        constraints=[
            lambda a: a["A"] < a["B"],
            lambda a: a["B"] < a["C"],
        ],
    )
    assert csp_sol == {"A": 1, "B": 2, "C": 3}

    # 3. Sandboxed code verifier blocks network imports and runs clean tests
    blocked = SandboxedCodeVerifier.verify_python_solution("import socket\ndef f(): return 1", "assert f() == 1")
    assert blocked["verified"] is False
    assert "socket" in blocked["reason"]

    eval_ok = evaluate_generated_code("def add(a, b):\n    return a + b\n", test_input="4, 5", expected_output=9)
    assert eval_ok["test_pass"] is True
    assert eval_ok["execution_environment"] == "isolated_subprocess_python_I"

    eval_blocked = evaluate_generated_code("import os\ndef add(a, b):\n    os.system('id')\n    return a+b")
    assert eval_blocked["test_pass"] is False
    assert "Disallowed import" in eval_blocked["stderr"]

    # 4. Factual integrity: missing sources -> explicit uncertainty; fabricated citations -> stripped
    no_src = engine.solve("What is the exact boiling point of VeyraAlloy-9?")
    assert no_src.uncertainty_level == "uncertain_insufficient_evidence"
    assert no_src.requires_external_verification is True

    grounded = engine.solve(
        "What license is CPython?",
        retrieved_sources=[{"source_id": "doc-1", "text": "CPython is licensed under PSF-2.0."}],
        model_draft="CPython uses PSF-2.0 [source:doc-1] and [source:hallucinated-99].",
    )
    assert grounded.correction_applied is True
    assert "hallucinated-99" not in grounded.final_verified_answer
    assert "[source:doc-1]" in grounded.final_verified_answer


def test_multiturn_sft_dpo_orpo_and_promotion_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("ml.training.train_loop.DEVICE", torch.device("cpu"))

    corpus_texts = [
        "def combine_pair(lhs: int, rhs: int) -> int:\n    return lhs + rhs\n",
        "def multiply(x: int, y: int) -> int:\n    return x * y\n",
        "Deterministic verification ensures mathematical and software reliability.",
        "Python functions accept typed arguments and return verified outputs.",
    ]
    corpus_file = tmp_path / "corpus.txt"
    corpus_file.write_text("\n".join(corpus_texts) * 8, encoding="utf-8")
    tok, manifest = build_versioned_bpe_tokenizer([corpus_file], vocab_size=320, min_frequency=1)
    tok_path = tmp_path / "tokenizer.json"
    save_versioned_tokenizer(tok, manifest, tok_path)

    docs = [
        SourceDocumentRecord(
            doc_id=f"d{i}",
            domain="code",
            title=f"Code module {i}",
            text=f"def fn_{i}(x: int, y: int) -> int:\n    return (x * {i + 2}) + y\n" * 6,
            origin="veyra-authored",
            source_url=f"https://github.com/eliosmernica15/veyra-labs/doc/{i}",
            license="MIT",
            rights_verified=True,
            acquisition_method="local_authored",
            acquisition_date="2026-12-06",
            attribution="Veyra Labs",
            dataset_version="v1.0-unit",
        )
        for i in range(6)
    ]
    reg = ModularCorpusRegistry(registry_path=tmp_path / "registry.json")
    entry, _ = reg.ingest_domain_corpus("unit_code", "code", docs, tok_path, tmp_path / "pretrain_data", context_length=64)

    cfg = Veyra005Config(
        architecture_version="veyra-005",
        vocab_size=tok.get_vocab_size(),
        context_length=64,
        embed_dim=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        intermediate_dim=64,
    )
    base_ckpt, _, _ = train(
        data_path=Path(entry.train_path),
        val_data_path=Path(entry.val_path),
        output_dir=tmp_path / "base_ckpt",
        steps=4,
        batch_size=2,
        lr=2e-3,
        checkpoint_interval=4,
        validation_interval=4,
        architecture_config=cfg,
        save_safetensors=True,
    )

    # Multi-turn SFT with tool calls
    convs = [
        {
            "rights_verified": True,
            "messages": [
                {"role": "system", "content": "You are Veyra."},
                {"role": "user", "content": f"Compute sum case {i}"},
                {"role": "assistant", "content": "", "tool_calls": [{"name": "calc", "arguments": {"a": 1, "b": 2}}]},
                {"role": "tool_result", "content": {"sum": 3}},
                {"role": "assistant", "content": "def add(a, b): return a + b"},
            ],
        }
        for i in range(6)
    ]
    sft_splits = prepare_multiturn_sft_dataset(convs, tok_path, tmp_path / "sft_data", context_length=64)
    sft_res = run_sft_experiment(
        base_ckpt,
        sft_splits["train"],
        sft_splits["val"],
        tmp_path / "sft_out",
        general_val_path=Path(entry.val_path),
        steps=8,
        batch_size=2,
        lr=1e-3,
    )
    assert Path(sft_res["checkpoint_path"]).is_file()
    assert sft_res["post_eos_metrics"]["eos_collapsed"] is False

    # Reject empty assistant target conversation
    with pytest.raises(ValueError, match="Empty-target"):
        prepare_multiturn_sft_dataset(
            [
                {"rights_verified": True, "messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "   "}]},
                {"rights_verified": True, "messages": [{"role": "user", "content": "q2"}, {"role": "assistant", "content": "ok"}]},
                {"rights_verified": True, "messages": [{"role": "user", "content": "q3"}, {"role": "assistant", "content": "ok"}]},
            ],
            tok_path,
            tmp_path / "bad_sft",
            context_length=24,
        )

    # DPO & ORPO runs
    prefs = [
        {"rights_verified": True, "prompt": f"Write add {i}", "chosen": "def add(a, b): return a + b", "rejected": "unknown"}
        for i in range(4)
    ]
    dpo_res = run_preference_optimization(
        Path(sft_res["checkpoint_path"]).parent,
        prefs,
        tok_path,
        tmp_path / "dpo_out",
        method="dpo",
        steps=4,
        context_length=24,
    )
    assert Path(dpo_res["checkpoint_path"]).is_file()

    orpo_res = run_preference_optimization(
        Path(sft_res["checkpoint_path"]).parent,
        prefs,
        tok_path,
        tmp_path / "orpo_out",
        method="orpo",
        steps=4,
        context_length=24,
    )
    assert Path(orpo_res["checkpoint_path"]).is_file()

    # Contamination gate + Benchmark harness + Promotion status assignment
    contam_clean = check_corpus_contamination_against_suite(corpus_texts)
    assert contam_clean["clean"] is True
    contam_leaked = check_corpus_contamination_against_suite(["def add(a: int, b: int) -> int:\n    return a + b\n"])
    assert contam_leaked["clean"] is False

    harness = ModelBenchmarkHarness(seed=42, max_new_tokens=8)
    comp = harness.compare_models(
        [
            {
                "model_id": "veyra-005-base-unit",
                "checkpoint_path": str(base_ckpt),
                "tokenizer_path": str(tok_path),
                "held_out_data_path": str(entry.test_path),
            },
            {
                "model_id": "veyra-005-sft-unit",
                "checkpoint_path": str(Path(sft_res["checkpoint_path"]).parent),
                "tokenizer_path": str(tok_path),
                "held_out_data_path": str(entry.test_path),
            },
        ],
        output_report_path=tmp_path / "comparison.json",
    )
    assert comp["models_evaluated"] == 2
    assert comp["promotion_decisions"][0]["assigned_status"] == "Validated"

    rejected = PromotionGateEngine.evaluate_promotion(
        "contaminated-model",
        comp["reports"][0],
        contamination_clean=False,
    )
    assert rejected.assigned_status == "Rejected"
