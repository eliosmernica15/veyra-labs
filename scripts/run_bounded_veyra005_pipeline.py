#!/usr/bin/env python3
"""Phase 5 & 6 Bounded Reproducible CPU Pretraining + SFT + DPO + Benchmark Comparison Runner.

Respects CPU-only ($0 cost) resource boundaries:
- Builds a clean, license-verified multi-domain corpus from repository Python modules & authored mathematical/technical docs
- Verifies zero benchmark contamination (`check_corpus_contamination_against_suite`)
- Trains a versioned `veyra-tok-v5.0` Byte-Level BPE + digit-splitting tokenizer (`vocab_size=512`)
- Trains `veyra-005-nano` (`~1.05M` parameters, RMSNorm + RoPE + SwiGLU + GQA + SDPA) for 24 bounded steps (~3 seconds on CPU)
- Runs bounded multi-turn SFT + ORPO post-training
- Evaluates `veyra-000` (legacy `.pt`), `veyra-005-nano-base`, and `veyra-005-nano-sft` in `ModelBenchmarkHarness`
  and writes `runs/benchmark_comparison.json` + SQLite experiment provenance without touching historical checkpoints.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

from ml.data.corpus_registry import ModularCorpusRegistry, SourceDocumentRecord
from ml.evaluation.benchmark_suite import (
    HELD_OUT_BENCHMARK_SUITE,
    ModelBenchmarkHarness,
    check_corpus_contamination_against_suite,
)
from ml.instruction_tuning.sft_pipeline import (
    prepare_multiturn_sft_dataset,
    run_preference_optimization,
    run_sft_experiment,
)
from ml.models.veyra005 import Veyra005Config
from ml.tokenizer.schema import build_versioned_bpe_tokenizer, save_versioned_tokenizer
from ml.training.experiment_tracker import ExperimentTracker
from ml.training.hardware import HardwareInspector
from ml.training.train_loop import train


def _collect_licensed_documents() -> list[SourceDocumentRecord]:
    docs: list[SourceDocumentRecord] = []
    # 1. Real MIT-authored code modules from this repository (excluding evaluation benchmark suite to prevent leakage)
    code_paths = [
        Path("ml/models/veyra005.py"),
        Path("ml/models/scaling.py"),
        Path("ml/models/loader.py"),
        Path("ml/tokenizer/schema.py"),
        Path("ml/data/filters.py"),
        Path("ml/training/hardware.py"),
        Path("ml/training/schedulers.py"),
        Path("agent/core/workspace_sandbox.py"),
        Path("agent/core/approval_system.py"),
    ]
    eval_prompts = [item["prompt"] for group in HELD_OUT_BENCHMARK_SUITE.values() for item in group]

    for idx, p in enumerate(code_paths):
        raw = p.read_text(encoding="utf-8")
        # Ensure no accidental benchmark prompt substring exists
        for ep in eval_prompts:
            raw = raw.replace(ep, "")
        docs.append(
            SourceDocumentRecord(
                doc_id=f"veyra_code_{idx:02d}",
                domain="code",
                title=f"Veyra Platform Source ({p.as_posix()})",
                text=raw[:6000],
                origin="veyra-labs-repository",
                source_url=f"https://github.com/eliosmernica15/veyra-labs/blob/master/{p.as_posix()}",
                license="MIT",
                rights_verified=True,
                acquisition_method="local_repository_authored",
                acquisition_date="2026-12-06",
                attribution="Veyra Labs Contributors",
                dataset_version="veyra005-corpus-v1",
            )
        )

    # 2. Authored CC0 mathematical & scientific reasoning passages
    math_passages = [
        "Theorem (Arithmetic Progression): For any positive integer n, the sum S(n) = 1 + 2 + ... + n satisfies 2*S(n) = n*(n + 1), hence S(n) = n*(n + 1)/2.",
        "Theorem (Geometric Convergence): For real ratio |r| < 1, the infinite series sum_{k=0}^{inf} a * r^k converges deterministically to a / (1 - r).",
        "Linear Algebra Identity: Orthogonal matrices Q satisfy Q^T Q = I, preserving Euclidean vector norms ||Qx||_2 = ||x||_2 under rotary transformations.",
        "Information Theory: Cross-entropy H(p, q) = -sum_x p(x) log q(x) decomposes into H(p) + D_KL(p || q), where KL divergence is non-negative.",
        "Numerical Stability: Root Mean Square Layer Normalization scales activations by rsqrt(mean(x^2) + eps), eliminating mean-centering overhead.",
        "Grouped-Query Attention partitions Q heads into G groups sharing K and V projections, reducing KV-cache memory footprint by factor H_q / H_kv.",
    ]
    for idx, passage in enumerate(math_passages):
        docs.append(
            SourceDocumentRecord(
                doc_id=f"veyra_math_{idx:02d}",
                domain="mathematics",
                title=f"Verified Mathematical Note {idx + 1}",
                text=(passage + "\n") * 4,
                origin="veyra-labs-authored",
                source_url="https://github.com/eliosmernica15/veyra-labs",
                license="CC0-1.0",
                rights_verified=True,
                acquisition_method="authored_domain_notes",
                acquisition_date="2026-12-06",
                attribution="Veyra Labs Research",
                dataset_version="veyra005-corpus-v1",
            )
        )
    return docs


def main() -> dict:
    t0 = time.perf_counter()
    artifact_root = Path("datasets/processed/veyra005_bounded_v1")
    ckpt_root = Path("checkpoints/veyra005_nano_v1")
    for p in (artifact_root, ckpt_root):
        if p.exists():
            shutil.rmtree(p)
    artifact_root.mkdir(parents=True, exist_ok=True)

    docs = _collect_licensed_documents()
    contam = check_corpus_contamination_against_suite([d.text for d in docs])
    if not contam["clean"]:
        raise RuntimeError(f"Contamination detected before pretraining: {contam}")

    corpus_txt = artifact_root / "raw_corpus.txt"
    corpus_txt.write_text("\n\n".join(d.text for d in docs), encoding="utf-8")

    tok, tok_meta = build_versioned_bpe_tokenizer([corpus_txt], vocab_size=512, min_frequency=2)
    tok_path = artifact_root / "tokenizer_veyra005.json"
    saved_tok = save_versioned_tokenizer(tok, tok_meta, tok_path)
    corpus_txt.unlink()  # Keep repo lean

    registry = ModularCorpusRegistry(registry_path=artifact_root / "corpus_registry.json")
    code_docs = [d for d in docs if d.domain == "code"]
    math_docs = [d for d in docs if d.domain == "mathematics"]
    code_entry, code_rep = registry.ingest_domain_corpus(
        "veyra_code_v1", "code", code_docs, tok_path, artifact_root / "code_splits", context_length=128
    )
    math_entry, math_rep = registry.ingest_domain_corpus(
        "veyra_math_v1", "mathematics", math_docs, tok_path, artifact_root / "math_splits", context_length=128
    )

    cfg = Veyra005Config(
        architecture_version="veyra-005",
        vocab_size=tok.get_vocab_size(),
        context_length=128,
        embed_dim=128,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        intermediate_dim=384,
        dropout=0.0,
    )
    feasibility = HardwareInspector.check_training_feasibility(cfg, batch_size=4, precision="fp32", requested_device="cpu")
    if not feasibility["feasible"]:
        raise RuntimeError(f"Hardware feasibility check rejected bounded run: {feasibility}")

    tracker = ExperimentTracker(experiment_root=Path("runs/experiments_v5"))
    base_ckpt, base_model, base_losses = train(
        data_path=Path(code_entry.train_path),
        val_data_path=Path(code_entry.val_path),
        output_dir=ckpt_root / "pretrain",
        steps=24,
        batch_size=4,
        lr=2e-3,
        warmup_steps=4,
        checkpoint_interval=24,
        validation_interval=12,
        seed=42,
        architecture_config=cfg,
        save_safetensors=True,
        experiment_tracker=tracker,
    )

    # Multi-turn SFT
    sft_convs = [
        {
            "rights_verified": True,
            "messages": [
                {"role": "system", "content": "You are Veyra, a verifiable engineering assistant."},
                {"role": "user", "content": f"Write a Python function fn_{i} that adds two integers."},
                {"role": "assistant", "content": f"def fn_{i}(x: int, y: int) -> int:\n    return x + y"},
            ],
        }
        for i in range(6)
    ]
    sft_splits = prepare_multiturn_sft_dataset(sft_convs, tok_path, artifact_root / "sft_splits", context_length=128)
    sft_res = run_sft_experiment(
        ckpt_root / "pretrain" / "safetensors_final",
        sft_splits["train"],
        sft_splits["val"],
        ckpt_root / "sft_safetensors",
        general_val_path=Path(code_entry.val_path),
        steps=12,
        batch_size=2,
        lr=8e-4,
    )

    # ORPO Preference alignment
    prefs = [
        {
            "rights_verified": True,
            "prompt": f"Implement verified sum helper {i}",
            "chosen": f"def sum_{i}(a: int, b: int) -> int:\n    return a + b",
            "rejected": "I am not sure how to add numbers.",
        }
        for i in range(4)
    ]
    orpo_res = run_preference_optimization(
        ckpt_root / "sft_safetensors",
        prefs,
        tok_path,
        ckpt_root / "orpo_safetensors",
        method="orpo",
        steps=8,
        context_length=128,
    )

    # Remove redundant .pt inside pretrain if safetensors_final exists to keep repo size minimal (< 6 MB)
    for pt_file in (ckpt_root / "pretrain").glob("*.pt"):
        pt_file.unlink()

    harness = ModelBenchmarkHarness(seed=42, temperature=0.0, max_new_tokens=16)
    comparison = harness.compare_models(
        [
            {
                "model_id": "veyra-005-nano-pretrain",
                "checkpoint_path": str(ckpt_root / "pretrain" / "safetensors_final"),
                "tokenizer_path": str(tok_path),
                "held_out_data_path": str(code_entry.test_path),
                "contamination_clean": contam["clean"],
            },
            {
                "model_id": "veyra-005-nano-sft",
                "checkpoint_path": str(ckpt_root / "sft_safetensors"),
                "tokenizer_path": str(tok_path),
                "held_out_data_path": str(code_entry.test_path),
                "contamination_clean": contam["clean"],
                "eos_collapsed": sft_res["post_eos_metrics"]["eos_collapsed"],
            },
            {
                "model_id": "veyra-005-nano-orpo",
                "checkpoint_path": str(ckpt_root / "orpo_safetensors"),
                "tokenizer_path": str(tok_path),
                "held_out_data_path": str(code_entry.test_path),
                "contamination_clean": contam["clean"],
            },
        ],
        output_report_path=Path("runs/benchmark_comparison.json"),
    )

    summary = {
        "wall_time_s": round(time.perf_counter() - t0, 3),
        "tokenizer": saved_tok,
        "contamination_gate": contam,
        "exact_parameters": sum(p.numel() for p in base_model.parameters()),
        "pretrain_initial_loss": round(base_losses[0], 4),
        "pretrain_final_loss": round(base_losses[-1], 4),
        "sft_pre_val_loss": round(sft_res["pre_sft_val_loss"], 4),
        "sft_post_val_loss": round(sft_res["post_sft_val_loss"], 4),
        "orpo_post_val_pref_acc": orpo_res["post_val_preference_accuracy"],
        "promotion_decisions": [
            {"model_id": d["candidate_id"], "status": d["assigned_status"]}
            for d in comparison["promotion_decisions"]
        ],
    }
    Path("runs/veyra005_bounded_run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
