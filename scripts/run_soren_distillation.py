#!/usr/bin/env python3
"""Run the Soren teacher-distillation pipeline (WP14).

Dry run by default: it validates the teacher approval, the prompt pool (sealed
test/benchmark prompts are refused) and the generation settings, prints what
would be produced and writes nothing. ``--execute`` generates teacher outputs,
applies the deterministic filters and writes demonstrations, generation
records and a ``soren.dataset_manifest.v1`` manifest.

Usage::

    python scripts/run_soren_distillation.py \
        --teacher Qwen/Qwen3-0.6B \
        --prompts configs/soren/prompts.example.json \
        --output-dir runs/soren/distill-qwen3-0.6b

    python scripts/run_soren_distillation.py ... --execute

Authentication is never a command-line argument: no token option exists here.
If the Hugging Face runtime needs a token it reads it from the environment,
exactly as ``huggingface_hub`` does, and never logs or records it.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import List

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.foundation.teacher_catalog import (  # noqa: E402
    TeacherNotApproved,
    require_approved_teacher,
)
from ml.foundation.teacher_distillation import (  # noqa: E402
    DeterministicFilter,
    DistillationError,
    FilterConfig,
    HuggingFaceTeacher,
    PromptPool,
    RecordedTeacher,
    SealedPromptRefused,
    build_prompt_pool,
    collect_generations,
    load_prompt_tasks,
    normalize_generation_params,
    write_distillation_artifacts,
)


def load_benchmark_texts(path: Path) -> List[str]:
    """Read benchmark texts from JSONL (strings or ``{"text": ...}`` records)."""
    if not path.is_file():
        raise ValueError(f"benchmark texts file not found: {path}")
    texts: List[str] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
        if isinstance(item, str):
            text = item
        elif isinstance(item, dict) and isinstance(item.get("text"), str):
            text = item["text"]
        else:
            raise ValueError(f"{path}:{line_number} must be a string or an object with a 'text' string")
        if text.strip():
            texts.append(text)
    return texts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Soren teacher distillation (dry run by default). Teacher outputs are "
            "training data with provenance, never capability claims. No token is "
            "accepted as an argument."
        ),
    )
    parser.add_argument("--teacher", required=True, help="Teacher model id from the pinned catalog")
    parser.add_argument("--prompts", required=True, type=Path, help="JSON/JSONL file of train prompt tasks")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for records and manifest")
    parser.add_argument("--execute", action="store_true", help="Generate for real (default: dry run)")
    parser.add_argument(
        "--recorded-outputs",
        type=Path,
        default=None,
        help="JSONL of saved outputs to replay instead of loading a model (offline execution)",
    )
    parser.add_argument(
        "--sealed-source",
        action="append",
        default=[],
        help="Source URI or split name that is sealed (repeatable); prompts from it are refused",
    )
    parser.add_argument(
        "--benchmark-texts",
        type=Path,
        default=None,
        help="JSONL of held-out benchmark texts used by the contamination filter",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--created-utc",
        default=None,
        help="Fixed RFC3339 UTC timestamp for reproducible records (default: now)",
    )
    parser.add_argument("--dataset-id", default=None, help="Dataset id recorded in the manifest")
    return parser


def _summarize_pool(pool: PromptPool) -> str:
    domains: dict[str, int] = {}
    for entry in pool:
        for domain in entry.domain_tags:
            domains[domain] = domains.get(domain, 0) + 1
    return ", ".join(f"{name}={count}" for name, count in sorted(domains.items())) or "none"


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        entry = require_approved_teacher(args.teacher)
        if not entry.revision:
            raise TeacherNotApproved(f"teacher {args.teacher!r} has no pinned revision")
        teacher_revision = entry.revision
        if not entry.rights_review_ref.strip():
            raise TeacherNotApproved(
                f"teacher {args.teacher!r} is approved but has no recorded license review reference"
            )
        tasks = load_prompt_tasks(args.prompts)
        pool = build_prompt_pool(tasks, sealed_sources=tuple(args.sealed_source))
        if len(pool) == 0:
            raise DistillationError("prompt pool is empty; nothing to distill")
        params = normalize_generation_params(
            {
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "seed": args.seed,
            }
        )
        created_utc = args.created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            datetime.strptime(created_utc, "%Y-%m-%dT%H:%M:%SZ")
        except ValueError as exc:
            raise ValueError(
                f"--created-utc must look like 2026-12-23T00:00:00Z, got {created_utc!r}"
            ) from exc
        benchmark_texts = load_benchmark_texts(args.benchmark_texts) if args.benchmark_texts else []

        print(f"teacher: {entry.model_id} @ {entry.revision}")
        print(f"license review: {entry.rights_review_ref}")
        print(f"prompts: {len(pool)} (domains: {_summarize_pool(pool)})")
        print(f"generation params: {json.dumps(params, sort_keys=True)}")
        print(f"created_utc: {created_utc}")
        print(f"output-dir: {args.output_dir}")

        if not args.execute:
            print("mode: dry-run - no files written; pass --execute to generate")
            return 0

        if args.recorded_outputs is not None:
            generator = RecordedTeacher.from_jsonl(args.recorded_outputs)
            print(f"generator: recorded outputs from {args.recorded_outputs}")
        else:
            generator = HuggingFaceTeacher(args.teacher)
            print("generator: HuggingFaceTeacher (local-only)")
        output_filter = DeterministicFilter(
            benchmark_texts=benchmark_texts, config=FilterConfig()
        )
        records = collect_generations(
            pool,
            generator,
            teacher_model_id=entry.model_id,
            teacher_revision=teacher_revision,
            generation_params=params,
            created_utc=created_utc,
            license_review_ref=entry.rights_review_ref,
            output_filter=output_filter,
        )
        dataset_id = args.dataset_id or "soren-distill-" + entry.model_id.replace("/", "-").lower()
        summary = write_distillation_artifacts(
            args.output_dir,
            prompt_pool=pool,
            records=records,
            teacher_model_id=entry.model_id,
            teacher_revision=teacher_revision,
            license_review_ref=entry.rights_review_ref,
            dataset_id=dataset_id,
            benchmark_ngram=output_filter.config.contamination_ngram,
        )
        print(
            "result: "
            f"kept={summary['kept']} rejected={summary['rejected']} "
            f"reasons={json.dumps(summary['rejection_reasons'], sort_keys=True)}"
        )
        print(f"demonstrations sha256: {summary['demonstrations_sha256']}")
        print(f"dataset manifest sha256: {summary['dataset_manifest_sha256']}")
        return 0
    except (TeacherNotApproved, SealedPromptRefused, DistillationError, ValueError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
