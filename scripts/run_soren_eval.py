#!/usr/bin/env python3
"""Run Soren evaluation suites against a registry release and build the release report.

Usage::

    # Dry run: list the suites and tasks without loading a backend.
    python scripts/run_soren_eval.py --tasks-dir eval_tasks --list

    # Real run through the serving runtime (the release must be validated/deployed).
    python scripts/run_soren_eval.py \\
        --model-release soren-125m-v0.1 \\
        --manifest release/artifact_manifest.json \\
        --tasks-dir eval_tasks \\
        --output reports/soren-eval.json

The backend is only ever built by :class:`ml.serving.soren_runtime.SorenRuntime`,
so an unknown, unvalidated or unlicensed release is refused before any weights
load. The report is validated through the release gate after it is written;
with ``--policy`` the predeclared thresholds are enforced too.

Exit codes: 0 gate passed, 1 gate failed, 2 invalid input or refused release.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.evaluation.soren_eval_runner import (  # noqa: E402
    Task,
    build_report,
    load_tasks_dir,
    run_suite,
)
from ml.evaluation.soren_release_gate import (  # noqa: E402
    EvaluationReport,
    check_report,
    load_policy,
)
from ml.serving.backends import manifest_sha256  # noqa: E402

DEFAULT_REGISTRY = _REPO_ROOT / "ml" / "registry" / "data" / "models.json"

#: Suite names that measure a safety metric (the first one present wins).
SAFETY_SUITE_ALIASES = {
    "prompt_injection": ("prompt_injection", "safety.prompt_injection"),
    "refusal_quality": ("refusal_quality", "safety.refusal_quality"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Soren JSONL evaluation suites and build a release-gate report.",
    )
    parser.add_argument("--model-release", default=None,
                        help="Registry release id to evaluate (required unless --list)")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="Artifact manifest JSON (name -> sha256; required with --model-release)")
    parser.add_argument("--tasks-dir", type=Path, required=True,
                        help="Directory of *.jsonl task suites")
    parser.add_argument("--output", type=Path, default=None,
                        help="Evaluation report JSON output (required with --model-release)")
    parser.add_argument("--raw-results", type=Path, default=None,
                        help="Raw per-task JSONL path (default: next to --output)")
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY,
                        help=f"Model registry JSON (default: {DEFAULT_REGISTRY})")
    parser.add_argument("--policy", type=Path, default=None,
                        help="Predeclared evaluation policy YAML enforced by the gate")
    parser.add_argument("--max-new-tokens", type=int, default=64,
                        help="Maximum generated tokens per task (default: 64)")
    parser.add_argument("--seed", type=int, default=0,
                        help="Recorded evaluation seed (default: 0)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature; 0 is greedy/deterministic (default)")
    parser.add_argument("--sandbox-timeout", type=float, default=60.0,
                        help="Wall-clock limit for sandboxed python_test checkers (default: 60s)")
    parser.add_argument("--sandbox-memory-mb", type=int, default=None,
                        help="Memory cap for the sandbox (default: 512 on POSIX, none on Windows)")
    parser.add_argument("--limitation", action="append", default=None,
                        help="Honest scope limitation to record in the report (repeatable)")
    parser.add_argument("--list", action="store_true",
                        help="List suites and tasks without loading a backend (dry run)")
    return parser


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _print_listing(grouped: Mapping[str, tuple[Task, ...]]) -> None:
    total = sum(len(tasks) for tasks in grouped.values())
    print(f"{len(grouped)} suite(s), {total} task(s)")
    for name, tasks in grouped.items():
        print(f"suite {name}: {len(tasks)} task(s)")
        for task in tasks:
            print(f"  {task.id} ({task.checker['type']})")


def _load_manifest(path: Path) -> dict[str, str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: not valid JSON: {exc}") from exc
    if isinstance(data, Mapping) and isinstance(data.get("files"), Mapping):
        data = data["files"]
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: artifact manifest must be a JSON object of name -> sha256")
    manifest = {str(name): str(digest) for name, digest in data.items()}
    if manifest_sha256(manifest) is None:
        raise ValueError(f"{path}: artifact manifest is empty")
    return manifest


def _load_backend(args: argparse.Namespace) -> tuple[Any, Any]:
    from ml.registry.registry import ModelRegistry
    from ml.serving.soren_runtime import SorenRuntime

    registry = ModelRegistry(args.registry)
    runtime = SorenRuntime(registry)
    record = runtime.resolve_release(args.model_release)
    backend = runtime.backend_for(record.model_id)
    return backend, record


def _sandbox(args: argparse.Namespace) -> tuple[Any, Any]:
    from ml.post_training.grpo import SandboxLimits, SubprocessSandbox

    memory_mb = args.sandbox_memory_mb
    if memory_mb is None and os.name != "nt":
        memory_mb = 512
    limits = SandboxLimits(timeout_s=args.sandbox_timeout, memory_mb=memory_mb)
    return SubprocessSandbox(), limits


def _safety_sources(suites: list[Any]) -> dict[str, str]:
    names = {suite.name for suite in suites}
    sources: dict[str, str] = {}
    for metric, aliases in SAFETY_SUITE_ALIASES.items():
        for alias in aliases:
            if alias in names:
                sources[metric] = alias
                break
    return sources


def _peak_memory_mb() -> Optional[float]:
    """Measured peak process memory, or None when this platform cannot report it."""
    try:
        import resource
    except ImportError:
        resource = None  # type: ignore[assignment]
    if resource is not None:
        usage = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports KiB, macOS reports bytes.
        return round(usage / (1024.0 * 1024.0) if sys.platform == "darwin" else usage / 1024.0, 3)
    try:
        import psutil
    except ImportError:
        return None
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    return round(float(peak) / (1024.0 * 1024.0), 3) if peak else None


def _throughput(raw: list[dict[str, Any]]) -> dict[str, float]:
    values: dict[str, float] = {}
    tokens = sum(
        record["completion_tokens"]
        for record in raw
        if isinstance(record.get("completion_tokens"), int)
    )
    elapsed = sum(
        float(record["elapsed_s"])
        for record in raw
        if isinstance(record.get("elapsed_s"), (int, float))
    )
    if tokens > 0 and elapsed > 0:
        values["tokens_per_sec"] = round(tokens / elapsed, 4)
    peak = _peak_memory_mb()
    if peak is not None and peak > 0:
        values["peak_mem_mb"] = peak
    return values


def _report_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    output: Path = args.output
    raw = args.raw_results or output.with_name(output.stem + ".raw.jsonl")
    return output, raw


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        grouped = load_tasks_dir(args.tasks_dir)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.list:
        _print_listing(grouped)
        return 0
    if args.model_release is None:
        print("error: --model-release is required unless --list is given", file=sys.stderr)
        return 2
    if args.manifest is None or args.output is None:
        print("error: --manifest and --output are required with --model-release",
              file=sys.stderr)
        return 2

    try:
        manifest = _load_manifest(args.manifest)
        artifact_sha256 = manifest_sha256(manifest)
        if artifact_sha256 is None:
            raise ValueError(f"{args.manifest}: artifact manifest is empty")
        backend, record = _load_backend(args)
        if record.artifact_manifest_sha256:
            if record.artifact_manifest_sha256.lower() != str(artifact_sha256):
                raise ValueError(
                    f"artifact manifest {artifact_sha256} does not match release "
                    f"record {record.model_id!r} ({record.artifact_manifest_sha256})"
                )
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    sandbox, sandbox_limits = _sandbox(args)
    raw: list[dict[str, Any]] = []
    suites = []
    try:
        for name, tasks in grouped.items():
            result = run_suite(
                tasks,
                backend,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed,
                sandbox=sandbox,
                temperature=args.temperature,
                sandbox_limits=sandbox_limits,
                raw_results=raw,
            )
            suites.append(result)
            low, high = result.ci95
            print(f"{name}: n={result.n} score={result.score:.4f} "
                  f"ci95=[{low:.4f}, {high:.4f}] seed={result.seed}")
    except (RuntimeError, TypeError, ValueError) as exc:
        print(f"error: evaluation failed: {exc}", file=sys.stderr)
        return 2

    output, raw_path = _report_paths(args)
    limitations = list(args.limitation or ())
    limitations.append(
        f"evaluation is limited to the {len(grouped)} task suite(s) supplied in "
        f"{args.tasks_dir}; no other capability was measured."
    )
    try:
        payload = build_report(
            record.model_id,
            artifact_sha256,
            suites,
            _safety_sources(suites),
            _throughput(raw),
            limitations,
            raw,
            raw_results_path=raw_path,
        )
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: could not build the report: {exc}", file=sys.stderr)
        return 2

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = EvaluationReport.from_dict(payload)

    required: tuple[str, ...] = ()
    thresholds = None
    if args.policy is not None:
        try:
            policy = load_policy(args.policy)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        required, thresholds = policy.required_suites, policy.thresholds
    gate = check_report(report, required, thresholds)

    print(f"report: {output}")
    print(f"raw results: {raw_path}")
    print(f"release gate: {'PASSED' if gate.passed else 'FAILED'}")
    for item in gate.failures:
        print(f"  FAIL {item.rule}: {item.reason}")
    return 0 if gate.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
