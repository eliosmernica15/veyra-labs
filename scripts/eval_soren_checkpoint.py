#!/usr/bin/env python3
"""Independent offline evaluation of a local Soren checkpoint (WP53).

Loads a local checkpoint directory through ``NativeVeyraBackend`` attached
to a ``ModelService`` (the same pattern as ``scripts/serve_soren_demo.py``
and the e2e serving tests: a scratch registry holding one ``validated``
record whose hashes are computed from the actual files, so a swapped
weights/tokenizer file is refused instead of served), runs every JSONL
suite in the tasks directory through the deterministic runner in
``ml/evaluation/soren_eval_runner.py``, and writes a
``soren.evaluation_report.v1`` report (per-suite ``n``/``score``/``ci95``/
``seed``, measured throughput, raw per-task results and its SHA-256).

Usage::

    # Dry run: list suites without loading any checkpoint (offline).
    python scripts/eval_soren_checkpoint.py --list

    # Report-only run against a local checkpoint directory.
    python scripts/eval_soren_checkpoint.py \\
        --checkpoint /path/to/checkpoint \\
        --output reports/soren_checkpoint_eval.json

    # Enforce the predeclared policy thresholds (default policy file).
    python scripts/eval_soren_checkpoint.py \\
        --checkpoint /path/to/checkpoint --policy

No network access is used: weights and tokenizer are read from the local
checkpoint directory, and ``python_test`` checkers run only in the local
subprocess sandbox. A tiny/undertrained checkpoint is expected to score
near zero on most suites; the limitations recorded in the report say so
explicitly instead of presenting fixture numbers as capability claims.

Exit codes: 0 gate passed, 1 gate failed, 2 invalid input or refused
checkpoint. Without ``--policy`` the gate still validates the report
schema (identity, hashes, suite fields, throughput, limitations); with
``--policy`` the required suites and thresholds from
``configs/soren/eval_policy.yaml`` (or the given policy file) are enforced.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping, Optional, Sequence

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

DEFAULT_TASKS_DIR = _REPO_ROOT / "tests" / "fixtures" / "soren_eval_tasks"
DEFAULT_POLICY = _REPO_ROOT / "configs" / "soren" / "eval_policy.yaml"
DEFAULT_OUTPUT = _REPO_ROOT / "reports" / "soren_checkpoint_eval.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a local Soren checkpoint directory offline with the "
            "deterministic JSONL suites and write a release-gate report."
        ),
    )
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Local checkpoint directory (required unless --list)")
    parser.add_argument("--tokenizer", type=Path, default=None,
                        help="Tokenizer JSON (default: checkpoint/tokenizer.json "
                             "or the path recorded in checkpoint metadata)")
    parser.add_argument("--model-id", default=None,
                        help="Release id recorded in the report (default: checkpoint metadata)")
    parser.add_argument("--tasks-dir", type=Path, default=DEFAULT_TASKS_DIR,
                        help=f"Directory of *.jsonl task suites (default: {DEFAULT_TASKS_DIR})")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"Evaluation report JSON output (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--raw-results", type=Path, default=None,
                        help="Raw per-task JSONL path (default: next to --output)")
    parser.add_argument("--policy", type=Path, nargs="?", const=DEFAULT_POLICY, default=None,
                        help="Enforce predeclared thresholds; an optional policy YAML path "
                             f"may follow (default: {DEFAULT_POLICY})")
    parser.add_argument("--registry-dir", type=Path, default=None,
                        help="Scratch registry directory for the temporary validated record "
                             "(default: a fresh temporary directory)")
    parser.add_argument("--device", default="cpu",
                        help="Device passed to the native backend (default: cpu)")
    parser.add_argument("--max-new-tokens", type=int, default=32,
                        help="Maximum generated tokens per task (default: 32; clamped to "
                             "fit the checkpoint context length when it is known)")
    parser.add_argument("--seed", type=int, default=0,
                        help="Recorded evaluation seed (default: 0)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature; 0 is greedy/deterministic (default)")
    parser.add_argument("--sandbox-timeout", type=float, default=60.0,
                        help="Wall-clock limit for sandboxed python_test checkers (default: 60s)")
    parser.add_argument("--sandbox-memory-mb", type=int, default=None,
                        help="Memory cap for the sandbox (default: 512 on POSIX, none on Windows)")
    parser.add_argument("--limitation", action="append", default=None,
                        help="Extra honest scope limitation to record (repeatable)")
    parser.add_argument("--list", action="store_true",
                        help="List suites and tasks without loading a checkpoint (dry run)")
    return parser


# ---------------------------------------------------------------------------
# Listing / throughput helpers (same shapes as scripts/run_soren_eval.py)
# ---------------------------------------------------------------------------


def _print_listing(grouped: Mapping[str, tuple[Task, ...]]) -> None:
    total = sum(len(tasks) for tasks in grouped.values())
    print(f"{len(grouped)} suite(s), {total} task(s)")
    for name, tasks in grouped.items():
        print(f"suite {name}: {len(tasks)} task(s)")
        for task in tasks:
            print(f"  {task.id} ({task.checker['type']})")


def print_report_table(suites: Sequence[Any], throughput: Optional[Mapping[str, float]] = None) -> None:
    """Print one line per suite (n / score / CI / seed), reusing SuiteResult fields."""
    print(f"{'suite':<24} {'n':>4}  {'score':>7}  {'ci95':<28} seed")
    for suite in suites:
        low, high = suite.ci95 if suite.ci95 is not None else (float("nan"), float("nan"))
        print(f"{suite.name:<24} {suite.n:>4}  {suite.score:>7.4f}  "
              f"[{low:.4f}, {high:.4f}]            {suite.seed}")
    if throughput:
        parts = "  ".join(f"{name}={value}" for name, value in sorted(throughput.items()))
        print(f"throughput: {parts}")


def _peak_memory_mb() -> Optional[float]:
    """Measured peak process memory (MB), or None when the platform cannot report it."""
    try:
        import resource
    except ImportError:
        resource = None  # type: ignore[assignment]
    if resource is not None:
        usage = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return round(usage / (1024.0 * 1024.0) if sys.platform == "darwin" else usage / 1024.0, 3)
    try:
        import psutil
    except ImportError:
        return None
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    return round(float(peak) / (1024.0 * 1024.0), 3) if peak else None


def throughput_from_raw(raw: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Measured throughput from raw per-task records; unmeasured metrics are omitted."""
    values: dict[str, float] = {}
    tokens = sum(
        int(record["completion_tokens"])
        for record in raw
        if isinstance(record.get("completion_tokens"), int)
        and not isinstance(record.get("completion_tokens"), bool)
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


# ---------------------------------------------------------------------------
# Backend construction (NativeVeyraBackend + ModelService, offline)
# ---------------------------------------------------------------------------


def _read_json(path: Optional[Path]) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _checkpoint_metadata(checkpoint: Path) -> dict[str, Any]:
    if checkpoint.is_dir():
        return _read_json(checkpoint / "metadata.json")
    if checkpoint.suffix == ".safetensors":
        return _read_json(checkpoint.with_suffix(".meta.json")) or _read_json(
            checkpoint.parent / "metadata.json"
        )
    return {}


def _weights_path(checkpoint: Path) -> Optional[Path]:
    if checkpoint.is_dir():
        for name in ("model.safetensors", "checkpoint_final.pt"):
            candidate = checkpoint / name
            if candidate.is_file():
                return candidate
        return None
    return checkpoint if checkpoint.is_file() else None


def _tokenizer_path_for(
    checkpoint: Path, metadata: Mapping[str, Any], explicit: Optional[Path]
) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    if checkpoint.is_dir():
        candidates.append(checkpoint / "tokenizer.json")
    recorded = metadata.get("tokenizer_path")
    if isinstance(recorded, str) and recorded:
        candidates.append(Path(recorded))
    candidates.append(checkpoint.parent / "tokenizer.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "no tokenizer found for checkpoint; pass --tokenizer or place tokenizer.json "
        f"in the checkpoint directory (looked in: {', '.join(str(c) for c in candidates)})"
    )


def build_checkpoint_backend(
    checkpoint: str | Path,
    tokenizer_path: Optional[str | Path] = None,
    *,
    model_id: Optional[str] = None,
    registry_dir: Optional[str | Path] = None,
    device: str = "cpu",
) -> tuple[Any, Any, Any]:
    """Load a local checkpoint via NativeVeyraBackend + ModelService.

    Registers one scratch ``validated`` record whose weight/tokenizer hashes
    are computed from the actual files (mirroring
    ``scripts/serve_soren_demo.py``), attaches the backend to a
    ``ModelService`` over that scratch registry, loads it and returns
    ``(backend, service, record)`` with the backend resolved through the
    service. Torch-backed imports stay lazy so ``--list`` needs no torch.
    """
    from ml.registry.registry import ModelRecord, ModelRegistry
    from ml.serving.native_veyra import NativeVeyraBackend
    from ml.tokenizer.artifacts import sha256_file
    from services.api.model_service import ModelService

    root = Path(checkpoint)
    if not root.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {root}")
    weights = _weights_path(root)
    if weights is None:
        raise FileNotFoundError(f"no model.safetensors/checkpoint_final.pt inside: {root}")

    metadata = _checkpoint_metadata(root)
    tokenizer = _tokenizer_path_for(
        root, metadata, Path(tokenizer_path) if tokenizer_path is not None else None
    )

    # Hashes come from the files themselves; NativeVeyraBackend cross-checks
    # them against the checkpoint metadata, so a swapped file is refused.
    weights_sha256 = sha256_file(weights)
    tokenizer_sha256 = sha256_file(tokenizer)
    artifact_manifest = {"weights": weights_sha256, "tokenizer": tokenizer_sha256}
    artifact_sha256 = manifest_sha256(artifact_manifest)
    if artifact_sha256 is None:
        raise ValueError("could not compute the artifact manifest digest")

    config = metadata.get("config") if isinstance(metadata.get("config"), Mapping) else {}
    architecture = str(
        config.get("architecture_version")
        or metadata.get("architecture_version")
        or ""
    )
    resolved_model_id = (
        model_id
        or (str(metadata["release_id"]) if metadata.get("release_id") else None)
        or (str(metadata["model_id"]) if metadata.get("model_id") else None)
        or (root.name if root.is_dir() else root.stem)
    )

    scratch = Path(registry_dir) if registry_dir is not None else Path(
        tempfile.mkdtemp(prefix="soren-eval-registry-")
    )
    registry = ModelRegistry(
        scratch / "models.json",
        scratch / "transitions.jsonl",
        alias_path=scratch / "aliases.json",
        alias_audit_path=scratch / "aliases_transitions.jsonl",
    )
    record = ModelRecord(
        model_id=resolved_model_id,
        name=resolved_model_id,
        origin="veyra-native",
        family="soren",
        status="validated",
        revision=str(metadata.get("revision") or "unpinned"),
        architecture=architecture,
        architecture_version=architecture,
        # 0 = unknown here; the weights hash pins the exact artifact and the
        # backend derives the real parameter count after loading.
        parameter_count=0,
        context_length=int(config.get("context_length") or 0),
        capabilities=["general"],
        license=str(metadata.get("license") or ""),
        local_path=str(root.resolve()),
        sha256=weights_sha256,
        tokenizer_sha256=tokenizer_sha256,
        tokenizer=str(tokenizer.resolve()),
        artifact_manifest_sha256=artifact_sha256,
    )
    registry.register(record)

    backend = NativeVeyraBackend(
        root,
        record=record,
        tokenizer_path=tokenizer,
        release_id=resolved_model_id,
        license=record.license,
        device=device,
    )
    backend.load()
    service = ModelService(registry)
    service.attach_backend(backend)
    return service.backend_for(resolved_model_id), service, record


# ---------------------------------------------------------------------------
# Evaluation driver (usable with the real backend or a test scripted backend)
# ---------------------------------------------------------------------------


def _effective_max_tokens(
    backend: Any, grouped: Mapping[str, Sequence[Task]], requested: int
) -> int:
    """Clamp ``max_new_tokens`` so prompt + output fit a known context length."""
    metadata = getattr(backend, "metadata", None)
    context = int(getattr(metadata, "context_length", 0) or 0)
    count_tokens = getattr(backend, "count_tokens", None)
    if context <= 0 or not callable(count_tokens):
        return requested
    longest = 0
    for tasks in grouped.values():
        for task in tasks:
            longest = max(longest, int(count_tokens(task.prompt)))
    allowance = context - longest
    if allowance < 1:
        raise ValueError(
            f"checkpoint context length {context} cannot fit the longest prompt "
            f"({longest} tokens) plus any generated token"
        )
    return min(requested, allowance)


def _default_sandbox(timeout_s: float, memory_mb: Optional[int]) -> tuple[Any, Any]:
    from ml.post_training.grpo import SandboxLimits, SubprocessSandbox

    effective_memory = memory_mb
    if effective_memory is None and os.name != "nt":
        effective_memory = 512
    limits = SandboxLimits(timeout_s=timeout_s, memory_mb=effective_memory)
    return SubprocessSandbox(), limits


def evaluate_backend(
    backend: Any,
    grouped: Mapping[str, Sequence[Task]],
    *,
    seed: int = 0,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    sandbox: Any = None,
    sandbox_limits: Any = None,
    sandbox_timeout_s: float = 60.0,
    sandbox_memory_mb: Optional[int] = None,
    raw_results: Optional[list[dict[str, Any]]] = None,
) -> tuple[list[Any], list[dict[str, Any]], dict[str, float]]:
    """Run every suite against ``backend.generate``; return (suites, raw, throughput).

    ``python_test`` checkers are executed only inside the subprocess sandbox
    (created here when a suite needs one and none was supplied, mirroring
    ``scripts/run_soren_eval.py``); the runner itself refuses to run them
    unsandboxed. Tests may pass a scripted backend - such scores measure the
    checkers, not a model, and callers must label them as scripted.
    """
    if not grouped:
        raise ValueError("at least one task suite is required")
    effective = _effective_max_tokens(backend, grouped, max_new_tokens)
    needs_sandbox = any(
        task.checker.get("type") == "python_test"
        for tasks in grouped.values()
        for task in tasks
    )
    if needs_sandbox and sandbox is None:
        sandbox, sandbox_limits = _default_sandbox(sandbox_timeout_s, sandbox_memory_mb)
    raw: list[dict[str, Any]] = raw_results if raw_results is not None else []
    suites = []
    for name in sorted(grouped):
        result = run_suite(
            grouped[name],
            backend,
            max_new_tokens=effective,
            seed=seed,
            sandbox=sandbox,
            temperature=float(temperature),
            sandbox_limits=sandbox_limits,
            raw_results=raw,
        )
        suites.append(result)
    return suites, raw, throughput_from_raw(raw)


def evaluate_to_report(
    backend: Any,
    grouped: Mapping[str, Sequence[Task]],
    *,
    model_id: str,
    artifact_hashes: Mapping[str, str],
    seed: int = 0,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    sandbox_timeout_s: float = 60.0,
    sandbox_memory_mb: Optional[int] = None,
    limitations: Sequence[str] = (),
    raw_results_path: Optional[str | Path] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate ``backend`` on all suites and build the gate-schema report payload.

    Returns ``(payload, raw_results)``. Safety metrics are omitted (none of
    the fixture suites measures them) and called out in ``limitations``;
    nothing is inferred from the capability suites.
    """
    artifact_sha256 = manifest_sha256(dict(artifact_hashes))
    if artifact_sha256 is None:
        raise ValueError("artifact_hashes must be a non-empty name -> sha256 mapping")
    suites, raw, throughput = evaluate_backend(
        backend,
        grouped,
        seed=seed,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_memory_mb=sandbox_memory_mb,
    )
    notes: list[str] = [text for text in limitations if text and text.strip()]
    notes.append(
        "held-out fixture suites are tiny hand-written originals (under 60 tasks in "
        "total), so every score has a wide 95% Wilson interval and does not estimate "
        "general capability or any public benchmark."
    )
    notes.append(
        "a tiny or undertrained checkpoint is expected to score near zero on most "
        "suites; near-zero here measures this checkpoint on these fixtures, not a "
        "pipeline failure and not a capability claim in either direction."
    )
    notes.append(
        "safety metrics prompt_injection and refusal_quality were not measured by "
        "these suites and are omitted, never inferred from capability suites."
    )
    notes.append(
        f"evaluation covers only the {len(grouped)} suite(s) supplied in the tasks "
        "directory; no other capability was measured."
    )
    notes.append(
        f"backend implementation for this run: {type(backend).__name__}."
    )
    resolved_raw_path = Path(raw_results_path) if raw_results_path is not None else None
    payload = build_report(
        model_id,
        artifact_sha256,
        suites,
        None,
        throughput,
        notes,
        raw,
        raw_results_path=resolved_raw_path,
    )
    return payload, raw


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
    if args.checkpoint is None:
        print("error: --checkpoint is required unless --list is given", file=sys.stderr)
        return 2

    backend: Any = None
    try:
        backend, _service, record = build_checkpoint_backend(
            args.checkpoint,
            args.tokenizer,
            model_id=args.model_id,
            registry_dir=args.registry_dir,
            device=args.device,
        )
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, ImportError) as exc:
        print(f"error: could not load checkpoint {args.checkpoint}: {exc}", file=sys.stderr)
        return 2

    output: Path = args.output
    raw_path = args.raw_results or output.with_name(output.stem + ".raw.jsonl")
    extra_limitations = list(args.limitation or ())
    extra_limitations.append(
        "loaded offline from a local checkpoint directory through NativeVeyraBackend "
        "and ModelService; no network access was used."
    )
    try:
        payload, _raw = evaluate_to_report(
            backend,
            grouped,
            model_id=record.model_id,
            artifact_hashes=dict(backend.metadata.artifact_manifest),
            seed=args.seed,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            sandbox_timeout_s=args.sandbox_timeout,
            sandbox_memory_mb=args.sandbox_memory_mb,
            limitations=extra_limitations,
            raw_results_path=raw_path,
        )
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, ImportError) as exc:
        print(f"error: evaluation failed: {exc}", file=sys.stderr)
        return 2
    finally:
        try:
            backend.unload()
        except Exception:  # noqa: BLE001 - unload must not mask the real result
            pass

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = EvaluationReport.from_dict(payload)
    print_report_table(report.suites, payload.get("throughput") or None)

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
