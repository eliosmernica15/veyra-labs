#!/usr/bin/env python3
"""Evaluate a Soren release against the predeclared release gate policy.

Usage::

    python scripts/evaluate_soren_release.py \\
        --report reports/soren-eval.json \\
        --policy configs/soren/eval_policy.yaml

    # Record the evaluation (only when the gate passes and the record exists):
    python scripts/evaluate_soren_release.py ... --promote --alias latest_release

Dry-run by default: the registry is read but never written unless
``--promote`` is given. ``--promote`` refuses to touch the registry when the
gate fails or the release record does not exist. Exit codes: 0 gate passed,
1 gate failed, 2 invalid input or refused promotion.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.evaluation.soren_release_gate import (  # noqa: E402
    GateResult,
    ReleaseGateError,
    check_report,
    load_policy,
    load_report,
    qualify_release,
)
from ml.registry.registry import ALIASES, ModelRegistry  # noqa: E402

DEFAULT_REGISTRY = _REPO_ROOT / "ml" / "registry" / "data" / "models.json"
DEFAULT_OUTPUT = Path("runs/soren_release_gate_result.json")
RESULT_SCHEMA = "soren.release_gate_result.v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a Soren evaluation report against the release gate policy.",
    )
    parser.add_argument("--report", type=Path, required=True,
                        help="Evaluation report JSON (schema soren.evaluation_report.v1)")
    parser.add_argument("--policy", type=Path, required=True,
                        help="Predeclared evaluation policy YAML")
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY,
                        help=f"Model registry JSON (default: {DEFAULT_REGISTRY})")
    parser.add_argument("--promote", action="store_true",
                        help="Record the evaluation on the registry release record when the gate passes")
    parser.add_argument("--deploy", action="store_true",
                        help="Also transition validated -> deployed (registry deploy guard applies)")
    parser.add_argument("--alias", action="append", choices=ALIASES, default=None,
                        help="Release alias to update after promotion (repeatable)")
    parser.add_argument("--reason", default="release gate passed",
                        help="Audit reason for promotion and alias updates")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"Where to write the JSON gate result (default: {DEFAULT_OUTPUT})")
    return parser


def _summary(gate: GateResult, promotion: dict[str, Any], output: Path) -> str:
    lines = [f"Soren release gate: {gate.model_id or '<unknown model>'}"]
    if gate.failures:
        for item in gate.failures:
            lines.append(f"  FAIL {item.rule}: {item.reason}")
    else:
        lines.append(f"  all {len(gate.items)} checks passed")
    lines.append(f"  frontier_qualified: {'yes' if gate.frontier_qualified else 'no'}")
    lines.append(f"  gate: {'PASSED' if gate.passed else 'FAILED'}")
    if not promotion.get("requested"):
        lines.append("  promotion: not requested (dry run; registry untouched)")
    elif promotion.get("performed"):
        aliases = promotion.get("aliases") or {}
        alias_text = ", ".join(f"{name}={value}" for name, value in sorted(aliases.items()))
        lines.append(
            f"  promotion: performed (deployed={promotion.get('deployed', False)}, "
            f"aliases: {alias_text or 'none'})")
    else:
        lines.append(f"  promotion: refused - {promotion.get('error', 'unknown error')}")
    lines.append(f"  wrote: {output}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (args.alias or args.deploy) and not args.promote:
        print("error: --alias and --deploy require --promote", file=sys.stderr)
        return 2

    try:
        policy = load_policy(args.policy)
        report = load_report(args.report)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    gate = check_report(report, policy.required_suites, policy.thresholds)
    exit_code = 0 if gate.passed else 1
    promotion: dict[str, Any] = {"requested": bool(args.promote), "performed": False}

    if args.promote:
        if not gate.passed:
            promotion["error"] = "release gate failed; registry was not touched"
        else:
            registry = ModelRegistry(args.registry)
            try:
                result = qualify_release(
                    registry,
                    report,
                    required_suites=policy.required_suites,
                    thresholds=policy.thresholds,
                    evaluation_report_ref=str(args.report),
                    aliases=args.alias or (),
                    deploy=args.deploy,
                    reason=args.reason,
                )
            except (ReleaseGateError, KeyError, ValueError) as exc:
                promotion["error"] = str(exc)
                exit_code = 2
            else:
                promotion.update(result.to_dict())
                promotion["performed"] = True

    payload = {
        "schema": RESULT_SCHEMA,
        "report": str(args.report),
        "policy": str(args.policy),
        "registry": str(args.registry),
        "model_id": report.model_id,
        "gate": gate.to_dict(),
        "promotion": promotion,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(_summary(gate, promotion, args.output))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
