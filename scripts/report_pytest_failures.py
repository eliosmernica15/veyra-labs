#!/usr/bin/env python3
"""Emit privacy-conscious GitHub annotations naming failed tests.

Only aggregate counts, sanitized failure/skip names, failure-vs-setup type,
and known sandbox status words are reported. Parametrized values, traceback
text, captured output, test-data paths and credentials are never included.
"""
from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

_STATUSES = {"completed", "unavailable", "timeout", "runtime_error"}
_STATUS_PAIR = re.compile(r"assert\s+['\"](completed|unavailable|timeout|runtime_error)['\"]\s*==\s*['\"](completed|unavailable|timeout|runtime_error)['\"]")
_STATUS_FIELD = re.compile(r"['\"]status['\"]\s*:\s*['\"](completed|unavailable|timeout|runtime_error)['\"]")


def _case_name(case: ET.Element) -> str:
    classname = re.sub(r"[^a-zA-Z0-9_.-]", "_", case.get("classname", "pytest"))
    # Pytest IDs can contain user-provided parameters. Do not publish them.
    function = case.get("name", "unknown").split("[", 1)[0]
    function = re.sub(r"[^a-zA-Z0-9_.-]", "_", function)
    return f"{classname}::{function}"


def failure_details(report: Path) -> list[str]:
    root = ET.parse(report).getroot()
    names = set()
    for case in root.iter("testcase"):
        failure, error = case.find("failure"), case.find("error")
        if failure is None and error is None:
            continue
        entry = error if error is not None else failure
        category = "setup-or-collection" if error is not None else "test-failure"
        diagnostic = (entry.text or "") + " " + entry.get("message", "")
        statuses = set(_STATUS_FIELD.findall(diagnostic))
        for pair in _STATUS_PAIR.findall(diagnostic):
            statuses.update(pair)
        statuses &= _STATUSES
        suffix = ", sandbox-status-mentioned=" + "/".join(sorted(statuses)) if statuses else ""
        names.add(f"{_case_name(case)} ({category}{suffix})")
    return sorted(names)


def skipped_names(report: Path) -> list[str]:
    cases = ET.parse(report).getroot().iter("testcase")
    return sorted({_case_name(case) for case in cases if case.find("skipped") is not None
                   and case.find("failure") is None and case.find("error") is None})


def case_counts(report: Path) -> dict[str, int]:
    cases = list(ET.parse(report).getroot().iter("testcase"))
    errors = sum(case.find("error") is not None for case in cases)
    failed = sum(case.find("failure") is not None and case.find("error") is None for case in cases)
    skipped = sum(case.find("skipped") is not None and case.find("failure") is None and
                  case.find("error") is None for case in cases)
    return {"tests": len(cases), "passed": len(cases) - errors - failed - skipped,
            "failed": failed, "errors": errors, "skipped": skipped}


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print("::error::Missing pytest report path")
        return 0
    label = sys.argv[2] if len(sys.argv) == 3 and sys.argv[2] in {"ASCEND-6", "Stage-B-C"} else "pytest"
    try:
        report = Path(sys.argv[1])
        names, counts, skipped = failure_details(report), case_counts(report), skipped_names(report)
    except (OSError, ET.ParseError):
        print("::error::Pytest did not produce a readable JUnit report")
        return 0
    print("::notice title=Pytest summary::{} tests={} passed={} failed={} errors={} skipped={}".format(
        label, counts["tests"], counts["passed"], counts["failed"], counts["errors"], counts["skipped"]))
    for name in skipped:
        print(f"::notice title=Pytest skipped::{label} {name}")
    for name in names:
        print(f"::error title=Pytest regression::{name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
