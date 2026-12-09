#!/usr/bin/env python3
"""Emit privacy-conscious GitHub annotations naming failed tests.

Only sanitized class/function names, failure-vs-setup type, and known sandbox
status words are reported. Parametrized values, traceback text, captured
output, test-data paths and local credentials are never included.
"""
from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

_STATUSES = {"completed", "unavailable", "timeout", "runtime_error"}
_STATUS_PAIR = re.compile(r"assert\s+['\"](completed|unavailable|timeout|runtime_error)['\"]\s*==\s*['\"](completed|unavailable|timeout|runtime_error)['\"]")
_STATUS_FIELD = re.compile(r"['\"]status['\"]\s*:\s*['\"](completed|unavailable|timeout|runtime_error)['\"]")


def failure_details(report: Path) -> list[str]:
    root = ET.parse(report).getroot()
    names = set()
    for case in root.iter("testcase"):
        failure, error = case.find("failure"), case.find("error")
        if failure is None and error is None:
            continue
        classname = re.sub(r"[^a-zA-Z0-9_.-]", "_", case.get("classname", "pytest"))
        # Pytest IDs can contain user-provided parameters. Do not publish them.
        function = case.get("name", "unknown").split("[", 1)[0]
        function = re.sub(r"[^a-zA-Z0-9_.-]", "_", function)
        entry = error if error is not None else failure
        category = "setup-or-collection" if error is not None else "test-failure"
        diagnostic = (entry.text or "") + " " + entry.get("message", "")
        statuses = set(_STATUS_FIELD.findall(diagnostic))
        for pair in _STATUS_PAIR.findall(diagnostic):
            statuses.update(pair)
        statuses &= _STATUSES
        suffix = ", sandbox-status-mentioned=" + "/".join(sorted(statuses)) if statuses else ""
        names.add(f"{classname}::{function} ({category}{suffix})")
    return sorted(names)


def main() -> int:
    if len(sys.argv) != 2:
        print("::error::Missing pytest report path")
        return 0
    try:
        names = failure_details(Path(sys.argv[1]))
    except (OSError, ET.ParseError):
        print("::error::Pytest did not produce a readable JUnit report")
        return 0
    for name in names:
        print(f"::error title=Pytest regression::{name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
