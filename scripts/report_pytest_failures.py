#!/usr/bin/env python3
"""Emit GitHub annotations naming failed tests without publishing test output.

Only sanitized class and function names are reported, with parametrized values
removed. Assertion messages, captured output, paths from test data and local
credentials are never included in the annotation.
"""
from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def failure_names(report: Path) -> list[str]:
    root = ET.parse(report).getroot()
    names = set()
    for case in root.iter("testcase"):
        if case.find("failure") is None and case.find("error") is None:
            continue
        classname = re.sub(r"[^a-zA-Z0-9_.-]", "_", case.get("classname", "pytest"))
        # Pytest IDs can contain user-provided parameters. Do not publish them.
        function = case.get("name", "unknown").split("[", 1)[0]
        function = re.sub(r"[^a-zA-Z0-9_.-]", "_", function)
        names.add(f"{classname}::{function}")
    return sorted(names)


def main() -> int:
    if len(sys.argv) != 2:
        print("::error::Missing pytest report path")
        return 0
    try:
        names = failure_names(Path(sys.argv[1]))
    except (OSError, ET.ParseError):
        print("::error::Pytest did not produce a readable JUnit report")
        return 0
    for name in names:
        print(f"::error title=Pytest regression::{name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
