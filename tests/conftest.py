"""Test bootstrap: prefer repo-local .vendor packages when system site-packages lack deps."""
from __future__ import annotations

import sys
from pathlib import Path

_VENDOR = Path(__file__).resolve().parents[1] / ".vendor"
if _VENDOR.is_dir():
    vendor_str = str(_VENDOR)
    if vendor_str not in sys.path:
        sys.path.insert(0, vendor_str)
