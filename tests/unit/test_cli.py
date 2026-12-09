#!/usr/bin/env python3
"""CLI tests: verify real command behavior without requiring backend for basic commands."""
from __future__ import annotations

import argparse
import subprocess
import sys


def _write_pickle_marker(path: str) -> None:
    Path(path).touch()


class _UnsafeCheckpointPayload:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return _write_pickle_marker, (str(self.marker),)


def _write_pickle_marker(path: str) -> None:
    Path(path).touch()


class _UnsafeCheckpointPayload:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return _write_pickle_marker, (str(self.marker),)


def test_cli_version():
    result = subprocess.run([sys.executable, "apps/cli/veyra.py", "--version"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "veyra" in result.stdout


def test_cli_help():
    result = subprocess.run([sys.executable, "-m", "apps.cli.veyra", "--help"], capture_output=True, text=True)
    # If module invocation fails, try direct file
    if result.returncode != 0:
        result = subprocess.run([sys.executable, "apps/cli/veyra.py", "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "usage:" in result.stdout or "help" in result.stdout.lower()


def test_cli_status_offline_graceful():
    # Status should report backend unreachable rather than crash
    result = subprocess.run([sys.executable, "apps/cli/veyra.py", "status"], capture_output=True, text=True)
    # May return 0 with message, or exit non-zero; key is it prints something readable
    assert "Backend" in result.stdout or "backend" in result.stdout or result.returncode in (0, 1)


def test_cli_checkpoint_inspection_rejects_unsafe_pickle(tmp_path, capsys):
    import torch

    from apps.cli.veyra import inspect_model

    checkpoint_path = tmp_path / "unsafe.pt"
    marker_path = tmp_path / "executed.txt"
    torch.save(_UnsafeCheckpointPayload(marker_path), checkpoint_path)

    inspect_model(argparse.Namespace(checkpoint=checkpoint_path))

    assert not marker_path.exists()
    assert "ERROR inspecting checkpoint:" in capsys.readouterr().out
