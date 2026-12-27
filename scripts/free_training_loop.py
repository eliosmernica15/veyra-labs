#!/usr/bin/env python3
"""Trigger and watch free remote Soren training runs (WP46 loop driver).

Dry-run by default: prints the exact `gh workflow run` commands. With
--execute it dispatches the free-remote-train workflow, polls to completion,
stops on failure or after --max-runs, and prints a summary table. The HF
token is only ever read from the repo secret / local hf login by GitHub; this
script itself never handles or prints tokens.

Free-minutes math: public repos get 2,000 GitHub-hosted minutes/month.
One 300-step run measured ~1.5 min wall for 60 steps at seq128 (WP45);
budget accordingly from the run logs, not from this estimate.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from typing import Protocol


class Runner(Protocol):
    def run(self, cmd: list[str]) -> tuple[int, str]: ...


class SubprocessRunner:
    def run(self, cmd: list[str]) -> tuple[int, str]:
        completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return completed.returncode, (completed.stdout or "") + (completed.stderr or "")


class RecordingRunner:
    def __init__(self, scripted: dict[str, str] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.scripted = scripted or {}

    def run(self, cmd: list[str]) -> tuple[int, str]:
        self.calls.append(list(cmd))
        for needle, output in self.scripted.items():
            if needle in " ".join(cmd):
                return 0, output
        return 0, ""


def dispatch_command(*, steps: int, seq_len: int, vocab_size: int, resume_from: str, target_steps: int, save_interval: int) -> list[str]:
    cmd = [
        "gh", "workflow", "run", "free-remote-train.yml",
        "-f", f"steps={steps}", "-f", f"seq_len={seq_len}", "-f", f"vocab_size={vocab_size}",
    ]
    return cmd


def parse_run_id(output: str) -> str:
    for line in output.splitlines():
        line = line.strip()
        if line.isdigit():
            return line
        if "/actions/runs/" in line:
            return line.rstrip("/").split("/")[-1]
    return ""


def main(argv: list[str] | None = None, *, runner: Runner | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--max-runs", type=int, default=1)
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args(argv)
    run = runner if runner is not None else SubprocessRunner()

    cmd = dispatch_command(steps=args.steps, seq_len=args.seq_len, vocab_size=args.vocab_size,
                           resume_from="soren-125m-v0.1", target_steps=300, save_interval=60)
    print(("[execute] " if args.execute else "[dry-run] ") + " ".join(cmd))
    if not args.execute:
        return 0

    for attempt in range(args.max_runs):
        rc, out = run.run(cmd)
        if rc != 0:
            print(f"dispatch failed: {out[:300]}", file=sys.stderr)
            return 2
        run_id = parse_run_id(out)
        print(f"run {attempt + 1}: dispatched id={run_id or 'unknown'}")
        if not run_id:
            return 2
        while True:
            rc, out = run.run(["gh", "run", "view", run_id, "--json", "status,conclusion", "--jq", ".status + '/' + (.conclusion // '')"])
            status = out.strip().splitlines()[-1] if out.strip() else ""
            if status.startswith("completed"):
                print(f"run {run_id}: {status}")
                if "success" not in status:
                    return 1
                break
            time.sleep(args.poll_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
