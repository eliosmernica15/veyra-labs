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
import os
import subprocess
import sys
import time
from typing import Any, Protocol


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


def dispatch_command(
    *,
    steps: int,
    seq_len: int,
    vocab_size: int,
    batch_size: int = 1,
    lr: float | None = None,
    warmup_steps: int = 0,
    resume_from: str = "",
    target_steps: int = 0,
    save_interval: int = 0,
    corpus_source: str = "",
    corpus_max_mb: Any = "",
    corpus_offset: Any = "",
    tokenizer_path: str = "",
    license_review_ref: str = "",
    out_subdir: str = "",
) -> list[str]:
    """Build the ``gh workflow run`` command (WP50 corpus fields optional).

    Backward compatible: omitting the corpus fields (defaults empty) yields a
    repo-corpus dispatch with no corpus inputs. Corpus fields are only passed
    when ``corpus_source`` is non-empty; the license review ref is not a
    secret (workflow inputs are visible in logs), HF_TOKEN stays a secret.
    """
    cmd = [
        "gh", "workflow", "run", "free-remote-train.yml",
        "-f", f"steps={steps}", "-f", f"seq_len={seq_len}", "-f", f"vocab_size={vocab_size}",
        "-f", f"batch_size={batch_size}",
    ]
    if lr is not None:
        cmd += ["-f", f"lr={lr:g}"]
    if warmup_steps:
        cmd += ["-f", f"warmup_steps={warmup_steps}"]
    if resume_from:
        cmd += ["-f", f"resume_from={resume_from}"]
    if target_steps:
        cmd += ["-f", f"target_steps={target_steps}"]
    if save_interval:
        cmd += ["-f", f"save_interval={save_interval}"]
    if out_subdir:
        cmd += ["-f", f"out_subdir={out_subdir}"]
    if corpus_source:
        cmd += ["-f", f"corpus_source={corpus_source}"]
        if corpus_max_mb != "":
            cmd += ["-f", f"corpus_max_mb={corpus_max_mb}"]
        if corpus_offset != "":
            cmd += ["-f", f"corpus_offset={corpus_offset}"]
        if tokenizer_path:
            cmd += ["-f", f"tokenizer_path={tokenizer_path}"]
        if license_review_ref:
            cmd += ["-f", f"license_review_ref={license_review_ref}"]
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
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--max-runs", type=int, default=1)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--resume-from", default="soren-125m-v0.1")
    parser.add_argument("--target-steps", type=int, default=300)
    parser.add_argument("--save-interval", type=int, default=60)
    parser.add_argument("--corpus-source", default="", help="corpus catalog key; empty = repo-corpus run")
    parser.add_argument("--corpus-max-mb", default="", help="streaming cap on bytes kept this run (MiB)")
    parser.add_argument("--corpus-offset", default="", help="stream record cursor to start at (empty/0 + resume = checkpoint cursor)")
    parser.add_argument("--tokenizer-path", default="", help="pinned tokenizer release path/subpath; required with --corpus-source")
    parser.add_argument("--license-review-ref", default="", help="license review ref (default: env SOREN_LICENSE_REVIEW_REF); not a secret")
    parser.add_argument("--out-subdir", default="", help="output checkpoint subdir (default: workflow default soren-125m-v0.1; use a fresh name for a new corpus lineage)")
    args = parser.parse_args(argv)
    run = runner if runner is not None else SubprocessRunner()

    cmd = dispatch_command(
        steps=args.steps, seq_len=args.seq_len, vocab_size=args.vocab_size,
        batch_size=args.batch_size, lr=args.lr, warmup_steps=args.warmup_steps,
        resume_from=args.resume_from, target_steps=args.target_steps, save_interval=args.save_interval,
        corpus_source=args.corpus_source, corpus_max_mb=args.corpus_max_mb, corpus_offset=args.corpus_offset,
        tokenizer_path=args.tokenizer_path,
        license_review_ref=args.license_review_ref or os.environ.get("SOREN_LICENSE_REVIEW_REF", ""),
        out_subdir=args.out_subdir,
    )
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
