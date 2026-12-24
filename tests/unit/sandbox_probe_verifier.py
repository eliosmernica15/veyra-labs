"""Tiny picklable verifier used by the sandbox subprocess test.

Kept in its own importable module (tests/unit is added to PYTHONPATH by the
test) so the sandboxed child process can unpickle the verifier without
importing the whole pytest test module.
"""
from __future__ import annotations

import time


class SleeperVerifier:
    verifier_id = "test.sleeper"
    seed = 0

    def verify(self, prompt: str, completion: str) -> float:
        time.sleep(60)
        return 0.0
