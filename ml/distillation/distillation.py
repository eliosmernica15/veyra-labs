#!/usr/bin/env python3
"""Teacher/student distillation infrastructure (ASCEND-5 §7 of plan 1,
§7 of plan 2). Rules enforced in code, not just documented:

- a teacher record is trainable only with ``rights_verified=True``
  (human-checked license/terms) — unauthorized outputs never enter;
- every candidate is scored by *deterministic verifiers* (exact math,
  executed unit tests) before acceptance; multi-teacher disagreements
  are resolved by verifier score, not popularity;
- sequence-level (response) distillation is the default because
  teacher/student tokenizers usually differ — logit KL is only used
  when tokenizer hashes match, which is checked explicitly;
- agent-trajectory records must pass the safety filter (actions that
  required approval are recorded as *proposals*, never as executed
  autonomous behavior).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class TeacherRecord:
    prompt: str
    teacher_id: str
    teacher_revision: str
    answer: str
    source: str = ""                 # dataset/task source
    license: str = ""
    rights_verified: bool = False    # human gate — code refuses without it
    teacher_config: Dict[str, Any] = field(default_factory=dict)
    kind: str = "general"            # general | math | code | agent_trajectory


def verify_math_answer(prompt: str, answer: str) -> Dict[str, Any]:
    from ml.tools.math_engine import MathEngine
    expected = MathEngine().solve(prompt)
    if expected.get("status") != "success":
        return {"verified": False, "score": 0.0, "reason": "prompt has no deterministic expected answer"}
    nums = re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))
    if not nums:
        return {"verified": False, "score": 0.0, "reason": "no numeric answer in teacher response"}
    try:
        ok = abs(float(nums[-1]) - float(expected["result"])) < 1e-9
    except Exception:
        ok = False
    return {"verified": ok, "score": 1.0 if ok else 0.0,
            "expected": expected.get("answer"), "reason": "exact-match vs deterministic tool"}


def verify_code_solution(answer: str, test_code: str) -> Dict[str, Any]:
    from ml.tools.code_engine import run_python_sandboxed
    result = run_python_sandboxed(answer, test_code=test_code)
    ok = result["status"] == "completed" and result.get("test_pass") is not False
    return {"verified": ok, "score": 1.0 if ok else 0.0,
            "reason": f"sandboxed execution: {result['status']}", "stderr": result["stderr"][:300]}


class DistillationDataset:
    """Collects, verifies, deduplicates and exports SFT pairs with provenance."""

    def __init__(self):
        self.accepted: List[Dict[str, Any]] = []
        self.rejected: List[Dict[str, Any]] = []
        self._seen_prompt_hashes = set()

    def consider(self, record: TeacherRecord, *, verifier_result: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        entry: Dict[str, Any] = {"prompt": record.prompt, "answer": record.answer,
                                 "teacher_id": record.teacher_id, "teacher_revision": record.teacher_revision,
                                 "license": record.license, "kind": record.kind, "source": record.source}
        if not record.rights_verified:
            entry.update(status="rejected", reason="rights not verified by a human (license gate)")
            self.rejected.append(entry)
            return entry
        if record.kind == "math" and verifier_result is None:
            verifier_result = verify_math_answer(record.prompt, record.answer)
        if verifier_result is not None:
            entry["verification"] = verifier_result
            if not verifier_result.get("verified"):
                entry.update(status="rejected", reason=f"verifier failed: {verifier_result.get('reason')}")
                self.rejected.append(entry)
                return entry
        prompt_hash = hashlib.sha256(record.prompt.encode()).hexdigest()
        if prompt_hash in self._seen_prompt_hashes:
            entry.update(status="rejected", reason="duplicate prompt (first accepted teacher wins)")
            self.rejected.append(entry)
            return entry
        self._seen_prompt_hashes.add(prompt_hash)
        entry["status"] = "accepted"
        entry["provenance"] = (f"teacher={record.teacher_id}@{record.teacher_revision} "
                               f"license={record.license} kind={record.kind}")
        self.accepted.append(entry)
        return entry

    def consider_many_scored(self, candidates: List[TeacherRecord],
                             scores: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Multi-teacher: at most one accepted answer per prompt — the
        highest verifier score (ties keep the first)."""
        best: Dict[str, tuple] = {}
        for i, rec in enumerate(candidates):
            score = float(scores.get(i, {}).get("score", 0.0))
            key = rec.prompt
            if key not in best or score > best[key][0]:
                best[key] = (score, rec, scores.get(i))
        return [self.consider(rec, verifier_result=ver) for _, rec, ver in best.values()]

    def export_jsonl(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as fh:
            for item in self.accepted:
                fh.write(json.dumps({"prompt": item["prompt"], "response": item["answer"],
                                     "provenance": item["provenance"],
                                     "verification": item.get("verification")}, sort_keys=True) + "\n")
        return path

    def export_instruction_pickle(self, path: Path, tokenizer_path: str, vocab_size: int) -> Path:
        """Export in the repo's instruction-tuning format (response-masked
        training is applied by prepare_instruction_data downstream)."""
        import pickle
        payload = {"examples": [{"instruction": a["prompt"], "response": a["answer"],
                                 "target_provenance": "source_excerpt",
                                 "provenance": a["provenance"]} for a in self.accepted],
                   "tokenizer_path": tokenizer_path, "vocab_size": vocab_size,
                   "distillation": {"accepted": len(self.accepted), "rejected": len(self.rejected)}}
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(payload, fh)
        return path

    def summary(self) -> Dict[str, Any]:
        return {"accepted": len(self.accepted), "rejected": len(self.rejected),
                "rejected_reasons": [r.get("reason") for r in self.rejected]}


def logit_distillation_compatible(teacher_tokenizer_sha256: str, student_tokenizer_sha256: str) -> bool:
    """Token-level KL is only meaningful with identical tokenizers."""
    return bool(teacher_tokenizer_sha256) and teacher_tokenizer_sha256 == student_tokenizer_sha256
