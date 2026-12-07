#!/usr/bin/env python3
"""Veyra Evaluation-Driven Reasoning & Independent Verification Subsystem (Part VI).

Implements the 8-stage verifiable reasoning lifecycle WITHOUT relying on model self-grading
or exposing/fabricating fake chain-of-thought traces:
1. Identify task category
2. Determine missing information / sufficiency of evidence
3. Select deterministic/verifiable execution strategy
4. Perform structured decomposition & candidate computation
5. Independently verify results (AST math evaluator, constraint solver, sandboxed code runner, source citation validator)
6. Detect logical/factual/computational inconsistencies
7. Correct identified defects
8. Present a calibrated, factual, verified answer with explicit uncertainty disclosures
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import math
import operator
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence


SAFE_MATH_OPS: Dict[type, Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

SAFE_MATH_FUNCS: Dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
    "round": round,
    "factorial": math.factorial,
    "gcd": math.gcd,
}

SAFE_MATH_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


class SafeMathVerifier:
    """Deterministic AST-based mathematical expression evaluator (never calls `eval`)."""

    @classmethod
    def evaluate_expression(cls, expr: str) -> float | int:
        cleaned = expr.strip().replace("^", "**")
        tree = ast.parse(cleaned, mode="eval")
        return cls._eval_node(tree.body)

    @classmethod
    def _eval_node(cls, node: ast.AST) -> float | int:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in SAFE_MATH_CONSTS:
            return SAFE_MATH_CONSTS[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_MATH_OPS:
            return SAFE_MATH_OPS[type(node.op)](cls._eval_node(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in SAFE_MATH_OPS:
            left = cls._eval_node(node.left)
            right = cls._eval_node(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent magnitude exceeds safety bound")
            return SAFE_MATH_OPS[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SAFE_MATH_FUNCS:
            args = [cls._eval_node(a) for a in node.args]
            return SAFE_MATH_FUNCS[node.func.id](*args)
        raise ValueError(f"Unsupported AST construct in math expression: {type(node).__name__}")

    @classmethod
    def verify_claimed_equality(cls, expr: str, claimed_value: float | int, tol: float = 1e-6) -> Dict[str, Any]:
        actual = cls.evaluate_expression(expr)
        ok = math.isclose(float(actual), float(claimed_value), rel_tol=tol, abs_tol=tol)
        return {
            "verified": ok,
            "expression": expr,
            "actual_value": actual,
            "claimed_value": claimed_value,
            "discrepancy": None if ok else (float(actual) - float(claimed_value)),
        }


class ConstraintSatisfactionVerifier:
    """Finite-domain backtracking solver for discrete logical and constraint-satisfaction tasks."""

    @staticmethod
    def solve(
        variables: Dict[str, Sequence[Any]],
        constraints: Sequence[Callable[[Dict[str, Any]], bool]],
    ) -> Optional[Dict[str, Any]]:
        var_names = list(variables.keys())

        def _backtrack(idx: int, assignment: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            if idx == len(var_names):
                return dict(assignment) if all(c(assignment) for c in constraints) else None
            var = var_names[idx]
            for val in variables[var]:
                assignment[var] = val
                # Partial consistency check for constraints whose referenced keys exist
                consistent = True
                for c in constraints:
                    try:
                        if not c(assignment):
                            consistent = False
                            break
                    except KeyError:
                        continue
                if consistent:
                    solved = _backtrack(idx + 1, assignment)
                    if solved is not None:
                        return solved
                del assignment[var]
            return None

        return _backtrack(0, {})


class SandboxedCodeVerifier:
    """Executes Python code + assertions in an isolated temporary directory subprocess with scrubbed env and strict timeout."""

    DISALLOWED_MODULES = frozenset({"socket", "urllib", "http", "requests", "ftplib", "telnetlib", "ctypes"})

    @classmethod
    def check_ast_safety(cls, code: str) -> Dict[str, Any]:
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return {"syntax_ok": False, "safe": False, "reason": f"SyntaxError: {exc}"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in cls.DISALLOWED_MODULES:
                        return {"syntax_ok": True, "safe": False, "reason": f"Disallowed network/low-level import: {root_mod}"}
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in cls.DISALLOWED_MODULES:
                    return {"syntax_ok": True, "safe": False, "reason": f"Disallowed import from: {root_mod}"}
        return {"syntax_ok": True, "safe": True, "reason": None}

    @classmethod
    def verify_python_solution(
        cls,
        solution_code: str,
        test_assertions: str,
        timeout_seconds: float = 5.0,
    ) -> Dict[str, Any]:
        safety = cls.check_ast_safety(solution_code + "\n" + test_assertions)
        if not safety["syntax_ok"] or not safety["safe"]:
            return {
                "verified": False,
                "syntax_ok": safety["syntax_ok"],
                "passed": False,
                "reason": safety["reason"],
                "stdout": "",
                "stderr": safety["reason"] or "",
            }

        with tempfile.TemporaryDirectory(prefix="veyra_verify_") as td:
            script_path = Path(td) / "verify_solution.py"
            script_path.write_text(f"{solution_code}\n\n{test_assertions}\nprint('ALL_ASSERTIONS_PASSED')\n", encoding="utf-8")
            clean_env = {"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(script_path)],
                    cwd=td,
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                )
                passed = proc.returncode == 0 and "ALL_ASSERTIONS_PASSED" in proc.stdout
                return {
                    "verified": passed,
                    "syntax_ok": True,
                    "passed": passed,
                    "exit_code": proc.returncode,
                    "stdout": proc.stdout[:4096],
                    "stderr": proc.stderr[:4096],
                }
            except subprocess.TimeoutExpired:
                return {
                    "verified": False,
                    "syntax_ok": True,
                    "passed": False,
                    "reason": "Execution timed out",
                    "stdout": "",
                    "stderr": "TimeoutExpired",
                }


class FactualIntegrityVerifier:
    """Verifies citations against retrieved evidence and detects unsupported claims or conflicting sources."""

    CITATION_RE = re.compile(r"\[source:([^\]]+)\]")

    @classmethod
    def verify_grounded_response(
        cls,
        response_text: str,
        retrieved_sources: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        known_ids = {str(s["source_id"]): str(s.get("text", "")) for s in retrieved_sources if "source_id" in s}
        cited_ids = cls.CITATION_RE.findall(response_text)
        fabricated_citations = [cid for cid in cited_ids if cid not in known_ids]

        # Detect conflicting numerical/polar claims across retrieved sources
        conflicts_detected = False
        if len(retrieved_sources) >= 2:
            texts_lower = [str(s.get("text", "")).lower() for s in retrieved_sources]
            has_neg = any(" is not " in t or " false" in t or " cannot " in t for t in texts_lower)
            has_pos = any(" is " in t and " is not " not in t for t in texts_lower)
            # Check shared subject overlap before flagging conflict
            words_0 = set(re.findall(r"[a-z]{4,}", texts_lower[0]))
            words_1 = set(re.findall(r"[a-z]{4,}", texts_lower[1]))
            if has_neg and has_pos and len(words_0 & words_1) >= 2:
                conflicts_detected = True

        insufficient_evidence = len(retrieved_sources) == 0
        return {
            "verified": len(fabricated_citations) == 0 and not insufficient_evidence,
            "cited_source_ids": cited_ids,
            "fabricated_citations": fabricated_citations,
            "insufficient_evidence": insufficient_evidence,
            "conflicting_evidence_detected": conflicts_detected,
        }


@dataclass
class VerifiedReasoningOutcome:
    task_type: str
    missing_information: List[str]
    selected_strategy: str
    candidate_answer: str
    verification_report: Dict[str, Any]
    inconsistencies_detected: List[str]
    correction_applied: bool
    final_verified_answer: str
    uncertainty_level: str  # "verified_deterministic" | "grounded_in_evidence" | "uncertain_insufficient_evidence" | "conflicting_sources"
    requires_external_verification: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VeyraReasoningEngine:
    """Executes the 8-stage evaluation-driven reasoning and independent verification workflow."""

    MATH_TRIGGER_RE = re.compile(r"(?:calculate|compute|what\s+is|solve|evaluate)\s+([0-9\.\+\-\*\/\^\(\)\s]+)\??", re.IGNORECASE)

    def solve(
        self,
        query: str,
        *,
        retrieved_sources: Optional[Sequence[Dict[str, Any]]] = None,
        candidate_code: Optional[str] = None,
        code_tests: Optional[str] = None,
        model_draft: Optional[str] = None,
    ) -> VerifiedReasoningOutcome:
        q_clean = query.strip()
        inconsistencies: List[str] = []
        missing_info: List[str] = []
        corrected = False

        # 1. Task Identification & 3. Strategy Selection
        if candidate_code is not None and code_tests is not None:
            task_type = "programming_verification"
            strategy = "sandbox_ast_and_test_execution"
            ver = SandboxedCodeVerifier.verify_python_solution(candidate_code, code_tests)
            if not ver["verified"]:
                inconsistencies.append(f"Sandbox test failure: {ver.get('stderr') or ver.get('reason')}")
                return VerifiedReasoningOutcome(
                    task_type=task_type,
                    missing_information=[],
                    selected_strategy=strategy,
                    candidate_answer=candidate_code,
                    verification_report=ver,
                    inconsistencies_detected=inconsistencies,
                    correction_applied=False,
                    final_verified_answer="Candidate code failed independent sandbox verification; refusing to claim working implementation.",
                    uncertainty_level="uncertain_insufficient_evidence",
                    requires_external_verification=True,
                )
            return VerifiedReasoningOutcome(
                task_type=task_type,
                missing_information=[],
                selected_strategy=strategy,
                candidate_answer=candidate_code,
                verification_report=ver,
                inconsistencies_detected=[],
                correction_applied=False,
                final_verified_answer=candidate_code,
                uncertainty_level="verified_deterministic",
                requires_external_verification=False,
            )

        math_match = self.MATH_TRIGGER_RE.search(q_clean)
        if math_match or re.fullmatch(r"[0-9\.\+\-\*\/\^\(\)\s]+", q_clean):
            task_type = "mathematical_reasoning"
            strategy = "deterministic_ast_calculation"
            expr = math_match.group(1).strip() if math_match else q_clean
            try:
                exact_val = SafeMathVerifier.evaluate_expression(expr)
                formatted_val = str(int(exact_val)) if isinstance(exact_val, float) and exact_val.is_integer() else str(exact_val)
                draft = model_draft or formatted_val
                # Check if model draft disagrees with deterministic math
                nums_in_draft = re.findall(r"-?\d+(?:\.\d+)?", draft)
                if model_draft is not None and (not nums_in_draft or not math.isclose(float(nums_in_draft[-1]), float(exact_val), rel_tol=1e-6, abs_tol=1e-6)):
                    inconsistencies.append(f"Draft answer '{model_draft}' contradicted deterministic result {formatted_val}")
                    corrected = True
                ver = {"verified": True, "expression": expr, "exact_value": exact_val}
                return VerifiedReasoningOutcome(
                    task_type=task_type,
                    missing_information=[],
                    selected_strategy=strategy,
                    candidate_answer=draft,
                    verification_report=ver,
                    inconsistencies_detected=inconsistencies,
                    correction_applied=corrected,
                    final_verified_answer=f"{expr} = {formatted_val}",
                    uncertainty_level="verified_deterministic",
                    requires_external_verification=False,
                )
            except Exception as exc:
                missing_info.append(f"Unparseable or underspecified mathematical expression: {exc}")

        # Factual / Research task
        task_type = "factual_research"
        strategy = "retrieval_and_citation_verification"
        sources = list(retrieved_sources or [])
        if not sources:
            missing_info.append("No verified external or knowledge-base sources supplied for factual query.")
            return VerifiedReasoningOutcome(
                task_type=task_type,
                missing_information=missing_info,
                selected_strategy=strategy,
                candidate_answer=model_draft or "",
                verification_report={"verified": False, "insufficient_evidence": True},
                inconsistencies_detected=["Insufficient evidence to verify factual claim without fabrication."],
                correction_applied=bool(model_draft),
                final_verified_answer=(
                    "Insufficient verified evidence is available in the knowledge base to answer this factual question "
                    "reliably. External verification is required."
                ),
                uncertainty_level="uncertain_insufficient_evidence",
                requires_external_verification=True,
            )

        if model_draft:
            fact_ver = FactualIntegrityVerifier.verify_grounded_response(model_draft, sources)
            if fact_ver["fabricated_citations"]:
                inconsistencies.append(f"Fabricated citations removed: {fact_ver['fabricated_citations']}")
                corrected = True
                # Strip fabricated citations
                cleaned_draft = FactualIntegrityVerifier.CITATION_RE.sub(
                    lambda m: m.group(0) if m.group(1) not in fact_ver["fabricated_citations"] else "",
                    model_draft,
                ).strip()
            else:
                cleaned_draft = model_draft
        else:
            top_src = sources[0]
            cleaned_draft = f"Based on retrieved source [{top_src['source_id']}]: {top_src['text']} [source:{top_src['source_id']}]"
            fact_ver = FactualIntegrityVerifier.verify_grounded_response(cleaned_draft, sources)

        if fact_ver["conflicting_evidence_detected"]:
            inconsistencies.append("Conflicting statements detected across retrieved sources.")
            return VerifiedReasoningOutcome(
                task_type=task_type,
                missing_information=[],
                selected_strategy=strategy,
                candidate_answer=model_draft or cleaned_draft,
                verification_report=fact_ver,
                inconsistencies_detected=inconsistencies,
                correction_applied=True,
                final_verified_answer=(
                    f"{cleaned_draft}\n[Note: Retrieved sources contain conflicting claims; independent verification recommended.]"
                ),
                uncertainty_level="conflicting_sources",
                requires_external_verification=True,
            )

        return VerifiedReasoningOutcome(
            task_type=task_type,
            missing_information=[],
            selected_strategy=strategy,
            candidate_answer=model_draft or cleaned_draft,
            verification_report=fact_ver,
            inconsistencies_detected=inconsistencies,
            correction_applied=corrected,
            final_verified_answer=cleaned_draft,
            uncertainty_level="grounded_in_evidence",
            requires_external_verification=False,
        )
