"""Advanced reasoning engine: CoT × self-consistency × critique × verifier × ReAct."""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import math
import operator
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from ml.inference.beam import beam_search, decode_beams, generate_adaptive
from ml.path_utils import resolve_portable_path
from ml.reasoning.cot import build_cot_prompt, parse_cot, self_consistency_vote
from ml.reasoning.critique import build_critique_prompt, parse_critique, should_revise
from ml.reasoning.react import ReActPlanner, ReActTrace
from ml.reasoning.verifier import extract_numeric_consensus, rank_candidates
from ml.tokenizer.train_tokenizer import load_tokenizer
from ml.training.checkpoint import load_checkpoint


@dataclass
class ReasoningResult:
    question: str
    final_answer: str
    confidence: float
    mode: str
    candidates: list[str] = field(default_factory=list)
    cot_traces: list[str] = field(default_factory=list)
    critique: str | None = None
    react: ReActTrace | None = None
    verifier_scores: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


class AdvancedReasoningEngine:
    """High-level multi-strategy reasoner around a Veyra checkpoint."""

    def __init__(
        self,
        checkpoint_path: Path,
        *,
        tokenizer_path: Path | None = None,
        device: str | None = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.model, self.state, self.config = load_checkpoint(self.checkpoint_path)
        recorded = self.state.get("tokenizer_path")
        if recorded:
            recorded = resolve_portable_path(recorded)
            if tokenizer_path is not None and resolve_portable_path(tokenizer_path).resolve() != recorded.resolve():
                raise ValueError("Tokenizer does not match checkpoint")
            tokenizer_path = recorded
        if tokenizer_path is None:
            raise ValueError("No tokenizer path available")
        self.tokenizer = load_tokenizer(tokenizer_path)
        self.eos_id = self.tokenizer.token_to_id("</s>")
        self.pad_id = self.tokenizer.token_to_id("<pad>")
        if device is not None:
            self.model.to(torch.device(device))
        self.model.eval()

    def _encode(self, text: str) -> torch.Tensor:
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if not ids:
            raise ValueError("Empty encoding")
        return torch.tensor([ids], dtype=torch.long)

    def _generate_text(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        seed: int | None = None,
        adaptive: bool = True,
    ) -> str:
        input_ids = self._encode(prompt)
        prompt_len = input_ids.shape[1]
        with torch.no_grad():
            if adaptive:
                output_ids, _temps = generate_adaptive(
                    self.model,
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    eos_token_id=self.eos_id,
                    seed=seed,
                )
            else:
                output_ids = self.model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    eos_token_id=self.eos_id,
                    pad_token_id=self.pad_id,
                    seed=seed,
                    use_cache=True,
                )
        return self.tokenizer.decode(output_ids[0, prompt_len:].tolist())

    def reason_cot_consistency(
        self,
        question: str,
        *,
        samples: int = 5,
        max_new_tokens: int = 80,
        temperature: float = 0.9,
        seed: int = 0,
        revise: bool = True,
    ) -> ReasoningResult:
        if samples <= 0:
            raise ValueError("samples must be positive")
        prompt = build_cot_prompt(question)
        candidates: list[str] = []
        traces: list[str] = []
        for i in range(samples):
            text = self._generate_text(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                seed=seed + i,
            )
            parsed = parse_cot(text)
            traces.append(parsed.reasoning)
            candidates.append(parsed.answer or text)
        winner, confidence, counts = self_consistency_vote(candidates)
        numeric = extract_numeric_consensus(candidates)
        if numeric and confidence < 0.5:
            winner = numeric
            confidence = max(confidence, 0.5)

        critique_text = None
        final = winner
        if revise and should_revise(confidence=confidence):
            critique_prompt = build_critique_prompt(question, winner or (candidates[0] if candidates else ""))
            critique_raw = self._generate_text(
                critique_prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                seed=seed + 100,
            )
            critique = parse_critique(critique_raw)
            critique_text = critique.critique
            if critique.revised_answer:
                final = critique.revised_answer

        ranked = rank_candidates(
            candidates + ([final] if final not in candidates else []),
            question=question,
            model=self.model,
            prompt_ids=self._encode(prompt)[0],
            tokenizer=self.tokenizer,
        )
        if ranked and ranked[0].score > 0:
            # Prefer verifier top if it agrees with majority or confidence is weak
            if confidence < 0.6 or normalize_match(ranked[0].text, final):
                final = ranked[0].text

        return ReasoningResult(
            question=question,
            final_answer=final,
            confidence=float(confidence),
            mode="cot_self_consistency",
            candidates=candidates,
            cot_traces=traces,
            critique=critique_text,
            verifier_scores=[
                {"text": s.text, "score": s.score, "details": s.details} for s in ranked[:5]
            ],
            meta={"vote_counts": counts, "samples": samples, "numeric_consensus": numeric},
        )

    def reason_beam(
        self,
        question: str,
        *,
        beam_width: int = 4,
        max_new_tokens: int = 64,
    ) -> ReasoningResult:
        prompt = build_cot_prompt(question)
        input_ids = self._encode(prompt)
        beams = beam_search(
            self.model,
            input_ids,
            beam_width=beam_width,
            max_new_tokens=max_new_tokens,
            eos_token_id=self.eos_id,
        )
        texts = decode_beams(self.tokenizer, beams, prompt_len=input_ids.shape[1])
        answers = [parse_cot(text).answer or text for text in texts]
        ranked = rank_candidates(answers, question=question)
        final = ranked[0].text if ranked else (answers[0] if answers else "")
        return ReasoningResult(
            question=question,
            final_answer=final,
            confidence=min(1.0, 0.35 + 0.15 * beam_width),
            mode="beam_search",
            candidates=answers,
            cot_traces=texts,
            verifier_scores=[{"text": s.text, "score": s.score} for s in ranked[:5]],
            meta={"beam_width": beam_width, "beam_scores": [b.score for b in beams]},
        )

    def reason_react(
        self,
        question: str,
        *,
        max_steps: int = 4,
        max_new_tokens: int = 64,
        observation_fn: Callable[[Any], str] | None = None,
        seed: int = 0,
    ) -> ReasoningResult:
        planner = ReActPlanner(max_steps=max_steps, observation_fn=observation_fn)
        counter = {"n": 0}

        def generate_fn(prompt: str) -> str:
            text = self._generate_text(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                seed=seed + counter["n"],
            )
            counter["n"] += 1
            return text

        trace = planner.plan(question, generate_fn)
        return ReasoningResult(
            question=question,
            final_answer=trace.final_answer,
            confidence=0.7 if trace.completed else 0.4,
            mode="react",
            react=trace,
            meta={
                "steps": len(trace.steps),
                "completed": trace.completed,
                "awaiting_observation": not trace.completed and bool(trace.steps and trace.steps[-1].tool_calls),
            },
        )

    def reason(
        self,
        question: str,
        *,
        strategy: str = "auto",
        **kwargs: Any,
    ) -> ReasoningResult:
        strategy = strategy.lower()
        if strategy == "auto":
            # Prefer CoT consistency for general Q; ReAct if question looks tool-y
            q = question.casefold()
            if any(token in q for token in ("file", "search", "read", "list", "docs", "tool")):
                strategy = "react"
            else:
                strategy = "cot"
        if strategy in {"cot", "cot_self_consistency", "consistency"}:
            allowed = {"samples", "max_new_tokens", "temperature", "seed", "revise"}
            return self.reason_cot_consistency(
                question, **{k: v for k, v in kwargs.items() if k in allowed}
            )
        if strategy in {"beam", "beam_search"}:
            allowed = {"beam_width", "max_new_tokens"}
            return self.reason_beam(
                question, **{k: v for k, v in kwargs.items() if k in allowed}
            )
        if strategy == "react":
            allowed = {"max_steps", "max_new_tokens", "observation_fn", "seed"}
            # map common alias
            if "max_react_steps" in kwargs and "max_steps" not in kwargs:
                kwargs = {**kwargs, "max_steps": kwargs["max_react_steps"]}
            return self.reason_react(
                question, **{k: v for k, v in kwargs.items() if k in allowed}
            )
        raise ValueError(f"Unknown reasoning strategy: {strategy}")


def normalize_match(a: str, b: str) -> bool:
    from ml.reasoning.cot import normalize_answer
    return normalize_answer(a) == normalize_answer(b)

# ---------------------------------------------------------------------------
# Evaluation-driven reasoning & independent verification API (verifiers and
# VeyraReasoningEngine). ml/reasoning/v2.py, ml/evaluation/coding_eval.py and
# agent/core/orchestrator.py import these from this module.
# ---------------------------------------------------------------------------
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
