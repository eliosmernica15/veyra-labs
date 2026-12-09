"""Advanced reasoning engine: CoT × self-consistency × critique × verifier × ReAct."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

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
