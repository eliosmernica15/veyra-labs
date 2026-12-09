"""ReAct-style planner: Thought → Action → Observation cycles.

Actions are proposed as structured tool calls. Execution is never automatic —
callers must supply observations (or run approved tools themselves).
AGENT_AUTONOMOUS_EXECUTION remains False at the agent layer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from ml.inference.tool_calling import ToolCall, parse_tool_calls, format_tool_result

THOUGHT_RE = re.compile(r"Thought\s*:\s*(.+?)(?=\n(?:Action|Observation|Answer)\s*:|\Z)", re.I | re.S)
ACTION_RE = re.compile(r"Action\s*:\s*(.+?)(?=\n(?:Thought|Observation|Answer)\s*:|\Z)", re.I | re.S)
ANSWER_RE = re.compile(r"Answer\s*:\s*(.+)\Z", re.I | re.S)


@dataclass
class ReActStep:
    thought: str = ""
    action_text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    observation: str = ""
    answer: str = ""
    raw: str = ""


@dataclass
class ReActTrace:
    steps: list[ReActStep] = field(default_factory=list)
    final_answer: str = ""
    completed: bool = False


def build_react_prompt(question: str, history: str = "") -> str:
    preamble = (
        "Use ReAct. For each step write:\n"
        "Thought: <reasoning>\n"
        "Action: <<<TOOL>>>{\"name\":\"...\",\"arguments\":{...}}<<<END_TOOL>>>\n"
        "After observations are provided, continue. When done write:\n"
        "Answer: <final answer>\n"
    )
    body = f"Question: {question}\n"
    if history.strip():
        body += history.strip() + "\n"
    return f"Instruction: {preamble}\n{body}Response:"


def parse_react_output(text: str) -> ReActStep:
    thought = THOUGHT_RE.search(text)
    action = ACTION_RE.search(text)
    answer = ANSWER_RE.search(text)
    action_text = action.group(1).strip() if action else ""
    tool_calls = parse_tool_calls(action_text) if action_text else parse_tool_calls(text)
    return ReActStep(
        thought=thought.group(1).strip() if thought else "",
        action_text=action_text,
        tool_calls=tool_calls,
        answer=answer.group(1).strip() if answer else "",
        raw=text.strip(),
    )


class ReActPlanner:
    """Multi-step ReAct controller with optional observation callback."""

    def __init__(
        self,
        *,
        max_steps: int = 6,
        observation_fn: Callable[[ToolCall], str] | None = None,
    ):
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.max_steps = max_steps
        # observation_fn may return mock/approved results; never implies autonomy
        self.observation_fn = observation_fn

    def append_observation(self, history: str, step: ReActStep, observation: str) -> str:
        step.observation = observation
        block = (
            f"Thought: {step.thought}\n"
            f"Action: {step.action_text or '(none)'}\n"
            f"Observation: {observation}\n"
        )
        return (history + "\n" + block).strip()

    def run_turn(self, model_text: str, *, history: str = "") -> tuple[ReActStep, str, bool]:
        """Parse one model turn. Returns (step, updated_history, done)."""
        step = parse_react_output(model_text)
        if step.answer:
            history = (history + f"\nAnswer: {step.answer}\n").strip()
            return step, history, True
        if step.tool_calls and self.observation_fn is not None:
            observations = []
            for call in step.tool_calls:
                result = self.observation_fn(call)
                observations.append(format_tool_result(call.name, result))
            history = self.append_observation(history, step, "\n".join(observations))
            return step, history, False
        # No tools / no observer: pause for external observation
        history = self.append_observation(
            history,
            step,
            step.observation or "[awaiting approved observation]",
        )
        return step, history, False

    def plan(
        self,
        question: str,
        generate_fn: Callable[[str], str],
    ) -> ReActTrace:
        """Run up to max_steps using generate_fn(prompt)->text.

        generate_fn is injected so this stays model-agnostic and testable.
        """
        trace = ReActTrace()
        history = ""
        for _ in range(self.max_steps):
            prompt = build_react_prompt(question, history=history)
            text = generate_fn(prompt)
            step, history, done = self.run_turn(text, history=history)
            trace.steps.append(step)
            if done:
                trace.final_answer = step.answer
                trace.completed = True
                break
            if step.tool_calls and self.observation_fn is None:
                # Cannot continue without observations
                break
        if not trace.final_answer and trace.steps:
            # Best-effort: last thought or raw text
            last = trace.steps[-1]
            trace.final_answer = last.answer or last.thought or last.raw
        return trace
