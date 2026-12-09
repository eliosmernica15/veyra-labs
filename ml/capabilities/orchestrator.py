"""Top-tier assistant orchestrator — wires safety, memory, skills, reasoning, tools."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ml.capabilities.artifacts import parse_artifacts
from ml.capabilities.calibration import calibrate
from ml.capabilities.chain_of_verification import ChainOfVerification
from ml.capabilities.constitutional import heuristic_check
from ml.capabilities.context_manager import chunk, pack_context
from ml.capabilities.deliberative_alignment import DeliberativeAligner
from ml.capabilities.ensemble import StrategyEnsemble
from ml.capabilities.entropy_control import plan_sampling
from ml.capabilities.graph_of_thoughts import GraphOfThoughts
from ml.capabilities.least_to_most import LeastToMost
from ml.capabilities.memory import LongTermMemory
from ml.capabilities.meta_prompting import MetaPrompter
from ml.capabilities.model_router import ModelRouter, estimate_difficulty
from ml.capabilities.multi_agent import MultiAgentDebate
from ml.capabilities.provenance import ProvenanceLog
from ml.capabilities.reflexion import ReflexionLoop
from ml.capabilities.safety import classify
from ml.capabilities.skills import SkillRuntime
from ml.capabilities.thinking_budget import plan_thinking
from ml.capabilities.tree_of_thoughts import TreeOfThoughts
from ml.capabilities.prompt_cache import PromptCache
from ml.inference.tool_calling import parse_tool_calls
from ml.capabilities.computer_use import parse_computer_actions
from ml.capabilities.code_interpreter import parse_code_cells, static_safety_scan
from ml.capabilities.web_search import parse_search_requests


GenerateFn = Callable[[str], str]


@dataclass
class OrchestratorResult:
    answer: str
    allowed: bool
    strategy: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    computer_actions: list[dict[str, Any]] = field(default_factory=list)
    code_cells: list[str] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    artifacts: list[dict[str, str]] = field(default_factory=list)
    memory_used: list[str] = field(default_factory=list)
    skills_used: list[str] = field(default_factory=list)
    safety: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


class TopTierOrchestrator:
    def __init__(
        self,
        generate_fn: GenerateFn,
        *,
        memory: LongTermMemory | None = None,
        skills: SkillRuntime | None = None,
        cache: PromptCache | None = None,
        enable_debate_on_hard: bool = True,
        enable_ultra: bool = True,
        provenance: ProvenanceLog | None = None,
        strategy_override: str | None = None,
    ):
        self.generate_fn = generate_fn
        self.memory = memory or LongTermMemory()
        self.skills = skills or SkillRuntime()
        self.cache = cache or PromptCache()
        self.enable_debate_on_hard = enable_debate_on_hard
        self.enable_ultra = enable_ultra
        self.provenance = provenance or ProvenanceLog()
        self.strategy_override = strategy_override

    def respond(self, user_message: str, *, system: str = "") -> OrchestratorResult:
        self.provenance.record("user_message", text=user_message[:500])
        safety = classify(user_message)
        if not safety.allowed:
            self.provenance.record("safety_block", category=safety.category)
            return OrchestratorResult(
                answer=safety.rewrite or "I can't help with that request.",
                allowed=False,
                strategy="safety_block",
                safety={"category": safety.category, "rationale": safety.rationale},
                meta={"provenance_hash": self.provenance.events[-1].event_hash if self.provenance.events else ""},
            )

        plan = plan_thinking(user_message)
        difficulty = estimate_difficulty(user_message)
        sampling = plan_sampling(difficulty=difficulty)
        memories = self.memory.recall(user_message, top_k=4)
        memory_block = self.memory.context_block(user_message, top_k=4)
        matched_skills = self.skills.match(user_message, top_k=2)
        skill_block = "\n\n".join(skill.system_fragment() for skill in matched_skills)

        meta_system = system
        if self.enable_ultra and plan.difficulty == "hard" and not system:
            designed = MetaPrompter(self.generate_fn).design(user_message)
            meta_system = designed.system_prompt

        packed = pack_context([
            chunk("system", meta_system or "You are Veyra, a careful research assistant."),
            chunk("system", skill_block) if skill_block else chunk("system", ""),
            chunk("memory", memory_block) if memory_block else chunk("memory", ""),
            chunk("user", f"Instruction: {user_message}\nResponse:"),
        ])

        cache_key = self.cache.make_key(plan.strategy, packed, sampling.reason)
        cached = self.cache.get(cache_key)
        ultra_meta: dict[str, Any] = {"sampling": sampling.__dict__, "difficulty": difficulty}
        strategy = self.strategy_override or ""

        if isinstance(cached, str):
            raw = cached
            strategy = f"{plan.strategy}+cache"
        elif strategy == "tot" or (not self.strategy_override and self.enable_ultra and difficulty >= 0.85):
            tot = TreeOfThoughts(self.generate_fn, beam_width=2, branches=2, max_depth=2)
            tot_result = tot.search(user_message)
            raw = tot_result.best_path[-1] if tot_result.best_path else self.generate_fn(packed)
            strategy = "tree_of_thoughts"
            ultra_meta["tot"] = tot_result.meta
        elif strategy == "cove":
            cove = ChainOfVerification(self.generate_fn, max_questions=2)
            cove_result = cove.run(user_message)
            raw = cove_result.revised
            strategy = "chain_of_verification"
            ultra_meta["cove"] = {"confidence": cove_result.confidence, **cove_result.meta}
        elif strategy == "reflexion":
            ref = ReflexionLoop(self.generate_fn, max_trials=2)
            ref_result = ref.run(user_message)
            raw = ref_result.best
            strategy = "reflexion"
            ultra_meta["reflexion"] = ref_result.meta
        elif strategy == "got":
            got = GraphOfThoughts(self.generate_fn, branches=2)
            got_result = got.run(user_message)
            raw = got_result.final
            strategy = "graph_of_thoughts"
            ultra_meta["got"] = got_result.meta
        elif strategy == "ltm":
            ltm = LeastToMost(self.generate_fn)
            ltm_result = ltm.run(user_message)
            raw = ltm_result.final
            strategy = "least_to_most"
            ultra_meta["ltm"] = ltm_result.meta
        elif strategy == "ensemble":
            ens = StrategyEnsemble(self.generate_fn)
            ens_result = ens.run(user_message)
            raw = ens_result.answer
            strategy = ens_result.strategy
            ultra_meta["ensemble"] = ens_result.meta
        elif strategy == "router":
            router = ModelRouter(draft_fn=self.generate_fn)
            routed = router.route(packed)
            raw = routed.answer
            strategy = f"router:{routed.decision.tier}"
            ultra_meta["router"] = {"tier": routed.decision.tier, "confidence": routed.decision.confidence}
        elif strategy == "deliberative":
            aligner = DeliberativeAligner(
                self.generate_fn,
                safety_block_fn=lambda m: not classify(m).allowed,
            )
            delib = aligner.respond(user_message)
            if not delib.allowed:
                return OrchestratorResult(
                    answer=delib.answer,
                    allowed=False,
                    strategy="deliberative_refuse",
                    safety={"category": "deliberative", "rationale": delib.policy_reasoning[:240]},
                    meta={"ultra": ultra_meta},
                )
            raw = delib.answer
            strategy = "deliberative_alignment"
            ultra_meta["deliberative"] = {"principles": delib.principles_applied}
        elif plan.strategy == "react" or plan.difficulty == "tool":
            raw = self.generate_fn(packed)
            strategy = "tool_aware"
        elif plan.difficulty == "hard" and self.enable_debate_on_hard and not self.strategy_override:
            # hard path: debate then optional CoVe polish
            debate = MultiAgentDebate(self.generate_fn, rounds=1)
            result = debate.run(user_message)
            raw = result.final_answer
            strategy = "multi_agent_debate"
            if self.enable_ultra:
                cove = ChainOfVerification(self.generate_fn, max_questions=2)
                cove_result = cove.run(user_message if len(user_message) < 400 else raw[:400])
                if cove_result.confidence >= 0.5:
                    raw = cove_result.revised
                    strategy = "debate+cove"
                    ultra_meta["cove"] = {"confidence": cove_result.confidence}
        else:
            samples = [self.generate_fn(packed) for _ in range(plan.sample_count)]
            cal = calibrate(samples)
            ultra_meta["calibration"] = {
                "calibrated": cal.calibrated,
                "agreement": cal.agreement,
                "abstain": cal.abstain,
            }
            if cal.abstain and self.enable_ultra:
                ref = ReflexionLoop(self.generate_fn, max_trials=2)
                raw = ref.run(user_message).best
                strategy = "reflexion_on_abstain"
            else:
                raw = samples[-1]
                strategy = f"cot_x{plan.sample_count}"
            self.cache.set(cache_key, raw)

        constitutional = heuristic_check(raw)
        answer = raw if constitutional.passed else constitutional.revised_prompt

        tools = parse_tool_calls(raw)
        computer = parse_computer_actions(raw)
        cells = parse_code_cells(raw)
        unsafe_code = []
        for cell in cells:
            unsafe_code.extend(static_safety_scan(cell.code))
        searches = parse_search_requests(raw)
        artifacts = parse_artifacts(raw)

        self.memory.add(
            f"User asked: {user_message[:180]} | Answered via {strategy}",
            kind="episodic",
            importance=0.55 if plan.difficulty != "easy" else 0.35,
            tags=["dialog", plan.difficulty],
        )
        self.provenance.record("response", strategy=strategy, answer_preview=answer[:240])

        return OrchestratorResult(
            answer=answer,
            allowed=True,
            strategy=strategy,
            tool_calls=[{"name": t.name, "arguments": t.arguments} for t in tools],
            computer_actions=[{"action": a.action, "args": a.args} for a in computer],
            code_cells=[c.code for c in cells],
            search_queries=[s.query for s in searches],
            artifacts=[{"type": a.artifact_type, "title": a.title, "content": a.content} for a in artifacts],
            memory_used=[m.content for m in memories],
            skills_used=[s.skill_id for s in matched_skills],
            safety={"category": "ok", "constitutional_pass": constitutional.passed},
            meta={
                "thinking_plan": {
                    "difficulty": plan.difficulty,
                    "samples": plan.sample_count,
                    "max_new_tokens": plan.max_new_tokens,
                    "strategy": plan.strategy,
                },
                "code_safety_issues": unsafe_code,
                "cache": self.cache.stats(),
                "ultra": ultra_meta,
                "provenance_hash": self.provenance.events[-1].event_hash if self.provenance.events else "",
                "autonomous_execution": False,
            },
        )
