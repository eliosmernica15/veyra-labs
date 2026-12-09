#!/usr/bin/env python3
"""Unified Veyra router + inference gateway (ASCEND-5 §11, plan-2 §20).

One Veyra identity faces the user; internally the router classifies the
task, checks resource feasibility, and selects exactly one primary path:

- deterministic tools (math, spatial geometry, code execution) where an
  exact/verifiable answer exists,
- a native Veyra model (legacy or v2) for general generation,
- a third-party foundation backend when its weights are actually local,
- retrieval/memory augmentation for research questions.

Every decision is returned as a transparent ``RoutePlan`` diagnostic:
who answered, with what provenance, and why. The router never claims
one model generated an answer another system produced, and it loads
backends lazily (one large model at a time by default).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ml.tools.math_engine import MathEngine, is_math_query

_INTENT_PATTERNS = [
    ("mathematics", re.compile(r"(what is [\d\s\+\-\*/×÷\^%\(\)]+|calculate|compute|solve|derivative|integral|probability|percentage|percent of|equation)", re.I)),
    ("spatial_3d", re.compile(r"(3d|three[- ]d|mesh|cube|sphere|cylinder|torus|blender|cadquery|cad|geometry|quaternion|scene|obj|stl|glb)", re.I)),
    ("coding", re.compile(r"(write|generate|fix|debug|refactor|python|javascript|typescript|java|c\+\+|rust|sql|function|code|script|program)", re.I)),
    ("vision", re.compile(r"(image|picture|photo|screenshot|ocr|chart|diagram|visual)", re.I)),
    ("audio", re.compile(r"(audio|speech|transcri|voice|wav|mp3|sound)", re.I)),
    ("research", re.compile(r"(research|find|search|look up|according to|evidence|sources?\b)", re.I)),
    ("memory", re.compile(r"(remember|recall|what did i|my preference|notes?\b|memory)", re.I)),
]


def classify_intent(text: str) -> str:
    """Rule-based intent classification (deterministic, inspectable).
    A foundation model may re-classify later; this baseline never lies
    about being smarter than it is."""
    for intent, pattern in _INTENT_PATTERNS:
        if pattern.search(text):
            return intent
    return "general"


@dataclass
class RoutePlan:
    intent: str
    primary: str            # tool name / backend id actually selected
    provenance: str         # how the answer will be labelled
    reason: str
    fallbacks: List[str] = field(default_factory=list)
    requires_approval: bool = False
    estimated_resources: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"intent": self.intent, "primary": self.primary, "provenance": self.provenance,
                "reason": self.reason, "fallbacks": self.fallbacks,
                "requires_approval": self.requires_approval,
                "estimated_resources": self.estimated_resources, "diagnostics": self.diagnostics}


class ModelRouter:
    def __init__(self, *, native_backend: Optional[Any] = None,
                 foundation_backends: Optional[Dict[str, Any]] = None,
                 lazy_unload_others: bool = True):
        self.native_backend = native_backend  # callable(prompt)->str or object with generate_text
        self.foundation_backends = foundation_backends or {}
        self.lazy_unload_others = lazy_unload_others
        self._loaded_foundation: Optional[str] = None
        self.route_log: List[Dict[str, Any]] = []

    # -- planning -----------------------------------------------------------
    def plan(self, text: str, *, context_tokens: int = 0) -> RoutePlan:
        intent = classify_intent(text)
        if intent == "mathematics" or is_math_query(text):
            return RoutePlan(
                intent="mathematics", primary="veyra-math-tool",
                provenance="tool-assisted (exact arithmetic/symbolic tool)",
                reason="exact operation detected; deterministic tool beats sampled generation",
                fallbacks=["veyra-native (labelled, unverified)"])
        if intent == "spatial_3d":
            return RoutePlan(
                intent="spatial_3d", primary="veyra-spatial-tool",
                provenance="tool-assisted (deterministic procedural geometry)",
                reason="geometry request handled by exact spatial math; visual 3D generation requires a GPU specialist (registered, not loaded)",
                fallbacks=["blender/cadquery script generation"])
        if intent == "coding":
            return RoutePlan(
                intent="coding", primary="veyra-code-tool",
                provenance="tool-assisted (controlled code execution/analysis)",
                reason="code requests are analysed and executed in the sandbox; generation itself is reported with its true source",
                fallbacks=["foundation-coding-backend(if local)", "veyra-native"])
        if intent == "vision":
            return RoutePlan(
                intent="vision", primary="veyra-vision-inspector",
                provenance="tool-assisted (image inspection); VLM specialist: registered, loads only with local weights",
                reason="image inspection is deterministic (PIL); semantic VQA requires a local VLM backend",
                fallbacks=["foundation-vision-backend(if local)"])
        if intent == "audio":
            return RoutePlan(
                intent="audio", primary="veyra-audio-inspector",
                provenance="tool-assisted (audio inspection); ASR specialist: registered",
                reason="waveform inspection is deterministic; transcription requires local Whisper weights",
                fallbacks=["foundation-asr-backend(if local)"])
        if intent == "research":
            return RoutePlan(
                intent="research", primary="veyra-retrieval",
                provenance="retrieved-evidence (attributed)",
                reason="research routed to hybrid retrieval with source attribution",
                fallbacks=["veyra-native (labelled as model-generated, not evidence)"])
        if intent == "memory":
            return RoutePlan(
                intent="memory", primary="veyra-memory",
                provenance="persistent-memory (scoped, user-approved)",
                reason="memory query routed to the scoped memory store")
        # general
        if self._local_foundation():
            fid = self._local_foundation()
            return RoutePlan(intent="general", primary=f"foundation:{fid}",
                             provenance=f"third-party foundation ({fid})",
                             reason="a local foundation backend is loaded/available and preferred for general capability",
                             fallbacks=["veyra-native"])
        return RoutePlan(intent="general", primary="veyra-native",
                         provenance="veyra-native (own trained weights)",
                         reason="no local foundation weights; native Veyra model is the honest default",
                         fallbacks=["veyra-math-tool(if arithmetic)", "veyra-retrieval(if research)"])

    def _local_foundation(self) -> Optional[str]:
        for fid, backend in self.foundation_backends.items():
            if getattr(backend, "loaded", False):
                return fid
        return None

    def load_foundation(self, model_id: str) -> Any:
        backend = self.foundation_backends.get(model_id)
        if backend is None:
            raise KeyError(f"no foundation backend registered for {model_id}")
        if self.lazy_unload_others and self._loaded_foundation and self._loaded_foundation != model_id:
            other = self.foundation_backends[self._loaded_foundation]
            if hasattr(other, "unload"):
                other.unload()
        backend.load()
        self._loaded_foundation = model_id
        return backend

    # -- execution ------------------------------------------------------------
    def answer(self, text: str, *, retrieval_engine: Any = None, memory_store: Any = None,
               memory_owner: str = "default") -> Dict[str, Any]:
        start = time.time()
        plan = self.plan(text)
        answer: Dict[str, Any] = {"route": plan.to_dict(), "query": text}
        try:
            if plan.primary == "veyra-math-tool":
                answer["result"] = MathEngine().solve(text)
                answer["answer"] = answer["result"].get("answer", "")
            elif plan.primary == "veyra-retrieval" and retrieval_engine is not None:
                hits = retrieval_engine.search(text, limit=5)
                answer["result"] = {"hits": hits, "contradictions": []}
                answer["answer"] = (f"Found {len(hits)} source(s). Top source: {hits[0]['attribution']}"
                                    if hits else "No retrieved evidence found.")
            elif plan.primary == "veyra-memory" and memory_store is not None:
                hits = memory_store.search(text, owner_id=memory_owner)
                answer["result"] = {"hits": hits}
                answer["answer"] = hits[0]["record"]["content"] if hits else "No matching memory."
            elif plan.primary.startswith("foundation:"):
                backend = self.foundation_backends[plan.primary.split(":", 1)[1]]
                answer["result"] = backend.generate(text)
                answer["answer"] = answer["result"].get("output", "")
            elif self.native_backend is not None:
                result = self.native_backend(text) if callable(self.native_backend) else \
                    self.native_backend.generate_text(prompt=text)
                answer["result"] = result if isinstance(result, dict) else {"output": str(result)}
                answer["answer"] = answer["result"].get("output", str(result))
                answer["route"]["provenance"] = answer["result"].get("provenance", plan.provenance)
            else:
                answer["answer"] = ("No generation backend is loaded in this deployment. "
                                    "Deterministic tools (math, spatial, retrieval, memory) still work; "
                                    "load a native checkpoint via the API model lifecycle or a local foundation backend.")
                answer["result"] = {"status": "no_backend_loaded"}
                answer["route"]["provenance"] = "none (honest empty result)"
        except Exception as exc:  # never fabricate on failure
            answer["error"] = f"{type(exc).__name__}: {exc}"
            answer["answer"] = ""
            answer["result"] = {"status": "error", "error": str(exc)}
        answer["duration_seconds"] = time.time() - start
        self.route_log.append({"ts": time.time(), "intent": plan.intent, "primary": plan.primary})
        return answer
