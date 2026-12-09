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
    ("science", re.compile(r"\b(convert\s+[-+\d.]|gcd\b|prime factors?\b|hypotenuse\b|(?:sin|cos|tan)\s*\(?\s*[-+\d.]+\s*(?:°|degrees?)|\d\s*x\s*[+\-]\s*\d\s*(?:<=|>=|<|>))", re.I)),
    ("mathematics", re.compile(r"(what is [\d\s\+\-\*/×÷\^%\(\)]+|calculate|compute|solve|derivative|differentiate|integral|integrate|\b(?:sin|cos|tan)\s*\(|probability|percentage|percent of|equation)", re.I)),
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
                 lazy_unload_others: bool = True, registry: Optional[Any] = None,
                 hardware: Optional[Dict[str, Any]] = None):
        self.native_backend = native_backend  # callable(prompt)->str or object with generate_text
        self.foundation_backends = foundation_backends or {}
        self.lazy_unload_others = lazy_unload_others
        self.registry = registry
        self.hardware = hardware
        self._foundation_diagnostics: Dict[str, str] = {}
        self._loaded_foundation: Optional[str] = None
        self.route_log: List[Dict[str, Any]] = []

    # -- planning -----------------------------------------------------------
    def plan(self, text: str, *, context_tokens: int = 0) -> RoutePlan:
        if isinstance(context_tokens, bool) or not isinstance(context_tokens, int) or context_tokens < 0:
            raise ValueError("context_tokens must be a non-negative integer")
        intent = classify_intent(text)
        if intent == "science":
            return RoutePlan(intent="science", primary="veyra-science-tool",
                             provenance="tool_computed (bounded science engine)",
                             reason="supported science, units or inequality operation detected; numerical results are not formal proofs")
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
            fid = self._local_foundation("coding", required_context_tokens=context_tokens)
            if fid:
                return RoutePlan(intent="coding", primary=f"foundation:{fid}",
                                 provenance=f"third-party foundation ({fid})",
                                 reason="loaded coding backend met rights, hardware, pinned-artifact and held-out evaluation gates; generated code is unverified",
                                 fallbacks=["veyra-native"],
                                 diagnostics={"foundation_exclusions": self._foundation_diagnostics})
            return RoutePlan(
                intent="coding", primary="veyra-code-tool",
                provenance="tool-assisted (controlled code execution/analysis)",
                reason="no approved coding model is loaded; structured code execution requires a separate request",
                fallbacks=["veyra-native"], diagnostics={"foundation_exclusions": self._foundation_diagnostics})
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
        fid = self._local_foundation("general", required_context_tokens=context_tokens)
        if fid:
            return RoutePlan(intent="general", primary=f"foundation:{fid}",
                             provenance=f"third-party foundation ({fid})",
                             reason="loaded backend met rights, hardware, pinned-artifact and held-out evaluation gates",
                             fallbacks=["veyra-native"], diagnostics={"foundation_exclusions": self._foundation_diagnostics})
        return RoutePlan(intent="general", primary="veyra-native",
                         provenance="veyra-native (own trained weights)",
                         reason="no foundation met measured eligibility gates; native Veyra model is the honest default",
                         fallbacks=["veyra-math-tool(if arithmetic)", "veyra-retrieval(if research)"],
                         diagnostics={"foundation_exclusions": self._foundation_diagnostics})

    def _local_foundation(self, intent: str = "general", *, required_context_tokens: int = 0) -> Optional[str]:
        from ml.model_router.selection import select_measured_backend
        records = self.registry.list_models() if self.registry is not None else []
        selected, self._foundation_diagnostics = select_measured_backend(
            intent, records, self.foundation_backends, self.hardware, required_context_tokens=required_context_tokens)
        return selected

    def load_foundation(self, model_id: str) -> Any:
        """Load a pre-downloaded, reviewed snapshot; never downloads or approves."""
        from ml.model_router.selection import artifact_manifest_sha256, hardware_fingerprint
        backend = self.foundation_backends.get(model_id)
        if backend is None:
            raise KeyError(f"no foundation backend registered for {model_id}")
        record = self.registry.get(model_id) if self.registry is not None else None
        evidence = record.evaluation_results if record is not None else {}
        if (record is None or record.status not in {"downloaded", "loaded", "validated", "deployed"} or
            not isinstance(evidence, dict) or evidence.get("rights_reviewed") is not True or
            evidence.get("hardware_approved") is not True or self.hardware is None or
            evidence.get("hardware_fingerprint") != hardware_fingerprint(self.hardware)):
            raise PermissionError("foundation load requires recorded rights and current-hardware approval")
        if (not re.fullmatch(r"[0-9a-fA-F]{40}", record.revision or "") or
            not re.fullmatch(r"[0-9a-fA-F]{64}", record.sha256 or "") or
            getattr(backend, "revision", None) != record.revision or
            getattr(backend, "source_model_id", None) != model_id):
            raise PermissionError("pinned model identity, revision and weight SHA-256 are required")
        inspect_artifacts = getattr(backend, "inspect_artifacts", None)
        if not callable(inspect_artifacts):
            raise PermissionError("backend cannot preflight artifact hashes")
        manifest = inspect_artifacts()
        try:
            manifest_digest = artifact_manifest_sha256(manifest)
        except ValueError as exc:
            raise PermissionError("invalid artifact manifest; load refused") from exc
        if (not any(name.endswith(".safetensors") and digest.lower() == record.sha256.lower()
                    for name, digest in manifest.items()) or
            evidence.get("artifact_manifest_sha256") != manifest_digest):
            raise PermissionError("complete artifact manifest differs from approval; load refused")
        if self.lazy_unload_others and self._loaded_foundation and self._loaded_foundation != model_id:
            other = self.foundation_backends[self._loaded_foundation]
            if hasattr(other, "unload"):
                other.unload()
        backend.load()
        hashes = getattr(backend, "artifact_hashes", {})
        try:
            loaded_manifest_digest = artifact_manifest_sha256(hashes)
        except ValueError:
            loaded_manifest_digest = None
        if loaded_manifest_digest != manifest_digest:
            if hasattr(backend, "unload"):
                backend.unload()
            raise PermissionError("loaded artifact hash does not match the approved registry record")
        self._loaded_foundation = model_id
        return backend

    # -- execution ------------------------------------------------------------
    def answer(self, text: str, *, retrieval_engine: Any = None, memory_store: Any = None,
               memory_owner: str = "default") -> Dict[str, Any]:
        """Execute the selected path, never attributing a fallback to a tool.

        No prompt alone authorizes code execution, image/audio inspection or an
        unspecified 3D primitive. Call the corresponding structured endpoint.
        """
        start = time.time()
        plan = self.plan(text)
        route = plan.to_dict()
        route["planned_primary"] = plan.primary
        route["executed_primary"] = None
        answer: Dict[str, Any] = {"route": route, "query": text}

        def native_fallback(reason: str) -> None:
            if self.native_backend is None:
                answer["answer"] = "No generation backend is loaded in this deployment."
                answer["result"] = {"status": "no_backend_loaded", "reason": reason}
                route["provenance"] = "none"
                return
            result = self.native_backend(text) if callable(self.native_backend) else self.native_backend.generate_text(prompt=text)
            answer["result"] = result if isinstance(result, dict) else {"output": str(result)}
            answer["answer"] = answer["result"].get("output", "")
            route["primary"] = route["executed_primary"] = "veyra-native"
            route["provenance"] = answer["result"].get("provenance", "veyra-native (model-generated, unverified)")
            if plan.primary != "veyra-native":
                route["fallback_reason"] = reason

        def unavailable(message: str, status: str = "needs_input") -> None:
            answer["answer"] = message
            answer["result"] = {"status": status, "verified": False, "provenance": "none"}
            route["provenance"] = "none"

        try:
            if plan.primary == "veyra-science-tool":
                from ml.tools.science_engine import ScienceEngine
                result = ScienceEngine().solve(text)
                answer.update(result=result, answer=result.get("answer", ""))
                route["executed_primary"] = plan.primary
                route["provenance"] = result.get("provenance", "none")
            elif plan.primary == "veyra-math-tool":
                result = MathEngine().solve(text)
                answer.update(result=result, answer=result.get("answer", ""))
                route["executed_primary"] = plan.primary
                route["provenance"] = result.get("provenance", "none") if result.get("status") == "success" else "none"
            elif plan.primary == "veyra-spatial-tool":
                primitive = next((name for name in ("cube", "sphere", "cylinder", "torus")
                                  if re.search(r"\b" + name + r"\b", text, re.I)), None)
                if primitive is None:
                    unavailable("Specify a supported primitive (cube, sphere, cylinder or torus); no mesh was generated.")
                else:
                    from ml.spatial3d.engine import cube_mesh, sphere_mesh, cylinder_mesh, torus_mesh
                    from ml.spatial3d.geometry_ops import validate_mesh
                    mesh = {"cube": cube_mesh, "sphere": sphere_mesh, "cylinder": cylinder_mesh, "torus": torus_mesh}[primitive]()
                    report = validate_mesh(mesh)
                    answer["result"] = {"status": "success", "primitive": primitive, "validation": report,
                                        "geometry": {"vertices": [v.to_list() for v in mesh.vertices],
                                                     "triangles": mesh.triangulated_faces()}}
                    answer["answer"] = f"Generated a procedural {primitive} mesh ({report['triangles']} triangles)."
                    route["executed_primary"] = plan.primary
                    route["provenance"] = "tool-assisted (procedural geometry; basic checks only)"
            elif plan.primary == "veyra-code-tool":
                if self.native_backend is not None:
                    native_fallback("prompt contained no separately supplied code or tests; generated text is unverified")
                else:
                    unavailable("Provide code and optional tests to /api/code/run; no code was executed.")
            elif plan.primary == "veyra-vision-inspector":
                unavailable("Provide image bytes to /api/multimodal/image; no image was inspected.")
            elif plan.primary == "veyra-audio-inspector":
                unavailable("Provide audio bytes to /api/multimodal/audio; no audio was inspected or transcribed.")
            elif plan.primary == "veyra-retrieval":
                if retrieval_engine is None:
                    unavailable("No retrieval engine is attached; no evidence was searched.", "unavailable")
                else:
                    from ml.retrieval.engine import detect_contradictions
                    hits = retrieval_engine.search(text, limit=5)
                    answer["result"] = {"status": "success" if hits else "empty", "hits": hits,
                                        "contradictions": detect_contradictions(hits)}
                    answer["answer"] = f"Found {len(hits)} source(s). Top source: {hits[0]['attribution']}" if hits else "No retrieved evidence found."
                    route["executed_primary"] = plan.primary
                    route["provenance"] = "retrieved-evidence (attributed, not fact-checked)" if hits else "none (no evidence found)"
            elif plan.primary == "veyra-memory":
                if memory_store is None:
                    unavailable("No memory store is attached; no memory was searched.", "unavailable")
                else:
                    hits = memory_store.search(text, scope="user", owner_id=memory_owner)
                    answer["result"] = {"status": "success" if hits else "empty", "hits": hits}
                    answer["answer"] = hits[0]["record"]["content"] if hits else "No matching memory."
                    route["executed_primary"] = plan.primary
                    route["provenance"] = "persistent-memory (user scope; caller-supplied owner is not tenant authorization)" if hits else "none (no memory found)"
            elif plan.primary.startswith("foundation:"):
                backend = self.foundation_backends[plan.primary.split(":", 1)[1]]
                try:
                    result = backend.generate(text)
                except Exception as exc:
                    native_fallback(f"foundation generation failed: {type(exc).__name__}")
                else:
                    answer.update(result=result, answer=result.get("output", ""))
                    route["executed_primary"] = plan.primary
                    route["provenance"] = result.get("provenance", "third_party_foundation")
            elif plan.primary == "veyra-native":
                native_fallback("no eligible foundation backend")
            else:
                unavailable("The selected route is not implemented.", "unavailable")
        except Exception as exc:
            answer["error"] = f"{type(exc).__name__}: {exc}"
            answer["answer"] = ""
            answer["result"] = {"status": "error", "error": str(exc), "verified": False, "provenance": "none"}
            route["provenance"] = "none"
        answer["duration_seconds"] = time.time() - start
        self.route_log.append({"ts": time.time(), "intent": plan.intent, "planned_primary": plan.primary,
                               "executed_primary": route["executed_primary"]})
        return answer
