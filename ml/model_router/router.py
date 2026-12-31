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

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from ml.model_router.selection import (
    BENCHMARKS,
    MIN_SAMPLES,
    MIN_SCORES,
    artifact_manifest_sha256,
    backend_manifest,
    hardware_fingerprint,
    verify_backend_identity,
)
from ml.tools.math_engine import MathEngine, is_math_query

_INTENT_PATTERNS = [
    ("science", re.compile(r"\b(convert\s+[-+\d.]|gcd\b|prime factors?\b|hypotenuse\b|(?:sin|cos|tan)\s*\(?\s*[-+\d.]+\s*(?:°|degrees?)|\d\s*x\s*[+\-]\s*\d\s*(?:<=|>=|<|>))", re.I)),
    ("mathematics", re.compile(r"(what is [\d\s\+\-\*/×÷\^%\(\)]+|calculate|compute|solve|derivative|differentiate|integral|integrate|\b(?:sin|cos|tan)\s*\(|probability|percentage|percent of|equation)", re.I)),
    ("spatial_3d", re.compile(
        r"(3d|three[- ]d|mesh|cube|sphere|cylinder|torus|cone|prism|blender|cadquery|cad|geometry|quaternion|scene|\bobj\b|\bstl\b|\bglb\b"
        r"|\b(?:generate|make|create|build|draw|render|show me)\b[^.?!]{0,40}\b(?:car|house|tree|rocket|chair|table|lamp)\b"
        r"|\b(?:car|house|tree|rocket|chair|table|lamp)\b[^.?!]{0,30}\b(?:model|mesh|3d)\b)",
        re.I)),
    ("coding", re.compile(r"(write|generate|fix|debug|refactor|python|javascript|typescript|java|c\+\+|rust|sql|function|code|script|program)", re.I)),
    ("vision", re.compile(r"(\bimages?\b|\bpictures?\b|\bphotos?\b|screenshot|\bocr\b|visual)", re.I)),
    ("audio", re.compile(r"(audio|speech|transcri|voice|wav|mp3|sound)", re.I)),
    ("memory", re.compile(r"(remember|recall|what did i|my preference|(?:my|your|saved)\s+notes?\b|memory\s+(?:store|search)|search\s+(?:my\s+|your\s+)?memory)", re.I)),
    ("research", re.compile(r"(research|find|search|look up|according to|evidence|sources?\b)", re.I)),
]


def classify_intent(text: str) -> str:
    """Rule-based intent classification (deterministic, inspectable).
    A foundation model may re-classify later; this baseline never lies
    about being smarter than it is."""
    for intent, pattern in _INTENT_PATTERNS:
        if pattern.search(text):
            return intent
    return "general"


# ---------------------------------------------------------------------------
# Soren routing policies (WP11)
# ---------------------------------------------------------------------------

INTENT_CATEGORIES = ("general", "coding", "math", "long_context", "tools", "vision", "retrieval")

# At or above this prompt size a request is routed by the long-context policy
# regardless of its topic; a backend that cannot hold the prompt is rejected.
LONG_CONTEXT_TOKENS = 32768

_INTENT_TO_CATEGORY = {
    "general": "general",
    "coding": "coding",
    "mathematics": "math",
    "science": "math",
    "spatial_3d": "tools",
    "audio": "tools",
    "vision": "vision",
    "research": "retrieval",
    "memory": "retrieval",
}

_TOOL_USE_PATTERN = re.compile(
    r"(tool[ _-]?call|function[ _-]?call|call the (?:tool|function)|use the (?:tool|api)|"
    r"run this command|shell command|tool_use)", re.I)


def classify_route_category(text: str, *, intent: Optional[str] = None,
                            context_tokens: int = 0) -> str:
    """Map free text onto one of ``INTENT_CATEGORIES``.

    Long context is a capacity policy, not a topic: it wins when the prompt is
    large. Existing ``classify_intent`` labels stay unchanged for callers that
    depend on them.
    """
    if context_tokens >= LONG_CONTEXT_TOKENS:
        return "long_context"
    intent = intent if intent is not None else classify_intent(text)
    category = _INTENT_TO_CATEGORY.get(intent, "general")
    if category == "general" and is_math_query(text):
        return "math"
    if category == "general" and _TOOL_USE_PATTERN.search(text):
        return "tools"
    return category


@dataclass(frozen=True)
class IntentPolicy:
    """Explicit routing policy for one intent category.

    ``backend_preference`` is the ordered list of registration origins that may
    serve the category. ``tool_fallback`` is the deterministic route used when
    no registered backend passes the gates; it is never presented as a model.
    """

    category: str
    description: str
    backend_preference: Tuple[str, ...] = ()
    min_context_tokens: int = 0
    required_capability: Optional[str] = None
    benchmark_intent: Optional[str] = None
    tool_fallback: Optional[str] = None


INTENT_POLICIES: Dict[str, IntentPolicy] = {
    "general": IntentPolicy(
        category="general",
        description="General chat prefers native Soren, then a validated specialist.",
        backend_preference=("native_soren", "routed_specialist"),
        required_capability="general", benchmark_intent="general",
        tool_fallback="veyra-native"),
    "coding": IntentPolicy(
        category="coding",
        description="Coding prefers a measured specialist, then native Soren.",
        backend_preference=("routed_specialist", "native_soren"),
        required_capability="coding", benchmark_intent="coding",
        tool_fallback="veyra-code-tool"),
    "math": IntentPolicy(
        category="math",
        description="Math prefers the deterministic engine over sampled generation.",
        benchmark_intent="mathematics", tool_fallback="veyra-math-tool"),
    "long_context": IntentPolicy(
        category="long_context",
        description="Long prompts require enough context capacity; native Soren first.",
        backend_preference=("native_soren", "routed_specialist"),
        min_context_tokens=LONG_CONTEXT_TOKENS, tool_fallback="veyra-native"),
    "tools": IntentPolicy(
        category="tools",
        description="Tool requests prefer tool-capable backends, then a deterministic tool.",
        backend_preference=("routed_specialist", "native_soren"),
        tool_fallback="veyra-spatial-tool"),
    "vision": IntentPolicy(
        category="vision",
        description="Vision requires a validated multimodal specialist; text-only backends are rejected.",
        backend_preference=("routed_specialist",),
        required_capability="vision", benchmark_intent="vision",
        tool_fallback="veyra-vision-inspector"),
    "retrieval": IntentPolicy(
        category="retrieval",
        description="Retrieval prefers attributed evidence search over generation.",
        backend_preference=("native_soren", "routed_specialist"),
        tool_fallback="veyra-retrieval"),
}

_REMOTE_CONSENT_REASON = "remote backend requires explicit privacy consent"

_MISSING_VALUES = frozenset({"", "unknown", "n/a", "na", "none", "null", "todo", "tbd",
                             "placeholder", "unpinned", "pending", "-"})


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in _MISSING_VALUES
    return False


@dataclass
class BackendRegistration:
    """A backend bound to a registry model ID, with routing metadata."""

    model_id: str
    backend: Any
    origin: str = "routed_specialist"   # routed_specialist | native_soren
    is_remote: bool = False


@dataclass(frozen=True)
class RejectedCandidate:
    model_id: str
    reason: str


@dataclass
class RouteDecision:
    """Explainable outcome of one routing decision.

    ``origin`` and ``provenance`` state who would answer. A routed specialist
    is never labelled as native Soren weights.
    """

    intent: str
    category: str
    policy: str
    selected_backend: Optional[str]
    origin: str                    # native_soren | routed_specialist | tool | retrieval | none
    provenance: str
    is_remote: bool
    privacy_consent_required: bool
    reasons: List[str] = field(default_factory=list)
    rejected: List[RejectedCandidate] = field(default_factory=list)
    benchmark_evidence: List[Dict[str, Any]] = field(default_factory=list)
    fallback_primary: Optional[str] = None
    requires_loading: bool = False
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def primary(self) -> Optional[str]:
        return self.selected_backend or self.fallback_primary

    def to_dict(self) -> Dict[str, Any]:
        return {"intent": self.intent, "category": self.category, "policy": self.policy,
                "selected_backend": self.selected_backend, "primary": self.primary,
                "origin": self.origin, "provenance": self.provenance,
                "is_remote": self.is_remote,
                "privacy_consent_required": self.privacy_consent_required,
                "reasons": list(self.reasons),
                "rejected": [{"model_id": r.model_id, "reason": r.reason} for r in self.rejected],
                "benchmark_evidence": list(self.benchmark_evidence),
                "fallback_primary": self.fallback_primary,
                "requires_loading": self.requires_loading,
                "diagnostics": dict(self.diagnostics)}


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
        self._registrations: Dict[str, BackendRegistration] = {}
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
        local_backends: Dict[str, Any] = {}
        remote_excluded: Dict[str, str] = {}
        for model_id, backend in self.foundation_backends.items():
            if self._is_remote_backend(backend):
                remote_excluded[model_id] = _REMOTE_CONSENT_REASON
            else:
                local_backends[model_id] = backend
        selected, diagnostics = select_measured_backend(
            intent, records, local_backends, self.hardware, required_context_tokens=required_context_tokens)
        diagnostics.update(remote_excluded)  # never silently select a remote backend here
        self._foundation_diagnostics = diagnostics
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

    # -- Soren routing decisions (WP11) ---------------------------------------
    def register_backend(self, model_id: str, backend: Any, *,
                         origin: str = "routed_specialist",
                         is_remote: Optional[bool] = None,
                         replace: bool = False) -> BackendRegistration:
        """Bind a backend to a registry model ID for ``route()``.

        Registration is bookkeeping only; every route re-checks the registry
        record, license evidence, hardware approval and artifact identity.
        """
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("model_id must be a non-empty string")
        if origin not in {"native_soren", "routed_specialist"}:
            raise ValueError("origin must be 'native_soren' or 'routed_specialist'")
        if model_id in self._registrations and not replace:
            raise ValueError(f"a backend is already registered for {model_id!r}")
        remote = self._is_remote_backend(backend) if is_remote is None else bool(is_remote)
        registration = BackendRegistration(model_id=model_id, backend=backend,
                                            origin=origin, is_remote=remote)
        self._registrations[model_id] = registration
        return registration

    def _candidate_registrations(self) -> Dict[str, BackendRegistration]:
        candidates: Dict[str, BackendRegistration] = {}
        for model_id, backend in self.foundation_backends.items():
            candidates[model_id] = BackendRegistration(
                model_id=model_id, backend=backend, origin="routed_specialist",
                is_remote=self._is_remote_backend(backend))
        candidates.update(self._registrations)
        return candidates

    def _backend_by_id(self, model_id: str) -> Any:
        registration = self._registrations.get(model_id)
        if registration is not None:
            return registration.backend
        return self.foundation_backends.get(model_id)

    @staticmethod
    def _is_remote_backend(backend: Any) -> bool:
        declared = getattr(backend, "is_remote", None)
        if isinstance(declared, bool):
            return declared
        metadata = getattr(backend, "metadata", None)
        return metadata is not None and getattr(metadata, "is_local", None) is False

    def route(self, text: str, *, context_tokens: int = 0, privacy_consent: bool = False,
              load: bool = False) -> RouteDecision:
        """Choose one backend under an explicit policy and explain the choice.

        A candidate is only usable when its registry record is validated or
        deployed, carries license evidence, is approved for the current
        hardware, and its artifact manifest, tokenizer and identity match the
        registry. Remote candidates additionally require ``privacy_consent``;
        without it they are refused (or a local candidate is used instead).
        """
        if isinstance(context_tokens, bool) or not isinstance(context_tokens, int) or context_tokens < 0:
            raise ValueError("context_tokens must be a non-negative integer")
        intent = classify_intent(text)
        category = classify_route_category(text, intent=intent, context_tokens=context_tokens)
        policy = INTENT_POLICIES[category]
        rejected: List[RejectedCandidate] = []
        eligible: List[Tuple[BackendRegistration, Dict[str, Any]]] = []
        consent_blocked: List[str] = []
        for registration in sorted(self._candidate_registrations().values(), key=lambda r: r.model_id):
            reason, evidence = self._evaluate_candidate(
                registration, policy, context_tokens=context_tokens,
                privacy_consent=privacy_consent)
            if reason is not None:
                rejected.append(RejectedCandidate(registration.model_id, reason))
                if reason == _REMOTE_CONSENT_REASON:
                    consent_blocked.append(registration.model_id)
                continue
            eligible.append((registration, evidence))
        selected, settings_conflict = self._select_candidate(eligible, policy)
        reasons: List[str] = [policy.description]
        if settings_conflict:
            reasons.append(settings_conflict)
        evidence_used: List[Dict[str, Any]] = []
        selected_registration: Optional[BackendRegistration] = None
        if selected is not None:
            selected_registration, selected_evidence = selected
            if selected_evidence:
                evidence_used.append(dict(selected_evidence))
                reasons.append(
                    f"selected {selected_registration.model_id}: benchmark "
                    f"{selected_evidence['benchmark']} scored {selected_evidence['score']:.3f} "
                    f"over {selected_evidence['sample_size']} samples")
            else:
                reasons.append(f"selected {selected_registration.model_id}: highest-priority "
                               f"{selected_registration.origin} candidate that passed all gates")
            if consent_blocked and not selected_registration.is_remote:
                reasons.append("remote candidate(s) " + ", ".join(consent_blocked) +
                               " were not used without privacy consent; routed locally instead")
        else:
            reasons.append("no registered backend passed the routing gates")
            if rejected:
                reasons.append(f"{len(rejected)} candidate(s) rejected; see rejected reasons")
        fallback_primary: Optional[str] = None
        origin: str
        provenance: str
        if selected_registration is not None:
            origin = selected_registration.origin
            if origin == "native_soren":
                provenance = "soren-native (own weights)"
            else:
                provenance = f"routed-specialist (third-party foundation: {selected_registration.model_id})"
                if selected_registration.is_remote:
                    provenance += " via remote endpoint; privacy consent recorded"
        else:
            fallback_primary = policy.tool_fallback
            if fallback_primary == "veyra-native":
                if self.native_backend is not None:
                    origin, provenance = "native_soren", "soren-native (own weights)"
                    reasons.append("using the attached native Soren backend as the declared fallback")
                else:
                    fallback_primary = None
                    origin, provenance = "none", "none"
                    reasons.append("no native Soren backend is attached; no asset is invented")
            elif fallback_primary == "veyra-retrieval":
                origin = "retrieval"
                provenance = "retrieved-evidence (attributed; retrieval engine required at execution)"
                reasons.append("retrieval route requires an attached engine and returns no answer without evidence")
            elif fallback_primary is not None:
                origin, provenance = "tool", f"tool-assisted ({fallback_primary})"
                reasons.append(f"deterministic route {fallback_primary} is used only when the operation is supported")
            else:
                origin, provenance = "none", "none"
        is_remote = bool(selected_registration is not None and selected_registration.is_remote)
        requires_loading = bool(selected_registration is not None
                                and not getattr(selected_registration.backend, "loaded", False))
        decision = RouteDecision(
            intent=intent, category=category, policy=policy.category,
            selected_backend=(selected_registration.model_id if selected_registration else None),
            origin=origin, provenance=provenance, is_remote=is_remote,
            privacy_consent_required=is_remote or bool(consent_blocked),
            reasons=reasons, rejected=rejected, benchmark_evidence=evidence_used,
            fallback_primary=fallback_primary, requires_loading=requires_loading,
            diagnostics={"context_tokens": context_tokens, "privacy_consent": privacy_consent,
                         "backend_preference": list(policy.backend_preference),
                         "eligible": [reg.model_id for reg, _ in eligible]})
        if load and selected_registration is not None:
            self.load_backend(selected_registration.model_id)
            decision.requires_loading = False
        self.route_log.append({"ts": time.time(), "intent": intent, "category": category,
                               "selected_backend": decision.selected_backend,
                               "origin": decision.origin, "is_remote": decision.is_remote})
        return decision

    def _evaluate_candidate(self, registration: BackendRegistration, policy: IntentPolicy, *,
                            context_tokens: int, privacy_consent: bool) -> Tuple[Optional[str], Dict[str, Any]]:
        record = self.registry.get(registration.model_id) if self.registry is not None else None
        if record is None:
            return "model is not registered", {}
        if record.status not in {"validated", "deployed"}:
            return f"registry status {record.status!r} is not validated or deployed", {}
        if registration.origin == "native_soren" and record.origin != "veyra-native":
            return "native Soren registration points to a non-native registry record", {}
        if registration.origin == "routed_specialist" and record.origin != "third-party":
            return "specialist registration points to a non-third-party registry record", {}
        if _is_missing(record.license_evidence):
            return "license evidence is missing", {}
        evidence = record.evaluation_results if isinstance(record.evaluation_results, dict) else {}
        if evidence.get("hardware_approved") is not True:
            return "hardware approval is missing", {}
        if self.hardware is None:
            return "current hardware profile is unknown; hardware approval cannot be verified", {}
        if evidence.get("hardware_fingerprint") != hardware_fingerprint(self.hardware):
            return "hardware approval does not match the current machine", {}
        identity_reason = verify_backend_identity(record, registration.backend)
        if identity_reason is not None:
            return identity_reason, {}
        required_context = max(context_tokens, policy.min_context_tokens)
        if (isinstance(record.context_length, bool) or not isinstance(record.context_length, int)
                or record.context_length <= 0 or record.context_length < required_context):
            return f"context capacity is unknown or below the required {required_context} tokens", {}
        if policy.required_capability and policy.required_capability not in (record.capabilities or []):
            return f"capability {policy.required_capability!r} is not declared", {}
        if registration.is_remote and not privacy_consent:
            return _REMOTE_CONSENT_REASON, {}
        if policy.benchmark_intent:
            benchmark, problem = self._validated_benchmark(record, registration.backend,
                                                           policy.benchmark_intent)
            if problem is not None and registration.origin == "routed_specialist":
                return problem, {}
            return None, benchmark or {}
        return None, {}

    @staticmethod
    def _validated_benchmark(record: Any, backend: Any, intent: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        evidence = record.evaluation_results if isinstance(record.evaluation_results, dict) else {}
        capabilities = evidence.get("capabilities")
        metric = capabilities.get(intent) if isinstance(capabilities, dict) else None
        if not isinstance(metric, dict):
            return None, "measured benchmark evidence is missing"
        if metric.get("benchmark") != BENCHMARKS.get(intent):
            return None, "benchmark id does not match the predeclared benchmark"
        try:
            manifest_digest = artifact_manifest_sha256(backend_manifest(backend))
        except Exception:
            return None, "benchmark evidence cannot be bound to an unreadable artifact manifest"
        if (metric.get("artifact_sha256") != record.sha256 or metric.get("revision") != record.revision
                or metric.get("artifact_manifest_sha256") != manifest_digest
                or not re.fullmatch(r"[0-9a-fA-F]{64}", str(metric.get("settings_sha256", "")))):
            return None, "benchmark evidence is not bound to the registered artifacts"
        score, count = metric.get("score"), metric.get("sample_size")
        if (isinstance(score, bool) or not isinstance(score, (int, float))
                or not math.isfinite(score) or not 0 <= score <= 1):
            return None, "benchmark score is invalid"
        if (isinstance(count, bool) or not isinstance(count, int) or count < MIN_SAMPLES
                or score < MIN_SCORES[intent]):
            return None, "benchmark is below the predeclared sample/score threshold"
        return ({"model_id": record.model_id, "intent": intent, "benchmark": metric["benchmark"],
                 "score": float(score), "sample_size": count,
                 "settings_sha256": metric["settings_sha256"]}, None)

    @staticmethod
    def _select_candidate(eligible: List[Tuple[BackendRegistration, Dict[str, Any]]],
                          policy: IntentPolicy) -> Tuple[Optional[Tuple[BackendRegistration, Dict[str, Any]]], Optional[str]]:
        if not eligible:
            return None, None
        order = {origin: index for index, origin in enumerate(policy.backend_preference)}
        settings = {ev["settings_sha256"] for _, ev in eligible if ev.get("settings_sha256")}
        conflict = None
        if len(settings) > 1:
            conflict = ("benchmark settings differ between candidates; scores are not "
                        "comparable, so policy order decides")
        use_scores = len(settings) <= 1

        def rank(item: Tuple[BackendRegistration, Dict[str, Any]]) -> Tuple[int, int, float, str]:
            registration, evidence = item
            score = evidence.get("score") if use_scores else None
            return (order.get(registration.origin, len(order)),
                    0 if score is not None else 1,
                    -(score or 0.0),
                    registration.model_id)

        return min(eligible, key=rank), conflict

    def load_backend(self, model_id: str) -> Any:
        """Load one registered backend, unloading others first when configured."""
        backend = self._backend_by_id(model_id)
        if backend is None:
            raise KeyError(f"no backend registered for {model_id!r}")
        if self.lazy_unload_others and self._loaded_foundation and self._loaded_foundation != model_id:
            other = self._backend_by_id(self._loaded_foundation)
            if other is not None and hasattr(other, "unload"):
                other.unload()
            self._loaded_foundation = None
        loader = getattr(backend, "load", None)
        if not callable(loader):
            raise TypeError(f"backend for {model_id!r} cannot be loaded")
        loader()
        self._loaded_foundation = model_id
        return backend

    # -- execution ------------------------------------------------------------
    def answer(self, text: str, *, retrieval_engine: Any = None, memory_store: Any = None,
               memory_owner: str = "default", privacy_consent: bool = False) -> Dict[str, Any]:
        """Execute the selected path, never attributing a fallback to a tool.

        No prompt alone authorizes code execution, image/audio inspection or an
        unspecified 3D primitive. Call the corresponding structured endpoint.
        A remote foundation backend is never called without ``privacy_consent``.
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
                from ml.spatial3d.engine import (
                    OBJECT_BUILDERS,
                    build_object_scene,
                    cube_mesh,
                    cylinder_mesh,
                    scene_report,
                    sphere_mesh,
                    torus_mesh,
                )
                from ml.spatial3d.geometry_ops import validate_mesh

                obj_name = next((name for name in OBJECT_BUILDERS
                                 if re.search(r"\b" + name + r"\b", text, re.I)), None)
                primitive = next((name for name in ("cube", "sphere", "cylinder", "torus", "cone", "prism")
                                  if re.search(r"\b" + name + r"\b", text, re.I)), None)
                if obj_name is not None:
                    color_word = next(
                        (w for w in ("red", "blue", "green", "yellow", "orange", "purple", "pink",
                                     "white", "black", "gray", "grey", "brown", "silver", "gold",
                                     "teal", "cyan", "magenta")
                         if re.search(r"\b" + w + r"\b", text, re.I)),
                        "",
                    )
                    parts = build_object_scene(obj_name, color_word)
                    report = scene_report(parts)
                    geometry_parts = []
                    for part in parts:
                        geometry_parts.append({
                            "name": part.name,
                            "color_hex": part.color_hex,
                            "color_rgb": list(part.color_rgb),
                            "metallic": part.metallic,
                            "roughness": part.roughness,
                            "vertices": [v.to_list() for v in part.mesh.vertices],
                            "triangles": part.mesh.triangulated_faces(),
                        })
                    answer["result"] = {
                        "status": "success", "object": obj_name, "color_word": color_word,
                        "validation": report,
                        "geometry": {"parts": geometry_parts},
                    }
                    tint = f" in {color_word}" if color_word else ""
                    answer["answer"] = (
                        f"Generated a procedural {obj_name}{tint} model "
                        f"({report['part_count']} colored parts, {report['total_triangles']} triangles)."
                    )
                    route["executed_primary"] = plan.primary
                    route["provenance"] = "tool-assisted (deterministic procedural geometry; colored parts; basic checks only)"
                elif primitive is None:
                    unavailable("Specify a supported primitive (cube, sphere, cylinder, torus, cone, prism) or object (car, house, tree, rocket, chair, table, lamp); no mesh was generated.")
                else:
                    builders = {"cube": cube_mesh, "sphere": sphere_mesh, "cylinder": cylinder_mesh,
                                "torus": torus_mesh}
                    if primitive in builders:
                        mesh = builders[primitive]()
                    elif primitive == "cone":
                        from ml.spatial3d.engine import cone_mesh

                        mesh = cone_mesh()
                    else:
                        from ml.spatial3d.engine import prism_mesh

                        mesh = prism_mesh()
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
                if self._is_remote_backend(backend) and not privacy_consent:
                    native_fallback("remote foundation route requires explicit privacy consent; nothing was sent")
                else:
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


# Structural members of services.api.model_service.ModelBackend. Duplicated as
# a tuple so ml/ never imports the serving layer (and therefore never FastAPI).
_MODEL_BACKEND_MEMBERS = ("metadata", "loaded", "load", "unload", "health", "ready",
                          "count_tokens", "generate", "generate_stream")


def register_native_soren(router: ModelRouter, registry: Any,
                          backend_factory: Callable[[Any], Any], *,
                          release_id: Optional[str] = None,
                          alias: str = "default_release") -> str:
    """Bind a native Soren registry release to a serving backend adapter.

    ``backend_factory(record)`` must return an object implementing the
    ``services.api.model_service.ModelBackend`` protocol (checked structurally,
    so this module never imports the serving layer or FastAPI). The release is
    resolved from ``release_id`` or, when omitted, from the registry alias
    (``default_release`` by default). Returns the bound release ID.
    """
    if not isinstance(router, ModelRouter):
        raise TypeError("router must be a ModelRouter")
    if registry is None or not hasattr(registry, "get") or not hasattr(registry, "aliases"):
        raise TypeError("registry must be a ModelRegistry")
    if router.registry is None:
        router.registry = registry
    elif router.registry is not registry:
        raise ValueError("router and registry must reference the same registry")
    if release_id is None:
        release_id = registry.aliases.get(alias)
        if not release_id:
            raise ValueError(f"no release id given and registry alias {alias!r} is unset")
    record = registry.get(release_id)
    if record is None:
        raise KeyError(f"unknown registry release {release_id!r}")
    if record.origin != "veyra-native":
        raise ValueError("native Soren registration requires a veyra-native registry record")
    if record.status not in {"validated", "deployed"}:
        raise PermissionError(
            f"release {release_id!r} is {record.status!r}; only validated/deployed releases may be registered")
    backend = backend_factory(record)
    missing = [name for name in _MODEL_BACKEND_MEMBERS if not hasattr(backend, name)]
    if missing:
        raise TypeError(f"backend does not implement the serving protocol; missing: {', '.join(missing)}")
    metadata = backend.metadata
    if getattr(metadata, "model_id", None) != release_id:
        raise ValueError("backend metadata model_id does not match the registry release id")
    router.register_backend(release_id, backend, origin="native_soren",
                            is_remote=False, replace=True)
    return release_id
