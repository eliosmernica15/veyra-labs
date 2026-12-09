#!/usr/bin/env python3
"""Veyra Cognitive Architecture — Typed, Versioned 6-Pillar Interfaces (GENESIS Section 2).

Strictly separates native learned model intelligence from external deterministic verification,
engineering, orchestration, multimodal perception, and retrieved knowledge:
  2.1 FoundationIntelligenceProtocol (native Veyra weights ONLY — never silently backed by external APIs)
  2.2 ReasoningIntelligenceProtocol  (adaptive problem-solving, hypothesis search & independent verification)
  2.3 EngineeringIntelligenceProtocol (Veyra Code 2.0, Algorithm Lab, Build Engine & 3D procedural systems)
  2.4 AgenticIntelligenceProtocol     (long-horizon DAG planning, typed tools, human approvals & recovery)
  2.5 MultimodalIntelligenceProtocol  (Vision, Voice, Video & 3D Spatial trained encoders/generators)
  2.6 KnowledgeIntelligenceProtocol   (6-layer memory, incremental Hybrid RAG & evidence/contradiction graphs)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import time
from typing import Any, Dict, List, Optional, Protocol, Sequence, runtime_checkable


COGNITIVE_SCHEMA_VERSION = "veyra-cognitive-v2.0"


class KnowledgeOrigin(str, Enum):
    NATIVE_WEIGHTS = "native_model_weights"
    RETRIEVED_EVIDENCE = "dynamically_retrieved_evidence"
    DETERMINISTIC_VERIFIER = "independent_deterministic_verifier"
    MULTIMODAL_PERCEPTION = "trained_multimodal_encoder"
    INSUFFICIENT_EVIDENCE = "insufficient_verified_evidence"


@dataclass(frozen=True)
class CognitiveEnvelope:
    """Versioned typed message exchanged across the 6 cognitive subsystems."""

    schema_version: str = COGNITIVE_SCHEMA_VERSION
    subsystem: str = "foundation"
    origin: KnowledgeOrigin = KnowledgeOrigin.NATIVE_WEIGHTS
    model_id: str = "unassigned"
    checkpoint_sha256: Optional[str] = None
    tokenizer_sha256: Optional[str] = None
    verified: bool = False
    confidence: float = 0.0
    payload: Dict[str, Any] = field(default_factory=dict)
    provenance_notes: List[str] = field(default_factory=list)
    created_at_unix: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["origin"] = self.origin.value
        return out


@runtime_checkable
class FoundationIntelligenceProtocol(Protocol):
    """2.1 Native Veyra language model interface."""

    def model_identity(self) -> Dict[str, Any]: ...
    def generate_native(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        seed: Optional[int] = 42,
    ) -> CognitiveEnvelope: ...


@runtime_checkable
class ReasoningIntelligenceProtocol(Protocol):
    """2.2 Adaptive reasoning & independent verification controller."""

    def solve_adaptive(
        self,
        query: str,
        *,
        budget_tier: str = "auto",
        retrieved_sources: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> CognitiveEnvelope: ...


@runtime_checkable
class EngineeringIntelligenceProtocol(Protocol):
    """2.3 Software, algorithm & 3D procedural engineering subsystem."""

    def execute_engineering_task(self, specification: Dict[str, Any]) -> CognitiveEnvelope: ...


@runtime_checkable
class AgenticIntelligenceProtocol(Protocol):
    """2.4 Long-horizon task graph & human-gated tool execution subsystem."""

    def execute_task_graph(self, goal: str, *, max_steps: int = 12) -> CognitiveEnvelope: ...


@runtime_checkable
class MultimodalIntelligenceProtocol(Protocol):
    """2.5 Vision, Voice, Video & 3D Spatial perception/generation subsystem."""

    def process_modality(self, modality: str, inputs: Dict[str, Any]) -> CognitiveEnvelope: ...


@runtime_checkable
class KnowledgeIntelligenceProtocol(Protocol):
    """2.6 Long-term memory, context compression & Hybrid Research RAG subsystem."""

    def research(self, objective: str, *, top_k: int = 5) -> CognitiveEnvelope: ...
