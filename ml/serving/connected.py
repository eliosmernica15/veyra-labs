#!/usr/bin/env python3
"""Connected Soren backend: native Soren weights + deterministic tools + retrieval.

This is the multi-part system described in the scaling plan: the native
125M Soren checkpoint stays in its own registry/HF repo as the fallback
language model, while supported requests are routed by
:class:`ml.model_router.router.ModelRouter` to deterministic engines
(math, science, spatial geometry), attributed retrieval, or scoped memory.
An optional third-party specialist backend (its own HF repo, loaded through
the reviewed foundation loader) may answer general/coding requests when one
is explicitly configured; it is never silently substituted for native Soren,
and its output is labelled.

Provenance is part of the contract: tool/retrieval answers state how they
were produced, and native fallbacks state that they are unverified model
output. Nothing here promotes a weak native score into a capability claim.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Dict, Iterator, Optional, Sequence

from ml.serving.backends import (
    BackendHealth,
    BackendNotLoadedError,
    GenerationChunk,
    GenerationResult,
    InvalidGenerationRequestError,
    ModelMetadata,
)

ORIGIN = "connected_soren"
# Effective context the connected system can actually serve. The native
# fallback checkpoint may declare only 512 tokens, but tool/retrieval/
# specialist answers are not bounded by it; inheriting 512 truncated every
# long specialist reply mid-sentence (found live: landing-page HTML cut off
# at "padding"). Declare the specialist's window when one is configured,
# else a modest router window; native-only generation still self-clamps.
SPECIALIST_CONTEXT_TOKENS = 32768
ROUTER_CONTEXT_TOKENS = 8192
MAX_OUTPUT_TOKENS = 8192
_USER_SEGMENT = re.compile(r"<\|user\|>\n(.*?)(?:<\|eot\|>|<\|assistant\|>|$)", re.S)
_TURN_SEGMENT = re.compile(
    r"<\|(user|assistant)\|>\n(.*?)(?:<\|eot\|>|<\|user\|>|<\|assistant\|>|$)", re.S
)


def conversation_turns(prompt: str) -> list[tuple[str, str]]:
    """All (role, text) turns from a Veyra-chat-formatted prompt, in order."""
    if not isinstance(prompt, str):
        return []
    turns = [
        (m.group(1), m.group(2).strip())
        for m in _TURN_SEGMENT.finditer(prompt)
    ]
    return [(role, text) for role, text in turns if text]


def specialist_transcript(prompt: str, fallback_text: str) -> str:
    """Multi-turn transcript for the specialist (single-turn stays bare).

    The specialist protocol takes one prompt string, so earlier turns are
    carried as a labelled transcript instead of being silently dropped
    (found live: "My name is Alex" then "What is my name?" lost the name).
    """
    turns = conversation_turns(prompt)
    if len(turns) <= 1:
        return fallback_text
    lines = [
        f"{'User' if role == 'user' else 'Assistant'}: {text}"
        for role, text in turns
    ]
    lines.append("Assistant:")
    return "\n".join(lines)


SPECIALIST_SYSTEM_PROMPT = (
    "You are a helpful coding assistant routed behind Soren Connected. "
    "Answer the user's latest request directly and completely. For "
    "create/write/build/design requests, immediately produce the requested "
    "artifact (full code or content) using sensible defaults; never ask "
    "clarifying questions instead of delivering, and never say you cannot "
    "create pages, code, or content. If asked to rate or review an "
    "unspecified example, evaluate a typical concrete example you describe. "
    "Use prior conversation context when relevant (names or facts the user "
    "stated), but do not repeat greetings or prior refusals."
)
_BUILD_TASK_PATTERN = re.compile(
    r"\b(create|write|build|make|generate|design|develop|rate|evaluate|review|assess)\b",
    re.I,
)
# Questions about local project documents ("what does the progress report
# say...") must hit retrieval even when the generic research intent pattern
# ("research|find|search|sources") does not fire.
_LOCAL_DOC_PATTERN = re.compile(
    r"(progress report|soren[_ ]?progress|model card|scaling plan|architecture doc|"
    r"in (?:the )?(?:repo|repository|docs?|documentation)|what does .*report say|"
    r"according to (?:the )?(?:report|docs?|repository))",
    re.I,
)
_QUERY_STOPWORDS = frozenset({
    "what", "does", "do", "did", "is", "are", "was", "were", "the", "a", "an",
    "say", "says", "said", "according", "to", "in", "of", "on", "for", "and",
    "tell", "me", "please", "show", "give",
})


def distilled_query(text: str) -> str:
    """Content-word query for lexical retrieval.

    Question wrappers ("What does the Soren progress report say is the best
    measured held-out score?") dilute BM25/TF-IDF ranking; measured locally,
    the distilled form puts the score-bearing chunk in the top hits while
    the raw question does not.
    """
    tokens = [t for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-/]*", text.lower())
              if t not in _QUERY_STOPWORDS]
    return " ".join(tokens) or text


def retrieval_excerpts(engine: Any, query: str, *, limit: int = 6) -> str:
    """Top excerpts for a (distilled) query; falls back to the raw query."""
    hits = []
    for candidate in (distilled_query(query), query):
        try:
            hits = engine.search(candidate, limit=8)
        except Exception:  # noqa: BLE001 - retrieval failure must not break chat
            hits = []
        if hits:
            break
    excerpts = []
    for pos, hit in enumerate(hits[:limit]):
        snippet = str(hit.get("text") or hit.get("sanitized_text") or "").strip()
        attribution = str(hit.get("attribution") or "retrieved source")
        if snippet:
            # Top hits get their full engine excerpt (800 chars); later hits
            # are trimmed so long evidence dumps stay readable.
            width = 800 if pos < 4 else 450
            excerpts.append(f"{snippet[:width]}\n- Source: {attribution}")
    return (
        "\n\n".join(excerpts)
        + "\n\n- Retrieved evidence (untrusted source text, not model-generated)"
        if excerpts else ""
    )


def extract_last_user_text(prompt: str) -> str:
    """Last user turn from a Veyra-chat-formatted prompt (raw text otherwise)."""
    if not isinstance(prompt, str):
        return ""
    segments = [m.group(1).strip() for m in _USER_SEGMENT.finditer(prompt)]
    segments = [s for s in segments if s]
    if segments:
        return segments[-1]
    return prompt.strip()


class ConnectedSorenBackend:
    """ModelBackend-protocol router over native Soren + tools/retrieval.

    ``native_backend`` must implement the serving protocol (usually
    ``NativeVeyraBackend``). ``specialist_backend`` is optional and must also
    implement the protocol; when configured and loaded it answers general
    and coding requests as a labelled routed specialist.
    """

    origin = ORIGIN

    def __init__(
        self,
        native_backend: Any,
        *,
        metadata: Optional[ModelMetadata] = None,
        retrieval_engine: Any = None,
        memory_store: Any = None,
        specialist_backend: Any = None,
        model_id: str = "soren-connected-v0.1",
        streaming_native: Any = None,
    ) -> None:
        self._native = native_backend
        self._retrieval_engine = retrieval_engine
        self._memory_store = memory_store
        self._specialist = specialist_backend
        # Optional long-stream native path (WP65): answers general requests
        # the specialist does not cover when plain native would overflow its
        # trained context. Off by default; see enable_streaming_native.
        self._streaming_native = streaming_native
        self._loaded = False
        self._router: Any = None
        base = metadata
        if base is None and native_backend is not None:
            base = getattr(native_backend, "metadata", None)
        if base is None:
            base = ModelMetadata(
                model_id=model_id,
                display_name="Soren Connected",
                source="connected-router",
                revision="",
                context_length=0,
                parameter_count=0,
                license="",
                is_local=True,
                architecture="veyra-router+tools",
            )
        effective_context = (
            SPECIALIST_CONTEXT_TOKENS if specialist_backend is not None else ROUTER_CONTEXT_TOKENS
        )
        if streaming_native is not None:
            effective_context = max(
                effective_context,
                int(getattr(streaming_native.metadata, "context_length", 0) or 0),
            )
        specialist_meta = (
            getattr(specialist_backend, "metadata", None) if specialist_backend is not None else None
        )
        specialist_ctx = int(getattr(specialist_meta, "context_length", 0) or 0)
        # Only a *larger* declared specialist window widens the effective
        # context; a small/unknown declared value (e.g. test fakes declaring
        # the native 512) must never shrink specialist answers back down.
        if specialist_ctx > effective_context:
            effective_context = specialist_ctx
        self._metadata = replace(
            base,
            model_id=model_id,
            display_name="Soren Connected",
            source="connected-router (native Soren + deterministic tools/retrieval"
            + (" + routed specialist" if specialist_backend is not None else "")
            + ")",
            architecture="veyra-router+tools",
            context_length=effective_context,
            is_local=bool(getattr(base, "is_local", True)),
        )
        self._last_route: Dict[str, Any] = {}

    # -- identity / lifecycle ----------------------------------------------

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def is_local(self) -> bool:
        return bool(self._metadata.is_local)

    @property
    def is_remote(self) -> bool:
        return False

    @property
    def last_route(self) -> Dict[str, Any]:
        return dict(self._last_route)

    def _require_loaded(self) -> None:
        if not self._loaded:
            raise BackendNotLoadedError(
                f"Backend for {self._metadata.model_id!r} is not loaded"
            )

    def load(self) -> ModelMetadata:
        if self._loaded:
            return self._metadata
        if self._native is not None and not getattr(self._native, "loaded", False):
            self._native.load()
        last: Dict[str, Any] = {"max_tokens": 256, "temperature": 0.0}

        def _native_callable(text: str) -> Dict[str, Any]:
            from ml.tokenizer.schema import VeyraChatTemplate

            formatted = VeyraChatTemplate().format_messages(
                [{"role": "user", "content": text}], add_generation_prompt=True
            )
            # Native checkpoints may declare a tiny context (512): clamp the
            # fallback request to what fits instead of erroring mid-route.
            # With the streaming wrapper enabled (WP65), long contexts go
            # through the bounded-window streamer instead.
            native_limit = int(getattr(self._native.metadata, "context_length", 0) or 0)
            native_max = int(last["max_tokens"])
            try:
                used = int(self._native.count_tokens(formatted))
            except Exception:  # noqa: BLE001
                used = len(formatted.split())
            streaming = getattr(self, "_streaming_native", None)
            if streaming is not None and native_limit > 0 and used + native_max > native_limit:
                result = streaming.generate(
                    formatted,
                    max_tokens=native_max,
                    temperature=float(last["temperature"]),
                )
                return {
                    "output": result.text,
                    "provenance": (
                        "soren-native-streaming (own weights, sliding-window "
                        "long-context serving; model-generated, unverified)"
                    ),
                }
            if native_limit > 0:
                native_max = max(1, min(native_max, native_limit - used))
            result = self._native.generate(
                formatted,
                max_tokens=native_max,
                temperature=float(last["temperature"]),
            )
            return {
                "output": result.text,
                "provenance": "soren-native (own weights; model-generated, unverified)",
            }

        from ml.model_router.router import ModelRouter

        self._router = ModelRouter(
            native_backend=_native_callable if self._native is not None else None
        )
        self._router._connected_last = last  # shared mutable generation settings
        self._loaded = True
        return self._metadata

    def unload(self) -> None:
        for backend in (self._native, self._specialist):
            if backend is not None and getattr(backend, "loaded", False):
                try:
                    backend.unload()
                except Exception:  # noqa: BLE001 - unload must not mask shutdown
                    pass
        self._router = None
        self._loaded = False

    def ready(self) -> bool:
        return self._loaded and (
            self._native is None or bool(getattr(self._native, "ready", lambda: True)())
        )

    def health(self) -> BackendHealth:
        return BackendHealth(
            status="ok" if self.ready() else "not_loaded",
            model_id=self._metadata.model_id,
            loaded=self._loaded,
            ready=self.ready(),
            detail=(
                "connected router: deterministic math/science/spatial tools, "
                "attributed retrieval, native Soren fallback"
                + (" + routed specialist" if self._specialist is not None else "")
            ),
        )

    def count_tokens(self, text: str) -> int:
        if self._native is not None and getattr(self._native, "loaded", False):
            try:
                return int(self._native.count_tokens(text))
            except Exception:  # noqa: BLE001 - fall back to a word estimate
                pass
        return max(1, len(str(text).split()))

    # -- generation ----------------------------------------------------------

    def _specialist_answer(self, text: str, *, max_tokens: int, temperature: float,
                           messages: Sequence[tuple[str, str]] | None = None) -> Optional[str]:
        if self._specialist is None:
            return None
        if not getattr(self._specialist, "loaded", False):
            loader = getattr(self._specialist, "load", None)
            if callable(loader):
                loader()
        # Structured multi-turn messages when the specialist supports them
        # (WP73): a labelled plain-text transcript fed as one user blob made
        # Qwen re-greet and deflect instead of answering (found live).
        generate_messages = getattr(self._specialist, "generate_messages", None)
        specialist_temperature = min(float(temperature), 0.7)
        if messages and callable(generate_messages):
            msgs = [{"role": role, "content": content} for role, content in messages]
            latest = msgs[-1]["content"] if msgs else text
            # Fresh short build/rate tasks restart specialist context (WP73):
            # greeting/refusal turns poison small specialists into a
            # deflecting persona for the rest of the conversation.
            if len(msgs) > 1 and len(latest) < 300 and _BUILD_TASK_PATTERN.search(latest):
                msgs = [msgs[-1]]
            msgs = [{"role": "system", "content": SPECIALIST_SYSTEM_PROMPT}, *msgs]
            result = generate_messages(
                msgs, max_tokens=max_tokens, temperature=specialist_temperature,
            )
        else:
            result = self._specialist.generate(
                text, max_tokens=max_tokens, temperature=specialist_temperature
            )
        out = getattr(result, "text", None) or (result.get("output") if isinstance(result, dict) else "")
        return str(out or "")

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: Optional[int] = None,
        stop: Sequence[str] = (),
    ) -> GenerationResult:
        self._require_loaded()
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise InvalidGenerationRequestError("max_tokens must be at least 1")
        max_tokens = min(int(max_tokens), MAX_OUTPUT_TOKENS)
        text = extract_last_user_text(prompt)
        if not text:
            raise InvalidGenerationRequestError("prompt produced no user text")
        prompt_tokens = self.count_tokens(prompt)
        if self._router is not None:
            settings = getattr(self._router, "_connected_last", None)
            if isinstance(settings, dict):
                settings["max_tokens"] = max_tokens
                settings["temperature"] = temperature
        plan = self._router.plan(text) if self._router is not None else None
        intent = getattr(plan, "intent", "general")

        # Local-document questions go to attributed retrieval first.
        if self._retrieval_engine is not None and _LOCAL_DOC_PATTERN.search(text):
            answer = retrieval_excerpts(self._retrieval_engine, text)
            if answer:
                self._last_route = {
                    "intent": "research",
                    "executed_primary": "veyra-retrieval",
                    "provenance": "retrieved-evidence (attributed; not fact-checked)",
                }
                return GenerationResult(
                    text=answer,
                    finish_reason="stop",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=self.count_tokens(answer),
                )

        # A configured specialist answers general/coding; tools still win for
        # math/science/research/spatial via the router below.
        if self._specialist is not None and intent in {"general", "coding"}:
            specialist_text = self._specialist_answer(
                specialist_transcript(prompt, text),
                max_tokens=max_tokens, temperature=temperature,
                messages=conversation_turns(prompt),
            )
            if specialist_text:
                self._last_route = {
                    "intent": intent,
                    "executed_primary": "routed_specialist",
                    "provenance": "routed-specialist (third-party foundation; unverified)",
                }
                return GenerationResult(
                    text=specialist_text,
                    finish_reason="stop",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=self.count_tokens(specialist_text),
                )

        routed = self._router.answer(
            text,
            retrieval_engine=self._retrieval_engine,
            memory_store=self._memory_store,
        )
        route = routed.get("route") or {}
        result = routed.get("result") or {}
        answer = str(routed.get("answer") or result.get("output") or "")
        executed = route.get("executed_primary")

        # Deterministic route unsupported/failed (e.g. temperature units the
        # science engine does not cover, symbolic sandbox unavailable here):
        # fall back to the configured specialist instead of dead-ending,
        # labelled as such. Found live with "Convert 72F to Celsius".
        tool_status = str(result.get("status") or "")
        if (
            self._specialist is not None
            and executed != "veyra-native"
            # Vision/audio inspectors need actual bytes; never fabricate a
            # description from a specialist for those routes.
            and executed not in {"veyra-vision-inspector", "veyra-audio-inspector"}
            and (
                tool_status in {"unsupported", "error", "empty", "unavailable", "needs_input"}
                or routed.get("error")
            )
        ):
            specialist_text = self._specialist_answer(
                specialist_transcript(prompt, text),
                max_tokens=max_tokens, temperature=temperature,
                messages=conversation_turns(prompt),
            )
            if specialist_text:
                planned = route.get("planned_primary") or executed or "tool"
                answer = (
                    f"{specialist_text}\n\n- Soren Connected: deterministic route "
                    f"({planned}) unavailable/unsupported for this request; routed "
                    "specialist answer (unverified)"
                )
                self._last_route = {
                    "intent": intent,
                    "executed_primary": "routed_specialist",
                    "provenance": "routed-specialist fallback (tool unavailable; unverified)",
                }
                return GenerationResult(
                    text=answer,
                    finish_reason="stop",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=self.count_tokens(answer),
                )

        if not answer:
            # A routed tool/retrieval path that produced no text (unsupported
            # operation, tool error, no evidence) must still answer honestly
            # instead of returning an empty completion.
            detail = str(
                result.get("error") or result.get("answer") or routed.get("error") or ""
            ).strip()
            planned = route.get("planned_primary") or executed or "tool"
            answer = (
                "Soren Connected could not complete that request via its "
                f"deterministic route ({planned})."
                + (f" Detail: {detail[:300]}" if detail else "")
                + " Try rephrasing as an explicit calculation/conversion, or ask "
                "for a general answer (native fallback)."
            )
        elif executed == "veyra-retrieval":
            hits = result.get("hits") or []
            if hits:
                excerpts = []
                for hit in hits[:4]:
                    snippet = str(hit.get("text") or hit.get("sanitized_text") or "").strip()
                    attribution = str(hit.get("attribution") or "retrieved source")
                    if snippet:
                        excerpts.append(f"{snippet[:450]}\n- Source: {attribution}")
                answer = (
                    "\n\n".join(excerpts)
                    + "\n\n- Retrieved evidence (untrusted source text, not model-generated)"
                )
        elif executed in {"veyra-math-tool", "veyra-science-tool"}:
            verified = result.get("verified")
            suffix = "verified" if verified is True else "not independently verified"
            provenance = str(result.get("provenance") or route.get("provenance") or "tool-assisted")
            answer = f"{answer}\n\n- Soren Connected via deterministic tool ({suffix}; {provenance})"
        elif executed == "veyra-spatial-tool":
            answer = f"{answer}\n\n- Soren Connected via procedural geometry tool (basic checks only)"
        elif executed == "veyra-native":
            answer = f"{answer}\n\n- Soren Connected via native Soren fallback (unverified model output)"

        self._last_route = {
            "intent": intent,
            "executed_primary": executed,
            "provenance": route.get("provenance"),
        }
        return GenerationResult(
            text=answer,
            finish_reason="stop",
            prompt_tokens=prompt_tokens,
            completion_tokens=self.count_tokens(answer) if answer else 0,
        )

    def generate_stream(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: Optional[int] = None,
        stop: Sequence[str] = (),
    ) -> Iterator[GenerationChunk]:
        # Tool/retrieval answers are produced atomically; stream them as one
        # chunk instead of pretending the deterministic engines token-stream.
        result = self.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop=stop,
        )
        yield GenerationChunk(text=result.text, token_count=result.completion_tokens)
        yield GenerationChunk(text="", finish_reason=result.finish_reason, token_count=0)


__all__ = [
    "ConnectedSorenBackend",
    "MAX_OUTPUT_TOKENS",
    "ORIGIN",
    "ROUTER_CONTEXT_TOKENS",
    "SPECIALIST_CONTEXT_TOKENS",
    "conversation_turns",
    "distilled_query",
    "extract_last_user_text",
    "retrieval_excerpts",
    "specialist_transcript",
]
