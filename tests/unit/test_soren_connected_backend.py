#!/usr/bin/env python3
"""Connected Soren backend tests (WP63): routing + provenance, fake native."""
from __future__ import annotations

from typing import Dict, Iterator, Sequence

from ml.serving.backends import (
    BackendHealth,
    GenerationChunk,
    GenerationResult,
    ModelMetadata,
)
from ml.model_router.router import classify_intent
from ml.serving.connected import ConnectedSorenBackend, distilled_query, extract_last_user_text
from ml.tools.math_engine import is_math_query, solve_natural_language
from ml.tools.science_engine import ScienceEngine


def _chat(text: str) -> str:
    return f"<|user|>\n{text}<|eot|>\n<|assistant|>\n"


class _FakeNative:
    """Minimal ModelBackend-protocol fake standing in for NativeVeyraBackend."""

    def __init__(self) -> None:
        self._loaded = False
        self._metadata = ModelMetadata(
            model_id="soren-fake-native",
            display_name="Soren Fake",
            source="fake",
            revision="r0",
            context_length=512,
            parameter_count=124278528,
            license="Apache-2.0",
            is_local=True,
            architecture="veyra-007",
        )
        self.prompts = []

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def is_local(self) -> bool:
        return True

    def load(self) -> ModelMetadata:
        self._loaded = True
        return self._metadata

    def unload(self) -> None:
        self._loaded = False

    def ready(self) -> bool:
        return self._loaded

    def health(self) -> BackendHealth:
        return BackendHealth(status="ok", model_id=self._metadata.model_id,
                             loaded=self._loaded, ready=self.ready())

    def count_tokens(self, text: str) -> int:
        return max(1, len(str(text).split()))

    def generate(self, prompt: str, *, max_tokens: int, temperature: float = 1.0,
                 top_p: float = 1.0, top_k=None, stop: Sequence[str] = ()) -> GenerationResult:
        self.prompts.append(prompt)
        return GenerationResult(text="native fake answer", finish_reason="stop",
                                prompt_tokens=self.count_tokens(prompt), completion_tokens=3)

    def generate_stream(self, prompt: str, *, max_tokens: int, temperature: float = 1.0,
                        top_p: float = 1.0, top_k=None, stop: Sequence[str] = ()) -> Iterator[GenerationChunk]:
        yield GenerationChunk(text="native fake answer", token_count=3)


def _connected(**kwargs) -> ConnectedSorenBackend:
    backend = ConnectedSorenBackend(_FakeNative(), **kwargs)
    backend.load()
    return backend


def test_extract_last_user_text_from_chat_format():
    prompt = _chat("first") + "assistant reply<|eot|></s>\n<|user|>\nsecond question<|eot|>\n<|assistant|>\n"
    assert extract_last_user_text(prompt) == "second question"
    assert extract_last_user_text("plain prompt") == "plain prompt"


def test_math_directive_suffix_still_routes_to_tool():
    # Regression (found live): "Reply with the number only." poisoned extraction.
    assert is_math_query("What is 17 + 25? Reply with the number only.")
    assert solve_natural_language("What is 17 + 25? Reply with the number only.")["answer"] == "42"


def test_connected_math_uses_deterministic_tool():
    backend = _connected()
    result = backend.generate(_chat("What is 17 + 25? Reply with the number only."),
                              max_tokens=48, temperature=0.0)
    assert result.text.startswith("42")
    assert "deterministic tool (verified" in result.text
    assert backend.last_route["executed_primary"] == "veyra-math-tool"


def test_connected_science_conversion_long_unit_names():
    result = ScienceEngine().solve("Convert 100 kilometers to miles.")
    assert result["status"] == "success"
    assert "62.137" in result["answer"]
    backend = _connected()
    generated = backend.generate(_chat("Convert 100 kilometers to miles."),
                                 max_tokens=48, temperature=0.0)
    assert "62.137" in generated.text
    assert backend.last_route["executed_primary"] == "veyra-science-tool"


class _FakeRetrieval:
    def search(self, query: str, *, limit: int = 5):
        return [{
            "text": "Measured held-out score is 1/21 wrapped.",
            "attribution": "SOREN_PROGRESS_REPORT.md (repo, sha256=abc123…)",
        }]


def test_connected_local_doc_question_uses_retrieval():
    backend = _connected(retrieval_engine=_FakeRetrieval())
    result = backend.generate(
        _chat("What does the Soren progress report say is the measured held-out score?"),
        max_tokens=64, temperature=0.0)
    assert "1/21 wrapped" in result.text
    assert "Retrieved evidence" in result.text
    assert backend.last_route["executed_primary"] == "veyra-retrieval"


def test_connected_general_falls_back_to_native_labelled():
    backend = _connected()
    result = backend.generate(_chat("Say hello to the user in one short sentence."),
                              max_tokens=48, temperature=0.0)
    assert "native fake answer" in result.text
    assert "native Soren fallback (unverified" in result.text
    assert backend.last_route["executed_primary"] == "veyra-native"


def test_connected_blank_tool_result_never_returns_empty():
    backend = _connected()

    class _BlankRouter:
        def plan(self, text):
            class _Plan:
                intent = "mathematics"
            return _Plan()

        def answer(self, text, **kwargs):
            return {
                "route": {"executed_primary": "veyra-math-tool", "provenance": "none"},
                "result": {"status": "error", "error": "boom"},
                "answer": "",
            }

    backend._router = _BlankRouter()
    result = backend.generate(_chat("What is 2 + 2?"), max_tokens=32, temperature=0.0)
    assert result.text.strip()
    assert "boom" in result.text


def test_json_object_prompt_is_not_spatial():
    # Regression (found live in Playground): the spatial pattern's bare "obj"
    # matched inside "object", routing JSON requests to the 3D tool.
    prompt = 'Return a JSON object with a string field "status" set to "ok".'
    assert classify_intent(prompt) != "spatial_3d"
    assert classify_intent("Generate a cube mesh as an obj file") == "spatial_3d"


def test_word_operator_and_fraction_phrases_solve():
    assert solve_natural_language("What is 45 divided by 9?")["answer"] == "5"
    assert solve_natural_language("What is 6 times 7?")["answer"] == "42"
    assert solve_natural_language("What is half of 84?")["answer"] == "42"
    assert solve_natural_language("What is a quarter of 96?")["answer"] == "24"


def test_photosynthesis_is_not_vision_intent():
    # Regression (found live): bare "photo" matched inside "photosynthesis".
    assert classify_intent("Explain photosynthesis in one sentence.") != "vision"
    assert classify_intent("Describe this photo of a cat.") == "vision"
    assert classify_intent("Analyze this chart image.") == "vision"
    # Regression (found live): "star chart" inside a text passage to
    # summarize must not route to the vision inspector.
    assert classify_intent(
        "Summarize this passage: Ana presented her first star chart at the fair."
    ) != "vision"


def test_notes_in_passage_is_not_memory_intent():
    # Regression (found live): "careful notes" in a passage to summarize
    # routed to the memory store instead of general/specialist handling.
    prompt = "Summarize this passage: Ana took careful notes under the stars."
    assert classify_intent(prompt) != "memory"
    assert classify_intent("What did I save in my notes about the trip?") == "memory"
    assert classify_intent("Search my memory for Alex.") == "memory"


def test_distilled_query_strips_question_wrappers():
    distilled = distilled_query(
        "What does the Soren progress report say is the best measured held-out score?")
    for stopword in ("what", "does", "say", "is", "the"):
        assert stopword not in distilled.split()
    assert "progress" in distilled and "held-out" in distilled


def test_tool_unsupported_falls_back_to_specialist():
    # Found live: unsupported conversions must fall back (labelled) not
    # dead-end. (Temperature conversion is supported since WP74; unknown
    # units like parsecs->furlongs still exercise the fallback.)
    backend = _connected(specialist_backend=_FakeNative())
    result = backend.generate(_chat("Convert 72 parsecs to furlongs."),
                              max_tokens=64, temperature=0.0)
    assert "native fake answer" in result.text
    assert "deterministic route" in result.text and "routed specialist" in result.text
    assert backend.last_route["executed_primary"] == "routed_specialist"


def test_specialist_receives_multiturn_transcript():
    specialist = _FakeNative()
    backend = ConnectedSorenBackend(_FakeNative(), specialist_backend=specialist)
    backend.load()
    prompt = (
        "<|user|>\nMy name is Alex. Reply with OK.<|eot|>\n"
        "<|assistant|>\nOK<|eot|></s>\n"
        "<|user|>\nWhat is my name?<|eot|>\n<|assistant|>\n"
    )
    backend.generate(prompt, max_tokens=48, temperature=0.0)
    seen = specialist.prompts[-1]
    assert "Alex" in seen and "What is my name?" in seen


def test_specialist_receives_structured_multiturn_messages():
    # WP73 regression (found live): transcript-as-one-user-blob made Qwen
    # re-greet and deflect on turn 3 instead of answering. Structured
    # messages must be passed when the specialist supports them.
    class _FakeMessagesSpecialist(_FakeNative):
        def __init__(self):
            super().__init__()
            self.messages_seen = None

        def generate_messages(self, messages, *, max_tokens, temperature=1.0, **_kw):
            self.messages_seen = messages
            return GenerationResult(text="messages fake answer", finish_reason="stop",
                                    prompt_tokens=8, completion_tokens=3)

    specialist = _FakeMessagesSpecialist()
    backend = ConnectedSorenBackend(_FakeNative(), specialist_backend=specialist)
    backend.load()
    prompt = (
        "<|user|>\nhi<|eot|>\n<|assistant|>\nHello! How can I assist you today?<|eot|></s>\n"
        "<|user|>\nCreate a landing page.<|eot|>\n<|assistant|>\n"
    )
    result = backend.generate(prompt, max_tokens=48, temperature=0.0)
    assert "messages fake answer" in result.text
    assert backend.last_route["executed_primary"] == "routed_specialist"
    # Fresh short build task: history (greeting) dropped, latest user only.
    assert specialist.messages_seen == [
        {"role": "user", "content": "Create a landing page."},
    ]
    assert specialist.prompts == []  # structured path, not transcript blob


def test_specialist_messages_preserve_history_for_memory_question():
    # Non-build multi-turn questions keep full history (structured), so
    # facts stated earlier ("My name is Alex") remain available.
    class _FakeMessagesSpecialist(_FakeNative):
        def __init__(self):
            super().__init__()
            self.messages_seen = None

        def generate_messages(self, messages, *, max_tokens, temperature=1.0, **_kw):
            self.messages_seen = messages
            return GenerationResult(text="messages fake answer", finish_reason="stop",
                                    prompt_tokens=8, completion_tokens=3)

    specialist = _FakeMessagesSpecialist()
    backend = ConnectedSorenBackend(_FakeNative(), specialist_backend=specialist)
    backend.load()
    prompt = (
        "<|user|>\nMy name is Alex. Reply with OK.<|eot|>\n"
        "<|assistant|>\nOK<|eot|></s>\n"
        "<|user|>\nWhat is my name?<|eot|>\n<|assistant|>\n"
    )
    backend.generate(prompt, max_tokens=48, temperature=0.0)
    assert specialist.messages_seen == [
        {"role": "user", "content": "My name is Alex. Reply with OK."},
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "What is my name?"},
    ]


def test_connected_declares_effective_context_not_native_512():
    # Regression (found live): inheriting the native 512-token context made
    # prepare_generation clamp/truncate every long specialist reply.
    from ml.serving.connected import ROUTER_CONTEXT_TOKENS, SPECIALIST_CONTEXT_TOKENS

    plain = _connected()
    assert plain.metadata.context_length == ROUTER_CONTEXT_TOKENS
    with_specialist = _connected(specialist_backend=_FakeNative())
    assert with_specialist.metadata.context_length == SPECIALIST_CONTEXT_TOKENS
    assert with_specialist.metadata.context_length > 512


def test_connected_specialist_answers_general_when_configured():
    backend = _connected(specialist_backend=_FakeNative())
    # Re-point the fake specialist label: its generate() returns fixed text.
    result = backend.generate(_chat("Explain gravity in one sentence."),
                              max_tokens=64, temperature=0.0)
    assert "native fake answer" in result.text
    assert backend.last_route["executed_primary"] == "routed_specialist"


def test_solve_for_x_linear_equation_and_bare_forms():
    # WP74 battery: "Solve for x: 3x + 7 = 22" reached the specialist -> x=2.
    for text in ("Solve for x: 3x + 7 = 22. Reply with the number only.",
                 "3x + 7 = 22", "Solve the equation 3x + 7 = 22"):
        assert solve_natural_language(text)["answer"] == "x = 5", text
    assert solve_natural_language("2x = 10")["answer"] == "x = 5"
    assert solve_natural_language("x + 7 = 22")["answer"] == "x = 15"


def test_temperature_conversion_deterministic():
    # WP74 battery: "Convert 72 degrees Fahrenheit to Celsius" -> specialist
    # answered 56.87 C (wrong); science engine had no temperature units.
    engine = ScienceEngine()
    r = engine.solve("Convert 72 degrees Fahrenheit to Celsius.")
    assert r["status"] == "success" and abs(r["result"] - 22.2222222222) < 1e-9
    assert engine.solve("100 Celsius to Fahrenheit")["result"] == 212.0
    assert engine.solve("0 kelvin to celsius")["result"] == -273.15


def test_hypotenuse_with_legs_phrasing():
    # WP74 battery: specialist answered 20 for legs 6 and 8 (correct: 10).
    engine = ScienceEngine()
    r = engine.solve("What is the hypotenuse of a right triangle with legs 6 and 8?")
    assert r["status"] == "success" and r["result"] == 10.0


def test_connected_algebra_temp_hypotenuse_use_tools_not_specialist():
    backend = _connected(specialist_backend=_FakeNative())
    r1 = backend.generate(_chat("Solve for x: 3x + 7 = 22. Reply with the number only."),
                          max_tokens=48, temperature=0.0)
    assert "x = 5" in r1.text and backend.last_route["executed_primary"] == "veyra-math-tool"
    r2 = backend.generate(_chat("Convert 72 degrees Fahrenheit to Celsius."),
                          max_tokens=48, temperature=0.0)
    assert "22.222" in r2.text and backend.last_route["executed_primary"] == "veyra-science-tool"
    r3 = backend.generate(_chat("What is the hypotenuse of a right triangle with legs 6 and 8?"),
                          max_tokens=48, temperature=0.0)
    assert "c = 10" in r3.text and backend.last_route["executed_primary"] == "veyra-science-tool"
