"""The deliberately narrow, text-only subset of Anthropic Messages."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


def _valid_text(value: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("text must be valid UTF-8") from exc
    if not value.strip():
        raise ValueError("text must not be empty or whitespace only")
    return value


class TextBlock(StrictModel):
    type: Literal["text"]
    text: str = Field(min_length=1, max_length=1_000_000)

    _text_valid = field_validator("text")(_valid_text)


Content = str | list[TextBlock]


class ConversationMessage(StrictModel):
    role: Literal["user", "assistant"]
    content: Content

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: Content) -> Content:
        if isinstance(value, str):
            return _valid_text(value)
        if not value or len(value) > 128:
            raise ValueError("content must contain 1 to 128 text blocks")
        return value


StopSequence = Annotated[str, Field(min_length=1, max_length=256)]


class MessagesRequest(StrictModel):
    model: str = Field(min_length=1, max_length=128)
    max_tokens: int = Field(ge=1, le=1_000_000)
    messages: list[ConversationMessage] = Field(min_length=1, max_length=512)
    system: Content | None = None
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0, le=1)
    top_p: float | None = Field(default=None, ge=0, le=1)
    top_k: int | None = Field(default=None, ge=0, le=1_000_000)
    stop_sequences: list[StopSequence] = Field(default_factory=list, max_length=16)

    @field_validator("system")
    @classmethod
    def validate_system(cls, value: Content | None) -> Content | None:
        if isinstance(value, str):
            return _valid_text(value)
        if value is not None and (not value or len(value) > 128):
            raise ValueError("system must contain 1 to 128 text blocks")
        return value

    @field_validator("stop_sequences")
    @classmethod
    def validate_stops(cls, value: list[str]) -> list[str]:
        for sequence in value:
            try:
                sequence.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError("stop sequences must be valid UTF-8") from exc
        return value

    @model_validator(mode="after")
    def validate_turns(self) -> "MessagesRequest":
        if self.messages[0].role != "user":
            raise ValueError("the first message must have the user role")
        return self


def content_text(content: Content) -> str:
    # Text blocks are consecutive parts of one turn, not distinct turns.
    return content if isinstance(content, str) else "\n".join(block.text for block in content)


def render_prompt(request: MessagesRequest) -> str:
    """Serialize history as *plain text*; this is not a trained chat template.

    Labels distinguish the turns in the supplied input, but have no special
    authority and are not a prompt-injection boundary for this checkpoint.
    An assistant final turn is treated as a continuation/prefill.
    """
    parts: list[str] = []
    if request.system is not None:
        parts.append("system\n" + content_text(request.system))
    # Anthropic combines consecutive turns with the same role.
    previous = None
    for message in request.messages:
        text = content_text(message.content)
        if previous == message.role:
            parts[-1] += "\n" + text
        else:
            parts.append(message.role + "\n" + text)
        previous = message.role
    if request.messages[-1].role != "assistant":
        parts.append("assistant\n")
    return "\n".join(parts)
