"""Multimodal capability interfaces (vision / audio) — adapters ready for encoders."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class ModalityInput:
    modality: str  # image | audio | video
    path: str | None = None
    uri: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class ModalityEmbedding:
    modality: str
    vector: list[float]
    caption_or_transcript: str
    backend: str


class VisionBackend(Protocol):
    def embed_image(self, path: Path) -> ModalityEmbedding: ...


class AudioBackend(Protocol):
    def embed_audio(self, path: Path) -> ModalityEmbedding: ...


class StubVisionBackend:
    """Placeholder vision encoder until a real CLIP/ViT backend is wired."""

    def embed_image(self, path: Path) -> ModalityEmbedding:
        if not path.exists():
            raise FileNotFoundError(path)
        size = path.stat().st_size
        # Deterministic pseudo-embedding from file size/name
        vector = [((size + i * 17) % 97) / 97.0 for i in range(16)]
        return ModalityEmbedding(
            modality="image",
            vector=vector,
            caption_or_transcript=f"[image:{path.name} size={size}]",
            backend="stub-vision-v1",
        )


class StubAudioBackend:
    def embed_audio(self, path: Path) -> ModalityEmbedding:
        if not path.exists():
            raise FileNotFoundError(path)
        size = path.stat().st_size
        vector = [((size + i * 13) % 89) / 89.0 for i in range(16)]
        return ModalityEmbedding(
            modality="audio",
            vector=vector,
            caption_or_transcript=f"[audio:{path.name} size={size}]",
            backend="stub-audio-v1",
        )


class MultimodalRouter:
    def __init__(
        self,
        vision: VisionBackend | None = None,
        audio: AudioBackend | None = None,
    ):
        self.vision = vision or StubVisionBackend()
        self.audio = audio or StubAudioBackend()

    def describe(self, item: ModalityInput) -> ModalityEmbedding:
        if item.modality == "image":
            if not item.path:
                raise ValueError("image input requires path")
            return self.vision.embed_image(Path(item.path))
        if item.modality == "audio":
            if not item.path:
                raise ValueError("audio input requires path")
            return self.audio.embed_audio(Path(item.path))
        raise ValueError(f"Unsupported modality: {item.modality}")

    def inject_into_prompt(self, prompt: str, items: list[ModalityInput]) -> str:
        if not items:
            return prompt
        blocks = []
        for item in items:
            emb = self.describe(item)
            blocks.append(f"<{emb.modality}>{emb.caption_or_transcript}</{emb.modality}>")
        return "\n".join(blocks) + "\n\n" + prompt
