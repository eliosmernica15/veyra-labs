#!/usr/bin/env python3
"""Multimodal inspection (ASCEND-5 §5.7/§8.4/§8.5).

Deterministic inspection (dimensions, palette, waveform stats) runs
today with Pillow/stdlib. Semantic capabilities — VLM visual question
answering, Whisper transcription, image generation — are *registered
specialists* that activate only when their weights are local; the
inspector reports them as unavailable with the exact reason instead
of pretending the text model is multimodal.
"""
from __future__ import annotations

import base64
import io
import wave
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional

SPECIALIST_STATUS = {
    "vision_language_model": {"status": "registered-not-loaded",
                              "note": "requires local VLM weights (e.g. Gemma/Qwen-VL class); text model is not multimodal"},
    "ocr": {"status": "optional",
            "note": "activates if pytesseract + tesseract binary are installed"},
    "speech_to_text": {"status": "registered-not-loaded",
                       "note": "requires local Whisper/faster-whisper weights; see ml/foundation candidates"},
    "text_to_image": {"status": "registered-not-loaded",
                      "note": "requires GPU diffusion weights (FLUX class); not available on $0 CPU"},
    "image_to_3d": {"status": "registered-not-loaded",
                    "note": "TRELLIS-class GPU specialist; deterministic procedural 3D is available instead"},
}


def _decode_image(data: bytes):
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required for image inspection (pip install pillow)") from exc
    return Image.open(io.BytesIO(data))


def inspect_image(data: bytes | str, *, source_name: str = "upload") -> Dict[str, Any]:
    """Inspect image bytes (or base64 string). Bounded, deterministic."""
    if isinstance(data, str):
        data = base64.b64decode(data)
    if len(data) > 25 * 1024 * 1024:
        raise ValueError("image exceeds 25 MB inspection cap")
    img = _decode_image(data)
    img.load()
    result: Dict[str, Any] = {
        "status": "success", "source": source_name,
        "format": img.format, "mode": img.mode, "width": img.width, "height": img.height,
        "megapixels": round(img.width * img.height / 1e6, 3),
        "provenance": "tool-assisted (deterministic image inspection)",
        "semantic_understanding": SPECIALIST_STATUS["vision_language_model"],
    }
    # dominant colors on a downscaled copy
    small = img.convert("RGB").resize((64, 64))
    colors = Counter(small.getdata())
    result["dominant_colors"] = [
        {"rgb": list(rgb), "share": round(count / (64 * 64), 4)}
        for rgb, count in colors.most_common(5)]
    result["mean_brightness"] = round(sum(sum(px) for px in small.getdata()) / (64 * 64 * 3) / 255.0, 4)
    # OCR only if genuinely available
    try:
        import pytesseract  # type: ignore
        result["ocr_text"] = pytesseract.image_to_string(img)[:2000]
        result["ocr_status"] = "available"
    except Exception as exc:
        result["ocr_text"] = None
        result["ocr_status"] = f"unavailable ({type(exc).__name__}: pytesseract/tesseract not installed)"
    return result


def inspect_audio(data: bytes | str, *, source_name: str = "upload") -> Dict[str, Any]:
    if isinstance(data, str):
        data = base64.b64decode(data)
    if len(data) > 50 * 1024 * 1024:
        raise ValueError("audio exceeds 50 MB inspection cap")
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            result: Dict[str, Any] = {
                "status": "success", "source": source_name,
                "channels": wf.getnchannels(), "sample_rate": rate,
                "sample_width_bytes": wf.getsampwidth(), "frames": frames,
                "duration_seconds": round(frames / rate, 3) if rate else None,
                "provenance": "tool-assisted (deterministic audio inspection)",
                "transcription": SPECIALIST_STATUS["speech_to_text"],
            }
    except wave.Error as exc:
        raise ValueError(f"not a WAV file this inspector can parse ({exc}); "
                         "transcription formats require the Whisper specialist") from exc
    return result
