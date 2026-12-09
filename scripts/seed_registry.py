#!/usr/bin/env python3
"""Seed the model registry from (a) on-disk native checkpoints with real
SHA-256 hashes and (b) the researched foundation/specialist catalog.
Idempotent and non-destructive: existing records are never overwritten."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.foundation.candidates import candidate_records
from ml.registry.registry import ModelRecord, ModelRegistry, _sha256


def seed_native(registry: ModelRegistry) -> list[str]:
    seeded = []
    tok_map = {
        "checkpoint_final.pt": ("veyra-000", "semantic smoke baseline; NOT a capable assistant", "datasets/processed/tokenizer.json"),
    }
    for path in sorted(Path("checkpoints").glob("*.pt")):
        model_id = tok_map.get(path.name, (f"veyra-legacy-{path.stem}", "legacy smoke-series checkpoint", "datasets/processed/tokenizer.json"))[0]
        note = tok_map.get(path.name, (None, "legacy intermediate/smoke checkpoint (vocab 155 series)", None))[1]
        existing = registry.get(model_id)
        if existing:
            # Existing lifecycle, evaluation, provenance and user metadata are authoritative.
            seeded.append(model_id)
            continue
        rec = ModelRecord(
            model_id=model_id, name=f"Veyra native ({path.name})", publisher="Veyra Labs",
            url="https://github.com/eliosmernica15/veyra-labs",
            architecture="decoder-only Transformer (legacy)", architecture_version="veyra-legacy-v1",
            tokenizer="ByteLevel BPE (datasets/processed/tokenizer.json)",
            modalities=["text"], license="project repository license (see repo)",
            weight_format=".pt (torch)", inference_runtime="PyTorch CPU/CUDA",
            fine_tuning_support="instruction tuning pipeline (ml/instruction_tuning)",
            capabilities=["language_modeling (smoke-scale)"],
            status=existing.status if existing else "downloaded",
            local_path=str(path), sha256=_sha256(path),
            file_size_bytes=path.stat().st_size,
            known_limitations=[note, "does not demonstrate reliable coherent generation (see docs)"],
            origin="veyra-native")
        tok = Path("datasets/processed/tokenizer.json")
        if tok.exists():
            rec.tokenizer_sha256 = _sha256(tok)
        registry.register(rec)
        seeded.append(model_id)
    return seeded


def main() -> None:
    registry = ModelRegistry()
    native = seed_native(registry)
    for rec in candidate_records():
        if registry.get(rec.model_id) is None:
            registry.register(rec)
    print("native seeded:", native)
    print("registry summary:", registry.summary())


if __name__ == "__main__":
    main()
