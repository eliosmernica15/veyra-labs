#!/usr/bin/env python3
"""Launch the FastAPI backend serving the remotely trained Soren-125M checkpoint.

Registers a temporary (non-persisted to the repo registry) validated record in a
scratch registry under the temp dir, attaches NativeVeyraBackend, sets the
default alias, and serves services.api.main:app on 127.0.0.1:8000.

Checkpoint: eliosmernica15/soren-models soren-125m-v0.1 (free remote CPU training,
60 steps GitHub-hosted runner; weak demo weights by construction - see
docs/SOREN_PROGRESS_REPORT.md). Weights live OUTSIDE the repo checkout.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CKPT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\Users\Admin\AppData\Local\Temp\opencode\soren-verify\soren-125m-v0.1")
WORK = CKPT.parent / "demo-registry"
sys.path.insert(0, str(REPO))

from ml.registry.registry import ModelRecord, ModelRegistry  # noqa: E402
from ml.serving.backends import manifest_sha256  # noqa: E402
from ml.serving.native_veyra import NativeVeyraBackend  # noqa: E402
from services.api import model_service as ms  # noqa: E402
from services.api.main import app  # noqa: E402
import services.api.main as api  # noqa: E402


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    manifest = json.loads((CKPT / "manifest.json").read_text(encoding="utf-8"))["files"]
    weights_sha = manifest["model.safetensors"]["sha256"]
    tok_sha = manifest["tokenizer.json"]["sha256"]
    meta = json.loads((CKPT / "metadata.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    artifact_manifest = {"tokenizer": tok_sha, "weights": weights_sha}
    artifact_sha = manifest_sha256(artifact_manifest)
    assert artifact_sha, "artifact manifest digest missing"

    WORK.mkdir(parents=True, exist_ok=True)
    registry = ModelRegistry(WORK / "models.json", WORK / "transitions.jsonl",
                             alias_path=WORK / "aliases.json")
    record = ModelRecord(
        model_id="soren-125m-v0.1",
        name="Soren",
        publisher="Veyra Labs",
        revision="d931c209a7bf",
        architecture="veyra007",
        architecture_version=cfg["architecture_version"],
        parameter_count=102_258_432,
        active_parameters=99_897_600,
        context_length=int(cfg["context_length"]),
        modalities=["text"],
        license="repo-owner text (README/docs/code); weights license TBD by owner",
        local_path=str(CKPT),
        sha256=weights_sha,
        tokenizer_sha256=tok_sha,
        origin="veyra-native",
        capabilities=["general"],
        status="validated",
        family="soren",
        parameter_count_total=102_258_432,
        parameter_count_active=99_897_600,
        tokenizer_id="soren-bpe-4096",
        training_run_id="github-actions-52026190386",
        dataset_manifest_sha256="bacef27aa1e8cf1507f1072de47f48d6996882d9ecc40aca1df7cda89a177f14",
        source_commit="d931c209a7bf",
        hub_repo="eliosmernica15/soren-models",
        hub_revision="soren-125m-v0.1",
        artifact_manifest_sha256=artifact_sha,
        license_evidence="repo-owner authored text corpus (workflows/free-remote-train)",
        evaluation_report="none - not evaluated (demo weights)",
        known_limitations=[
            "Trained 60 steps on ~0.84MB repo text (free GitHub-hosted CPU run). Weak demo model; expect poor coherence.",
            "Tokenizer vocab 4096 (not 32768): production 32k vocab requires licensed corpus.",
        ],
    )
    registry.register(record)
    registry.aliases.set("default_release", record.model_id, "local demo variance")

    service = ms.ModelService(registry)
    backend = NativeVeyraBackend(
        CKPT,
        record=record,
        tokenizer_path=CKPT / "tokenizer.json",
        release_id=record.model_id,
        license=record.license,
    )
    backend.load()
    service.attach_backend(backend)
    api._model_service = service

    import uvicorn

    print(f"Serving Soren-125M demo on http://127.0.0.1:8000 (checkpoint={CKPT})", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
