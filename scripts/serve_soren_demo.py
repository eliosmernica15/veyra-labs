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
    training = meta.get("training") or {}
    # Parameter counts are derived from the checkpoint config, never hardcoded:
    # the repo-text checkpoint (vocab 4096, ctx 128) and the production
    # FineMath checkpoint (vocab 32768, ctx 512) have different totals.
    from ml.models.veyra007_008 import Veyra007Config

    _cfg_for_counts = Veyra007Config.from_dict({**cfg, "device": "cpu"})
    parameter_count = int(_cfg_for_counts.param_estimate())
    active_count = int(_cfg_for_counts.active_params_per_token())
    is_production = bool(training.get("corpus_source"))
    run_label = (
        f"Production FineMath run: {training.get('steps', 0)} steps, "
        f"{training.get('tokens', 0)} tokens, cursor {training.get('corpus_cursor_records', 0)} records. "
        "Pretraining only (no SFT yet); expect coherent-ish math/English continuation, not chat."
        if is_production
        else "Repo-text demo run (60 steps). Weak demo model; expect poor coherence."
    )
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
        # The checkpoint's recorded revision is the pinned corpus revision for
        # streamed runs (or the training commit for repo runs); mirror it so
        # the registry record and checkpoint agree by construction.
        revision=str(meta.get("revision") or "unpinned"),
        architecture="veyra007",
        architecture_version=cfg["architecture_version"],
        parameter_count=parameter_count,
        active_parameters=active_count,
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
        parameter_count_total=parameter_count,
        parameter_count_active=active_count,
        tokenizer_id=f"soren-bpe-{cfg['vocab_size']}",
        training_run_id=str(training.get("training_run_id") or "github-actions-free-remote"),
        dataset_manifest_sha256=str(training.get("corpus_sha256") or tok_sha),
        source_commit=str(training.get("source_commit") or meta.get("source_commit") or "remote-run"),
        hub_repo="eliosmernica15/soren-models",
        hub_revision="soren-125m-v0.1",
        artifact_manifest_sha256=artifact_sha,
        license_evidence=str(training.get("license_review_ref") or "repo-owner authored text corpus (workflows/free-remote-train)"),
        evaluation_report="none - not evaluated (demo weights)",
        known_limitations=[
            run_label,
            f"Tokenizer vocab {cfg['vocab_size']}, context {cfg['context_length']}.",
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
