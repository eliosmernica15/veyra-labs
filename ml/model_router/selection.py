"""Evidence-gated selection of already-loaded third-party backends.

Registration or advertised capability is never sufficient. Thresholds are
fixed before comparisons. Scores are comparable only when the caller records
the same benchmark and settings; this module does not manufacture evaluations.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Dict, Iterable, Tuple

# Deliberately conservative examples; a deployment may configure stricter gates.
MIN_SCORES = {"general": 0.60, "coding": 0.70, "mathematics": 0.90,
              "vision": 0.70, "audio": 0.70, "spatial_3d": 0.70}
MIN_SAMPLES = 5
BENCHMARKS = {name: f"veyra-{name}-heldout-v1" for name in MIN_SCORES}


def hardware_fingerprint(hw: Dict[str, Any]) -> str:
    gpu, torch = hw.get("gpu") or {}, hw.get("torch") or {}
    identity = {"ram_bytes": hw.get("ram_bytes"), "cpu_logical_threads": hw.get("cpu_logical_threads"),
                "gpu_available": gpu.get("available"), "gpu_name": gpu.get("name"),
                "gpu_vram_bytes": gpu.get("vram_bytes"), "torch_version": torch.get("version"),
                "cuda_available": torch.get("cuda_available")}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()



def artifact_manifest_sha256(manifest: Dict[str, str]) -> str:
    """Hash every listed artifact name and digest, including all weight shards."""
    if not isinstance(manifest, dict) or not manifest or any(
            not isinstance(k, str) or not isinstance(v, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", v)
            for k, v in manifest.items()):
        raise ValueError("invalid artifact manifest")
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()

def select_measured_backend(intent: str, records: Iterable[Any], backends: Dict[str, Any],
                            hardware: Dict[str, Any] | None = None, *,
                            required_context_tokens: int = 0) -> Tuple[str | None, Dict[str, str]]:
    """Return a candidate ID and exclusion reasons; never auto-load/download.

    Evidence schema in ModelRecord.evaluation_results:
    ``rights_reviewed`` and ``hardware_approved`` booleans; ``capabilities``
    maps intent to {score (0..1), sample_size, benchmark, artifact_sha256,
    revision, settings_sha256, artifact_manifest_sha256}. The approval also
    records hardware_fingerprint and artifact_manifest_sha256. Evidence is
    useful only when tied to the exact pinned artifacts. Human rights/hardware
    approvals remain a deployment responsibility; JSON is not an attestation.
    """
    record_map = {r.model_id: r for r in records}
    excluded: Dict[str, str] = {}
    eligible = []
    if intent not in MIN_SCORES:
        return None, {model_id: "no predeclared threshold for intent" for model_id in backends}
    for model_id, backend in sorted(backends.items()):
        rec = record_map.get(model_id)
        if rec is None:
            excluded[model_id] = "not registered"; continue
        if not getattr(backend, "loaded", False):
            excluded[model_id] = "backend is not loaded"; continue
        if rec.status not in {"validated", "deployed"} or rec.origin != "third-party":
            excluded[model_id] = "not a validated/deployed third-party model"; continue
        if intent not in rec.capabilities:
            excluded[model_id] = "capability is not declared for this intent"; continue
        if not re.fullmatch(r"[0-9a-fA-F]{40}", rec.revision or "") or not re.fullmatch(r"[0-9a-fA-F]{64}", rec.sha256 or ""):
            excluded[model_id] = "missing pinned revision or artifact SHA-256"; continue
        hashes = getattr(backend, "artifact_hashes", {})
        if (not isinstance(hashes, dict) or getattr(backend, "revision", None) != rec.revision or
            getattr(backend, "source_model_id", None) != model_id or
            not any(name.endswith(".safetensors") and digest.lower() == rec.sha256.lower()
                    for name, digest in hashes.items() if isinstance(name, str) and isinstance(digest, str))):
            excluded[model_id] = "loaded backend identity or artifact hash differs from registry"; continue
        if (required_context_tokens < 0 or isinstance(rec.context_length, bool) or not isinstance(rec.context_length, int)
            or rec.context_length <= 0 or rec.context_length < required_context_tokens):
            excluded[model_id] = "insufficient or unknown context capacity"; continue
        try:
            manifest_digest = artifact_manifest_sha256(hashes)
        except ValueError:
            excluded[model_id] = "invalid artifact manifest"; continue
        evidence = rec.evaluation_results or {}
        if not isinstance(evidence, dict):
            excluded[model_id] = "invalid approval evidence"; continue
        if evidence.get("rights_reviewed") is not True or evidence.get("hardware_approved") is not True:
            excluded[model_id] = "rights or hardware approval missing"; continue
        if evidence.get("artifact_manifest_sha256") != manifest_digest:
            excluded[model_id] = "approval does not match the complete artifact manifest"; continue
        if hardware is None or evidence.get("hardware_fingerprint") != hardware_fingerprint(hardware):
            excluded[model_id] = "approval does not match current hardware fingerprint"; continue
        capabilities = evidence.get("capabilities", {})
        metric = capabilities.get(intent, {}) if isinstance(capabilities, dict) else {}
        if not isinstance(metric, dict) or metric.get("benchmark") != BENCHMARKS[intent] or metric.get("artifact_sha256") != rec.sha256 or metric.get("revision") != rec.revision or metric.get("artifact_manifest_sha256") != manifest_digest or not re.fullmatch(r"[0-9a-fA-F]{64}", str(metric.get("settings_sha256", ""))):
            excluded[model_id] = "missing artifact-bound benchmark evidence"; continue
        score, count = metric.get("score"), metric.get("sample_size")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            excluded[model_id] = "invalid benchmark score"; continue
        if isinstance(count, bool) or not isinstance(count, int) or count < MIN_SAMPLES or score < MIN_SCORES[intent]:
            excluded[model_id] = "benchmark below predeclared sample/score threshold"; continue
        eligible.append((float(score), model_id, metric["settings_sha256"]))
    if len({item[2] for item in eligible}) > 1:
        for _, model_id, _ in eligible:
            excluded[model_id] = "benchmark settings differ; scores are not comparable"
        return None, excluded
    # Sort descending score; stable model_id tie break, not publisher popularity.
    eligible.sort(key=lambda item: (-item[0], item[1]))
    return (eligible[0][1] if eligible else None), excluded


# ---------------------------------------------------------------------------
# Backend identity (shared by routed specialists and native Soren releases)
# ---------------------------------------------------------------------------

def backend_manifest(backend: Any) -> Dict[str, str]:
    """Artifact manifest declared by a backend, without loading or downloading.

    Accepts both shapes used in this repository: the registry-facing backend
    (``artifact_hashes`` / ``inspect_artifacts``) and the serving protocol
    (``metadata.artifact_manifest``). Returns an empty dict when the backend
    declares no manifest.
    """
    metadata = getattr(backend, "metadata", None)
    manifest = getattr(metadata, "artifact_manifest", None) if metadata is not None else None
    if manifest:
        return {str(name): str(digest) for name, digest in dict(manifest).items()}
    hashes = getattr(backend, "artifact_hashes", None)
    if isinstance(hashes, dict) and hashes:
        return {str(name): str(digest) for name, digest in hashes.items()}
    inspect_artifacts = getattr(backend, "inspect_artifacts", None)
    if callable(inspect_artifacts):
        inspected = inspect_artifacts()
        if isinstance(inspected, dict):
            return {str(name): str(digest) for name, digest in inspected.items()}
    return {}


def backend_model_id(backend: Any) -> str | None:
    metadata = getattr(backend, "metadata", None)
    model_id = getattr(metadata, "model_id", None) if metadata is not None else None
    return model_id or getattr(backend, "source_model_id", None)


def backend_revision(backend: Any) -> str | None:
    metadata = getattr(backend, "metadata", None)
    revision = getattr(metadata, "revision", None) if metadata is not None else None
    return revision or getattr(backend, "revision", None)


def tokenizer_sha256_from_manifest(manifest: Dict[str, str]) -> str | None:
    for name, digest in sorted(manifest.items()):
        if "tokenizer" in name.lower():
            return digest
    return None


def backend_tokenizer_sha256(backend: Any) -> str | None:
    return tokenizer_sha256_from_manifest(backend_manifest(backend))


def verify_backend_identity(record: Any, backend: Any) -> str | None:
    """Return a rejection reason when ``backend`` is not the registered artifact.

    Checks the registry model ID and revision, the complete artifact-manifest
    digest (against both the release record and any recorded approval), the
    tokenizer hash and, when recorded, the weight SHA-256. ``None`` means the
    candidate backend matches the registry record.
    """
    if backend_model_id(backend) != record.model_id:
        return "backend model id does not match the registry record"
    if backend_revision(backend) != record.revision:
        return "backend revision does not match the registry record"
    try:
        manifest = backend_manifest(backend)
        manifest_digest = artifact_manifest_sha256(manifest)
    except ValueError:
        return "backend artifact manifest is invalid"
    except Exception as exc:  # an unreadable manifest is a rejection, not a crash
        return f"backend artifact manifest could not be read ({type(exc).__name__})"
    if record.artifact_manifest_sha256 and record.artifact_manifest_sha256.lower() != manifest_digest:
        return "artifact manifest hash does not match the registry record"
    evidence = record.evaluation_results if isinstance(record.evaluation_results, dict) else {}
    approved_digest = evidence.get("artifact_manifest_sha256")
    if approved_digest and str(approved_digest).lower() != manifest_digest:
        return "artifact manifest hash does not match the recorded approval"
    if not record.tokenizer_sha256:
        return "registry record has no tokenizer hash"
    tokenizer = tokenizer_sha256_from_manifest(manifest)
    if tokenizer is None or tokenizer.lower() != record.tokenizer_sha256.lower():
        return "tokenizer hash does not match the registry record"
    if record.sha256 and record.sha256.lower() not in {value.lower() for value in manifest.values()}:
        return "weight hash does not match the registry record"
    return None
