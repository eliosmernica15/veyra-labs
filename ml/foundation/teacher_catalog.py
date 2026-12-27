#!/usr/bin/env python3
"""Pinned teacher catalog for Soren distillation (master plan section 6).

This catalog is metadata only: it grants no download, no compute and no
license. Every entry starts with ``license_verified=False`` and
``rights_review="pending"``; only a recorded human review can change that,
and this module never upgrades those fields by itself. A teacher may only be
used for data generation through :func:`require_approved_teacher`, which
enforces a pinned 40-character revision, a verified license and an approved
rights review.

Qwen models listed here remain independently identifiable third-party
foundations. Their outputs are training data, never proof that Soren has
inherited their capabilities, and their weights are never blended into a
Soren checkpoint.

WP47 addition: ``deepseek-ai/DeepSeek-V4.1-Flash-1214`` is catalogued as a
pinned third-party specialist/teacher *candidate* for remote inference only
(see ``docs/soren/SOREN_LARGE_MODELS.md``). Its 510 GB FP8 weights are never
downloaded by this repository, its custom ``encoding/`` reference code was
never executed, and its weights can never be merged into Soren. The small
Qwen3 entries pinned alongside it remain unverified until a human records a
license/rights review; pinning a revision grants no rights.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


class TeacherNotApproved(RuntimeError):
    """Raised when a teacher is requested without pinned revision and rights review."""


_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass
class TeacherEntry:
    """One pin-able teacher model. All review fields default to unverified."""

    model_id: str
    family: str
    parameter_count: int
    context_length: int
    revision: Optional[str] = None
    license_claimed: str = "unknown"
    license_verified: bool = False
    rights_review: str = "pending"  # pending | approved | rejected
    rights_review_ref: str = ""
    tokenizer_note: str = ""
    hardware_class: str = "unknown"
    intended_use: List[str] = field(default_factory=list)
    known_limitations: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.revision is not None and not _REVISION_RE.fullmatch(self.revision):
            raise ValueError(
                f"teacher revision for {self.model_id!r} must be a full 40-character lowercase commit sha"
            )
        if self.parameter_count <= 0 or self.context_length <= 0:
            raise ValueError("parameter_count and context_length must be positive")
        if self.rights_review not in ("pending", "approved", "rejected"):
            raise ValueError("rights_review must be pending, approved or rejected")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Qwen3-0.6B is the existing repository smoke-test model; its revision is the
# one already pinned in scripts/qwen3_local_smoke.py.
# WP47 (2026-12-27): the Qwen3-1.7B / 4B-Instruct-2507 / 8B revisions and the
# DeepSeek-V4.1-Flash-1214 revision below were fetched from Hugging Face API
# metadata only (https://huggingface.co/api/models/<id>); no weights were
# downloaded. Every entry still starts unverified: pinning is not approval.
# Qwen4-35B-A3B is intentionally left unpinned until a real revision is
# fetched and reviewed.
TEACHER_CATALOG: List[TeacherEntry] = [
    TeacherEntry(
        model_id="Qwen/Qwen3-0.6B",
        family="qwen3",
        parameter_count=600_000_000,
        context_length=32_768,
        revision="c1899de289a04d12100db370d81485cdf75e47ca",
        license_claimed="Apache-2.0 (model card; requires human verification)",
        tokenizer_note="Qwen tokenizer; chat template must be checked before use",
        hardware_class="cpu-feasible",
        intended_use=["loader_compatibility_smoke", "low-cost distillation pilot"],
        known_limitations=["small model; weak teacher for hard reasoning tasks"],
    ),
    TeacherEntry(
        model_id="Qwen/Qwen3-1.7B",
        family="qwen3",
        parameter_count=1_700_000_000,
        context_length=32_768,
        revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        license_claimed="Apache-2.0 (model card; requires human verification)",
        tokenizer_note="Qwen tokenizer; chat template must be checked before use",
        hardware_class="cpu-feasible-quantized",
        intended_use=["distillation", "routed-specialist"],
        known_limitations=[
            "pinned from HF API metadata 2026-12-27; license_verified=False until owner records review",
            "small model; weak teacher for hard reasoning tasks",
        ],
    ),
    TeacherEntry(
        model_id="Qwen/Qwen3-4B-Instruct-2507",
        family="qwen3",
        parameter_count=4_000_000_000,
        context_length=262_144,
        revision="cdbee75f17c01a7cc42f958dc650907174af0554",
        license_claimed="Apache-2.0 (model card; requires human verification)",
        tokenizer_note="Qwen tokenizer; chat template must be checked before use",
        hardware_class="single-gpu",
        intended_use=["distillation", "preference_data", "routed-specialist"],
        known_limitations=[
            "pinned from HF API metadata 2026-12-27; license_verified=False until owner records review",
            "long context must be bounded per request",
        ],
    ),
    TeacherEntry(
        model_id="Qwen/Qwen3-8B",
        family="qwen3",
        parameter_count=8_000_000_000,
        context_length=40_960,
        revision="b968826d9c46dd6066d109eabc6255188de91218",
        license_claimed="Apache-2.0 (model card; requires human verification)",
        tokenizer_note="Qwen tokenizer (max_position_embeddings=40960 per config.json); chat template must be checked before use",
        hardware_class="single-gpu",
        intended_use=["distillation", "routed-specialist"],
        known_limitations=[
            "pinned from HF API metadata 2026-12-27; license_verified=False until owner records review",
            "~16 GB BF16 weights; free-tier runnable only quantized or on a small GPU",
        ],
    ),
    TeacherEntry(
        model_id="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        family="deepseek_v41",
        parameter_count=763_205_315_794,
        context_length=1_048_576,
        revision="1589ebaad349c28fa53ee02584ff0b48c1728522",
        license_claimed="MIT (model card / HF tag license:mit at research time; requires human verification)",
        tokenizer_note=(
            "DeepSeek tokenizer: bos <｜begin▁of▁sentence｜>, eos/pad "
            "<｜end▁of▁sentence｜> (tokenizer_config.json, model_max_length=1048576). "
            "Custom chat template ported from encoding/ in the model repo; see "
            "ml/foundation/deepseek_encoding_notes.py (documentation only; the "
            "reference code was NOT executed and any adapter requires owner review)."
        ),
        hardware_class="multi-node-GPU",
        intended_use=[
            "routed-specialist (remote inference only)",
            "distillation-teacher (remote API only)",
        ],
        known_limitations=[
            "510 GB FP8/E4M3+I8 safetensors in 48 shards (HF API metadata); cannot be downloaded or run on free tiers",
            "763B total parameters (MoE); requires a multi-node GPU FP8 deployment - remote inference only, never local load in this repo",
            "custom deepseek_v41 architecture; encoding/ reference implementation must be reviewed by the owner before any adapter is written - it was NOT executed here",
            "weights cannot be merged into or blended with Soren weights; capability transfer is only via distillation data or routing to a paid remote endpoint",
            "MIT license is claimed on the model card at research time; license_verified=False and rights_review='pending' until the owner records a review",
            "pinned revision fetched from HF API metadata on 2026-12-27; re-verify revision and license before any use",
        ],
    ),
    TeacherEntry(
        model_id="Qwen/Qwen4-35B-A3B",
        family="qwen4",
        parameter_count=35_000_000_000,
        context_length=262_144,
        license_claimed="Apache-2.0 (model card at research time; requires human verification)",
        hardware_class="multi-gpu",
        intended_use=["distillation"],
        known_limitations=["revision not pinned yet", "custom code/tokenizer review required before load"],
    ),
]


def get_teacher(model_id: str) -> TeacherEntry:
    """Return the catalog entry for ``model_id`` (raises KeyError when absent)."""
    for entry in TEACHER_CATALOG:
        if entry.model_id == model_id:
            return entry
    raise KeyError(f"teacher {model_id!r} is not in the catalog")


def approved_teachers() -> List[TeacherEntry]:
    """Teachers with a pinned revision, verified license and approved rights review."""
    return [
        entry
        for entry in TEACHER_CATALOG
        if entry.revision and entry.license_verified and entry.rights_review == "approved"
    ]


def require_approved_teacher(model_id: str) -> TeacherEntry:
    """Return the teacher only if it is pinned and rights-approved; otherwise refuse."""
    entry = get_teacher(model_id)
    problems = []
    if not entry.revision:
        problems.append("revision is not pinned to a full commit sha")
    if not entry.license_verified:
        problems.append("license has not been verified by a human review")
    if entry.rights_review != "approved":
        problems.append(f"rights review is {entry.rights_review!r}, not 'approved'")
    if problems:
        raise TeacherNotApproved(f"teacher {model_id!r} is not approved for use: " + "; ".join(problems))
    return entry


def validate_teacher_generation_record(record: Dict[str, Any]) -> List[str]:
    """Validate a teacher-generation provenance record; return a list of problems.

    Required fields: teacher_model_id, teacher_revision (40-hex), prompt_id,
    prompt_sha256, generation_params, created_utc, output_sha256, license_review_ref,
    filter_decision. This is used before any demonstration can enter a
    distillation dataset manifest.
    """
    problems: List[str] = []
    required = (
        "teacher_model_id",
        "teacher_revision",
        "prompt_id",
        "prompt_sha256",
        "generation_params",
        "created_utc",
        "output_sha256",
        "license_review_ref",
        "filter_decision",
    )
    for name in required:
        if not record.get(name):
            problems.append(f"missing {name}")
    revision = record.get("teacher_revision")
    if revision and not _REVISION_RE.fullmatch(str(revision)):
        problems.append("teacher_revision must be a full 40-character lowercase commit sha")
    for name in ("prompt_sha256", "output_sha256"):
        value = record.get(name)
        if value and not re.fullmatch(r"[0-9a-f]{64}", str(value)):
            problems.append(f"{name} must be 64 lowercase hex characters")
    decision = record.get("filter_decision")
    if decision and decision not in ("kept", "rejected"):
        problems.append("filter_decision must be 'kept' or 'rejected'")
    return problems
