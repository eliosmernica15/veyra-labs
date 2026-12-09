#!/usr/bin/env python3
"""ASCEND-5 §11/§19: transparent routing and registry lifecycle discipline."""
import pytest

from ml.model_router.router import ModelRouter, classify_intent
from ml.registry.registry import ModelRecord, ModelRegistry


def test_intent_classification():
    assert classify_intent("What is 12 * 13?") == "mathematics"
    assert classify_intent("Write a Python function to sort a list") == "coding"
    assert classify_intent("Generate a 3D cube mesh for Blender") == "spatial_3d"
    assert classify_intent("Research evidence about attention mechanisms") == "research"


def test_math_routes_to_tool_not_sampler():
    router = ModelRouter()
    plan = router.plan("What is 847 x 936?")
    assert plan.primary == "veyra-math-tool"
    answer = router.answer("What is 847 x 936?")
    assert answer["answer"] == "792792"
    assert "tool-assisted" in answer["route"]["provenance"]


def test_registry_lifecycle_transitions():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        reg = ModelRegistry(Path(td) / "models.json", Path(td) / "audit.jsonl")
        reg.register(ModelRecord(model_id="m1", name="M1", status="discovered"))
        reg.transition("m1", "under_review", "started review")
        reg.transition("m1", "rights_approved", "license ok")
        with pytest.raises(ValueError):
            reg.transition("m1", "deployed")  # cannot skip stages
        reg.transition("m1", "technically_compatible")
        reg.transition("m1", "download_approved")
        reg.transition("m1", "downloaded")
        assert reg.get("m1").status == "downloaded"
        assert reg.summary()["total"] == 1


def test_registry_seeded_lineage_present():
    reg = ModelRegistry()
    if reg.summary()["total"] == 0:
        pytest.skip("registry not seeded in this checkout (run scripts/seed_registry.py)")
    origins = {r.origin for r in reg.list_models()}
    assert "veyra-native" in origins and "third-party" in origins
    gpt = reg.get("openai/gpt-oss-20b")
    assert gpt is not None and gpt.origin == "third-party"  # never relabelled as native


def test_foundation_feasibility_is_honest_on_small_hardware():
    from ml.foundation.candidates import evaluate_candidates, FOUNDATION_CANDIDATES
    evaluated = evaluate_candidates(FOUNDATION_CANDIDATES)
    big = next(e for e in evaluated if e["model_id"] == "openai/gpt-oss-120b")
    assert big["feasibility"]["verdict"] != "feasible"
    assert big["license_verified"] is False  # catalog never self-verifies licenses
