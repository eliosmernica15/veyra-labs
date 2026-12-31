#!/usr/bin/env python3
"""Colored procedural 3D objects (WP66): builders + router detection."""
from __future__ import annotations

import pytest

from ml.model_router.router import ModelRouter, classify_intent
from ml.spatial3d.engine import (
    OBJECT_BUILDERS,
    build_car,
    build_object_scene,
    color_for_word,
    cone_mesh,
    prism_mesh,
    scene_report,
)


@pytest.mark.parametrize("name", sorted(OBJECT_BUILDERS))
def test_every_object_is_watertight_and_colored(name):
    parts = build_object_scene(name)
    report = scene_report(parts)
    assert report["part_count"] >= 4
    assert report["total_triangles"] > 0
    assert report["all_watertight_parts"], (name, report["parts"])
    for part in parts:
        assert part.color_hex.startswith("#") and len(part.color_hex) == 7


def test_car_color_word_applied():
    blue = build_car(color_for_word("blue", (0.85, 0.12, 0.12)))
    body = next(p for p in blue if p.name == "body")
    assert body.color_hex == "#2659e6"
    assert build_object_scene("car", "green")[0].color_hex == "#26a640"
    assert build_object_scene("car", "")[0].color_hex == "#d91f1f"  # default red


def test_cone_and_prism_watertight():
    from ml.spatial3d.engine import mesh_report

    for mesh in (cone_mesh(), prism_mesh()):
        rep = mesh_report(mesh)
        assert rep["watertight"], (mesh.name, rep)
        assert rep["triangles"] > 0


@pytest.mark.parametrize("prompt,name", [
    ("Generate a 3D car in blue", "car"),
    ("Make a house model", "house"),
    ("Create a rocket 3D model", "rocket"),
    ("Build a tree in 3D", "tree"),
])
def test_router_detects_object_requests(prompt, name):
    assert classify_intent(prompt) == "spatial_3d"
    routed = ModelRouter().answer(prompt)
    result = routed["result"]
    assert result["status"] == "success"
    assert result["object"] == name
    assert result["geometry"]["parts"], "expected colored geometry parts"
    assert all("color_hex" in p for p in result["geometry"]["parts"])


def test_router_colored_car_report():
    routed = ModelRouter().answer("Generate a blue car 3D model")
    result = routed["result"]
    assert result["color_word"] == "blue"
    assert result["validation"]["part_count"] >= 8
    assert result["validation"]["all_watertight_parts"]
