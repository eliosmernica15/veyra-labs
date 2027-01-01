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


def test_crazy_detail_part_counts():
    from ml.spatial3d.engine import build_car, build_house, build_lamp, build_rocket, build_table

    car_names = {p.name for p in build_car()}
    assert {"grille", "spoiler", "antenna", "plate_front"} <= car_names
    assert sum(1 for n in car_names if n.startswith("hub_")) == 4
    assert sum(1 for n in car_names if n.startswith("mirror")) == 4
    assert sum(1 for n in car_names if n.startswith("exhaust")) == 2
    assert len(build_car()) >= 25

    rocket_names = {p.name for p in build_rocket()}
    assert {"band_0", "band_1", "porthole_ring", "nozzle", "flame_core"} <= rocket_names
    assert sum(1 for n in rocket_names if n.startswith("booster")) == 4
    assert sum(1 for n in rocket_names if n.startswith("rivet")) == 16
    assert len(build_rocket()) >= 25

    house_names = {p.name for p in build_house()}
    assert {"ridge_beam", "door_step", "mailbox", "foundation"} <= house_names
    assert sum(1 for n in house_names if n.startswith("path_")) == 3
    assert len(build_house()) >= 15

    table_names = {p.name for p in build_table()}
    assert {"lower_shelf", "mug", "vase", "book_cover"} <= table_names
    lamp_names = {p.name for p in build_lamp()}
    assert {"shade_rim", "finial", "chain_0", "chain_4"} <= lamp_names


def test_procedural_textures_deterministic_and_sized(tmp_path):
    import numpy as np

    from ml.spatial3d.engine import (
        TEXTURE_4K_SIZE,
        TEXTURE_KINDS,
        color_gradient_stops,
        generate_texture_png,
        make_texture_array,
        texture_tint,
    )

    assert TEXTURE_4K_SIZE == 4096
    for kind in TEXTURE_KINDS:
        a = make_texture_array(kind, size=128)
        b = make_texture_array(kind, size=128)
        assert a.shape == (128, 128, 3) and a.dtype == np.uint8
        assert np.array_equal(a, b), kind  # deterministic per kind

    stats = generate_texture_png("wood", tmp_path / "wood_4k.png", size=256)
    assert stats["kind"] == "wood" and stats["width"] == 256 and stats["height"] == 256
    assert (tmp_path / "wood_4k.png").stat().st_size > 1000

    coords = [[0.0, 0.5, 0.0], [1.0, 1.5, 0.3], [-0.5, 2.0, 0.1]]
    tints = texture_tint("foliage_0", coords)
    assert len(tints) == 3 and all(0.5 <= t <= 1.2 for t in tints)
    stops = color_gradient_stops((0.85, 0.12, 0.12))
    assert len(stops) == 5 and stops[0][1].startswith("#") and stops[-1][0] == 1.0
