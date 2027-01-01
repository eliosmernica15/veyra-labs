#!/usr/bin/env python3
"""GLB import / decimation / image-relief tests (WP68, synthetic data only)."""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from ml.spatial3d.engine import GLTF2Codec, ProceduralMeshFactory
from ml.spatial3d.importers import (
    decimate_scene,
    extract_glb_from_zip,
    image_to_relief,
    import_glb_scene,
    load_scene_from_bytes,
)


def _synthetic_glb() -> bytes:
    mesh = ProceduralMeshFactory.create_box(2.0, 1.0, 1.0, name="synthetic_box")
    return GLTF2Codec.export_glb_bytes([mesh])


def test_glb_roundtrip_import():
    parts = import_glb_scene(_synthetic_glb())
    assert len(parts) == 1
    part = parts[0]
    assert len(part.vertices) == 8
    assert len(part.faces) == 12
    assert part.vertex_colors is not None and part.vertex_colors.shape == (8, 3)


def test_decimation_caps_triangles():
    mesh = ProceduralMeshFactory.create_uv_sphere(radius=1.0, rings=32, sectors=64)
    from ml.spatial3d.importers import ImportedPart

    part = ImportedPart(name="ball", vertices=mesh.vertices, faces=mesh.faces)
    original = len(part.faces)
    preview, report = decimate_scene([part], max_tris=800)
    assert report["original_triangles"] == original
    assert report["preview_triangles"] <= 800
    assert report["preview_triangles"] < original


def test_image_to_relief_from_png_bytes():
    img = Image.new("RGB", (24, 18), (200, 40, 30))
    for x in range(24):
        for y in range(18):
            img.putpixel((x, y), (x * 10 % 256, y * 12 % 256, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    part = image_to_relief(buf.getvalue(), max_grid=24)
    assert part.vertices.shape == (24 * 18, 3)
    assert len(part.faces) == 2 * 23 * 17
    assert part.vertex_colors is not None and part.vertex_colors.shape == (24 * 18, 3)
    heights = part.vertices[:, 1]
    assert heights.max() > heights.min()  # luminance becomes height


def test_zip_glb_extract_and_load(tmp_path):
    glb = _synthetic_glb()
    zpath = tmp_path / "model.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("source/model.glb", glb)
        zf.writestr("textures/readme.txt", "synthetic test only")
    assert extract_glb_from_zip(zpath) == glb
    parts, report = load_scene_from_bytes(zpath.read_bytes(), filename="model.zip")
    assert report["source"] == "glb"
    assert report["triangles"] == 12
    assert len(parts) == 1


def test_load_image_bytes_as_relief():
    img = Image.new("RGB", (10, 8), (10, 200, 90))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    parts, report = load_scene_from_bytes(buf.getvalue(), filename="photo.png")
    assert report["source"] == "image_relief"
    assert len(parts) == 1 and len(parts[0].faces) == 2 * 9 * 7
