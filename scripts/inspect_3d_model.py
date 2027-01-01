#!/usr/bin/env python3
"""Inspect a GLB / ZIP-of-GLB / image 3D source and optionally export a
decimated preview GLB (WP68).

Examples:
    python scripts/inspect_3d_model.py C:\\path\\model.zip
    python scripts/inspect_3d_model.py C:\\path\\model.glb --out-glb preview.glb

Prints a JSON report (counts, materials, textures, bounds, decimation).
Nothing in the source archive is executed; GLB parsing is read-only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.spatial3d.engine import GLTF2Codec, PBRMaterialSpec, TriMesh  # noqa: E402
from ml.spatial3d.importers import (  # noqa: E402
    decimate_scene,
    extract_glb_from_zip,
    import_glb_scene,
    inspect_glb_bytes,
    scene_stats,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", help="GLB file, ZIP containing a GLB, or image file")
    ap.add_argument("--out-glb", default="", help="write decimated preview GLB here")
    ap.add_argument("--max-tris", type=int, default=60000, help="preview triangle cap")
    args = ap.parse_args(argv)

    src = Path(args.path)
    if not src.is_file():
        print(json.dumps({"error": f"source not found: {src}"}))
        return 2
    suffix = src.suffix.lower()
    report: dict = {"source_path": str(src), "source_suffix": suffix}
    try:
        if suffix == ".zip":
            glb = extract_glb_from_zip(src)
            report["inspection"] = inspect_glb_bytes(glb)
            parts = import_glb_scene(glb)
        elif suffix == ".glb":
            glb = src.read_bytes()
            report["inspection"] = inspect_glb_bytes(glb)
            parts = import_glb_scene(glb)
        else:
            from ml.spatial3d.importers import image_to_relief

            parts = [image_to_relief(src)]
            report["inspection"] = {"note": "image relief source"}
    except Exception as exc:  # noqa: BLE001 - report honestly
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(json.dumps(report, indent=2))
        return 1

    original = scene_stats(parts)
    preview, dec = decimate_scene(parts, max_tris=int(args.max_tris))
    report["import"] = {**original, **dec}
    if preview:
        allv = np.concatenate([p.vertices for p in preview])
        report["preview_bounds_min"] = [round(float(v), 4) for v in allv.min(axis=0)]
        report["preview_bounds_max"] = [round(float(v), 4) for v in allv.max(axis=0)]

    if args.out_glb:
        meshes: list[TriMesh] = []
        for part in preview:
            if part.vertex_colors is not None and len(part.vertex_colors):
                avg = part.vertex_colors.mean(axis=0) / 255.0
                rgba = (float(avg[0]), float(avg[1]), float(avg[2]), 1.0)
            else:
                rgba = (0.5, 0.5, 0.55, 1.0)
            meshes.append(TriMesh(
                name=part.name or "part",
                vertices=np.asarray(part.vertices, dtype=np.float32),
                faces=np.asarray(part.faces, dtype=np.int32),
                material=PBRMaterialSpec(
                    name=part.material_name or part.name or "imported",
                    base_color_rgba=rgba, metallic=0.3, roughness=0.5,
                ),
            ))
        blob = GLTF2Codec.export_glb_bytes(meshes)
        out = Path(args.out_glb)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(blob)
        report["decimated_glb"] = {"path": str(out), "bytes": len(blob), "parts": len(meshes)}
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
