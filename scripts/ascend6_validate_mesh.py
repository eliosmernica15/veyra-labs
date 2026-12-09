#!/usr/bin/env python3
"""Reproduce independent checks of one procedural cube, not arbitrary models.

Requires optional local lib3mf, trimesh and Khronos gltf-validator packages;
see docs/ASCEND6_FINAL_REPORT.md. It writes generated test files only under
--output-dir and records missing dependencies as unavailable, not as passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    from ml.spatial3d.engine import cube_mesh
    from ml.spatial3d.exporters import export_3mf, export_glb, export_gltf_json, export_ply

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(".cache/ascend6-mesh-validation"))
    parser.add_argument("--report", type=Path, default=Path("runs/ascend6_mesh_validation.json"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cube = cube_mesh(2)
    files = {"cube.glb": export_glb(cube), "cube.gltf": export_gltf_json(cube).encode(),
             "cube.ply": export_ply(cube).encode(), "cube.3mf": export_3mf(cube)}
    for name, content in files.items():
        (args.output_dir / name).write_bytes(content)
    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "one procedural cube, size 2; not a manufacturing certification",
              "sha256": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()},
              "limitations": ["Welding can merge intentional seams.",
                              "These checks do not establish self-intersection freedom, wall thickness or tolerances."]}

    try:
        import lib3mf
        wrapper = lib3mf.get_wrapper()
        model = wrapper.CreateModel()
        reader = model.QueryReader("3mf")
        reader.ReadFromFile(str(args.output_dir / "cube.3mf"))
        it, meshes = model.GetMeshObjects(), []
        while it.MoveNext():
            m = it.GetCurrentMeshObject()
            meshes.append({"vertices": m.GetVertexCount(), "triangles": m.GetTriangleCount(),
                           "manifold_and_oriented": m.IsManifoldAndOriented()})
        report["lib3mf"] = {"version": version("lib3mf"), "warnings": reader.GetWarningCount(), "meshes": meshes}
    except Exception as exc:
        report["lib3mf"] = {"status": "unavailable_or_failed", "error": f"{type(exc).__name__}: {exc}"}

    try:
        import trimesh
        ply = trimesh.load(args.output_dir / "cube.ply", force="mesh", process=False)
        glb = trimesh.load(args.output_dir / "cube.glb", force="mesh", process=False)
        raw_watertight = bool(glb.is_watertight)
        glb.merge_vertices()
        report["trimesh"] = {"version": version("trimesh"),
            "ply": {"vertices": len(ply.vertices), "faces": len(ply.faces), "volume": float(ply.volume),
                    "watertight": bool(ply.is_watertight), "winding_consistent": bool(ply.is_winding_consistent)},
            "glb": {"raw_watertight": raw_watertight, "welded_vertices": len(glb.vertices),
                    "faces": len(glb.faces), "welded_volume": float(glb.volume),
                    "welded_watertight": bool(glb.is_watertight), "winding_consistent": bool(glb.is_winding_consistent)}}
    except Exception as exc:
        report["trimesh"] = {"status": "unavailable_or_failed", "error": f"{type(exc).__name__}: {exc}"}

    try:
        script = Path(__file__).with_name("ascend6_validate_gltf.cjs")
        proc = subprocess.run(["node", str(script), str(args.output_dir / "cube.gltf"), str(args.output_dir / "cube.glb")],
                              capture_output=True, text=True, timeout=30, check=True)
        report["gltf_validator"] = json.loads(proc.stdout)
    except Exception as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        report["gltf_validator"] = {"status": "unavailable_or_failed", "error": f"{type(exc).__name__}: {detail[:500]}"}

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if any(report[name].get("status") == "unavailable_or_failed" for name in ("lib3mf", "trimesh", "gltf_validator")):
        print("At least one independent validator was unavailable or failed.", file=sys.stderr)
        return 2
    meshes = report["lib3mf"]["meshes"]
    mesh3mf_ok = report["lib3mf"]["warnings"] == 0 and len(meshes) == 1 and meshes[0] == {
        "vertices": 8, "triangles": 12, "manifold_and_oriented": True}
    ply, glb = report["trimesh"]["ply"], report["trimesh"]["glb"]
    geometry_ok = (ply["watertight"] and ply["winding_consistent"] and abs(ply["volume"] - 8) < 1e-6 and
                   glb["welded_watertight"] and glb["winding_consistent"] and abs(glb["welded_volume"] - 8) < 1e-6)
    validated_files = report["gltf_validator"]["files"]
    gltf_ok = (set(validated_files) == {"cube.gltf", "cube.glb"} and
               all(row["errors"] == 0 and row["warnings"] == 0 for row in validated_files.values()))
    return 0 if mesh3mf_ok and geometry_ok and gltf_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
