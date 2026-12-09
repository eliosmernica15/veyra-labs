"""Spatial / 3D intelligence: exact geometry math is a tool, not a claim
that the text model visually understands 3D (ASCEND-5 §5.8)."""
from ml.spatial3d.engine import (
    Vec3, Quaternion, Matrix4, Mesh, SceneGraph,
    cube_mesh, sphere_mesh, cylinder_mesh, torus_mesh,
    export_obj, export_stl, parse_obj, mesh_report,
    blender_script, cadquery_script,
)

__all__ = [
    "Vec3", "Quaternion", "Matrix4", "Mesh", "SceneGraph",
    "cube_mesh", "sphere_mesh", "cylinder_mesh", "torus_mesh",
    "export_obj", "export_stl", "parse_obj", "mesh_report",
    "blender_script", "cadquery_script",
]
