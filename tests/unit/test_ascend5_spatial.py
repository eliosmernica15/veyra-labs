#!/usr/bin/env python3
"""ASCEND-5 §5.8: deterministic spatial math — meshes verify exactly."""
import math

import pytest

from ml.spatial3d.engine import (
    Matrix4, Quaternion, Vec3, blender_script, cadquery_script, cube_mesh,
    cylinder_mesh, export_obj, export_stl, mesh_report, parse_obj, sphere_mesh,
    torus_mesh, SceneGraph,
)


def test_vector_and_quaternion_math():
    assert Vec3(1, 0, 0).cross(Vec3(0, 1, 0)).z == 1.0
    assert abs(Vec3(3, 4, 0).length() - 5.0) < 1e-12
    q = Quaternion.from_axis_angle(Vec3(0, 0, 1), math.pi / 2)
    rotated = q.rotate(Vec3(1, 0, 0))
    assert abs(rotated.x) < 1e-9 and abs(rotated.y - 1.0) < 1e-9


def test_cube_volume_watertight_area():
    cube = cube_mesh(2.0)
    assert cube.volume() == pytest.approx(8.0)
    assert cube.surface_area() == pytest.approx(24.0)
    assert cube.is_watertight() is True


def test_sphere_volume_approaches_analytic():
    sphere = sphere_mesh(1.0, segments=32, rings=24)
    assert sphere.is_watertight() is True
    assert sphere.volume() == pytest.approx(4.18879, rel=0.02)  # 4/3*pi


def test_cylinder_and_torus_reports():
    assert cylinder_mesh().volume() == pytest.approx(math.pi * 0.25, rel=0.05)
    report = mesh_report(torus_mesh())
    assert report["watertight"] is True and report["triangles"] > 0


def test_obj_round_trip_and_stl_export():
    cube = cube_mesh(1.5)
    parsed = parse_obj(export_obj(cube))
    assert len(parsed.vertices) == len(cube.vertices)
    assert parsed.volume() == pytest.approx(cube.volume(), abs=1e-4)
    stl = export_stl(cube)
    assert stl.startswith("solid") and "facet normal" in stl


def test_scene_graph_world_transform():
    graph = SceneGraph()
    graph.add_node("root", transform=Matrix4.translation(Vec3(10, 0, 0)))
    graph.add_node("child", mesh=cube_mesh(1.0), transform=Matrix4.translation(Vec3(0, 2, 0)), parent="root")
    world = graph.world_mesh("child")
    lo, hi = world.bounds()
    assert hi.x == pytest.approx(10.5) and hi.y == pytest.approx(2.5)


def test_generated_blender_and_cadquery_scripts():
    script = blender_script(cube_mesh(1.0))
    assert "bpy.data.meshes.new" in script and "Veyra mesh created" in script
    cq = cadquery_script("box", 10.0)
    assert "cq.Workplane" in cq and "exporters.export" in cq
