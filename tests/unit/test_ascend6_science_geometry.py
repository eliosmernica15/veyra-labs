"""Numerical, CAS and geometry regressions; verification scopes stay explicit."""
import json
import math

import pytest

from agent.orchestrator.verification import verify_fraction_result, verify_mesh_result
from ml.cad.parametric import analytic_volume, build_cad, generate_cadquery_script
from ml.spatial3d.engine import Vec3, cube_mesh, cylinder_mesh, sphere_mesh, torus_mesh, mesh_report
from ml.spatial3d.exporters import export_3mf, export_glb, export_gltf_json, export_ply, parse_3mf, parse_glb, parse_ply
from ml.spatial3d.geometry_ops import extrude_polygon, mesh_from_sdf, sdf_sphere, subdivide_loop, validate_mesh
from ml.tools.math_engine import MathEngine, MathError, safe_evaluate
from ml.tools.science_engine import ScienceEngine, ScienceError


def test_trig_units_and_no_false_independent_verification():
    s = ScienceEngine()
    assert s.solve("sin 30 degrees")["result"] == pytest.approx(.5)
    assert s.solve("sin(1)")["result"] == pytest.approx(math.sin(1))
    with pytest.raises(ScienceError):
        s.trig("tan", 90)
    result = MathEngine().calculate("sin(1)")
    assert result["verified"] is None and result["result_exact_fraction"] is None
    assert MathEngine().calculate("0.00000000000001 + 0.5")["result_exact_fraction"] == "50000000000001/100000000000000"


def test_science_units_inequalities_and_numerical_limits():
    s = ScienceEngine()
    assert s.convert_units(100, "km/h", "m/s")["result"] == pytest.approx(27.7777777778)
    with pytest.raises(ScienceError):
        s.convert_units(1, "kg", "m")
    with pytest.raises(ScienceError):
        s.distance_2d([1], [2, 3])
    assert s.solve_inequality_linear(-2, 6, 10, "<")["result"] == {"bound": -2.0, "effective_op": ">"}
    assert s.solve_inequality_linear(0, 1, 2, "<")["result"]["all_x"] is True
    numerical = s.ode_rk4("y", 0, 1, 1, steps=50)
    assert numerical["result"]["y"] == pytest.approx(math.e, rel=1e-8)
    assert numerical["verified"] is None and numerical["result"]["error_estimate"] >= 0
    minimum = s.minimize_scalar("(x-2)**2", -10, 10)
    assert minimum["result"]["x"] == pytest.approx(2, abs=1e-6)
    assert "unimodal" in minimum["assumption"] and minimum["verified"] is None
    assert s.formal_check("z3", "1=1")["verified"] is False
    with pytest.raises(ScienceError):
        s.ode_rk4("y", 0, 1, 1, steps=5001)


def test_ast_rejects_code_and_excessive_powers():
    for bad in ("__import__('os').system('id')", "open('/etc/passwd').read()", "2**999999", "(10**99)**10"):
        with pytest.raises(MathError):
            safe_evaluate(bad)


def test_symbolic_timeout_fails_closed(monkeypatch):
    from ml.tools import sandbox
    monkeypatch.setattr(sandbox, "run_isolated_python", lambda *a, **k: {
        "status": "timeout", "stdout": "", "stderr": "", "output_truncated": False})
    with pytest.raises(MathError, match="resource limit"):
        MathEngine().integral("sin(x)")


def test_symbolic_adversarial_input_is_not_executed(tmp_path):
    path = tmp_path / "marker"
    expression = f"__import__('pathlib').Path({str(path)!r}).touch()"
    try:
        MathEngine().derivative(expression)
    except MathError as exc:
        assert "unavailable" in str(exc) or "No module named 'sympy'" in str(exc) or "unsupported symbolic syntax" in str(exc)
    else:
        pytest.fail("arbitrary Python in a symbolic expression was accepted")
    assert not path.exists()


def test_fraction_verifier_rejects_altered_result():
    result = MathEngine().calculate("847 * 936")
    assert verify_fraction_result(result)["verified"] is True
    result["answer"] = "1"
    assert verify_fraction_result(result)["verified"] is False
    result["answer"] = "792792"
    result["result"] = 1
    assert verify_fraction_result(result)["verified"] is False
    assert verify_fraction_result(MathEngine().calculate("sin(1)"))["verified"] is False


@pytest.mark.parametrize("make", [cube_mesh, sphere_mesh, cylinder_mesh, torus_mesh])
def test_mesh_checks_and_independent_verifier_detect_tampering(make):
    mesh = make()
    validation = validate_mesh(mesh)
    assert validation["valid"] and validation["signed_volume"] > 0
    data = {"geometry": {"vertices": [v.to_list() for v in mesh.vertices],
                         "triangles": [list(t) for t in mesh.triangulated_faces()]},
            "report": mesh_report(mesh)}
    assert verify_mesh_result(data)["verified"] is True
    data["geometry"]["triangles"].pop()
    assert verify_mesh_result(data)["verified"] is False


def test_mesh_roundtrip_exports_and_subdivision():
    cube = cube_mesh(2)
    for loaded in (parse_ply(export_ply(cube)), parse_glb(export_glb(cube), weld=True), parse_3mf(export_3mf(cube))):
        report = validate_mesh(loaded)
        assert report["valid"] and report["volume"] == pytest.approx(8, rel=1e-6)
    gltf = json.loads(export_gltf_json(cube))
    assert gltf["asset"]["version"] == "2.0" and gltf["buffers"][0]["uri"].startswith("data:")
    assert [v["target"] for v in gltf["bufferViews"]] == [34962, 34962, 34963]
    assert export_3mf(cube) == export_3mf(cube)  # deterministic package metadata
    assert validate_mesh(subdivide_loop(cube))["valid"]
    assert validate_mesh(extrude_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], 1))["volume"] == pytest.approx(1)
    with pytest.raises(ValueError):
        extrude_polygon([(0, 0), (1, 0), (.4, .4), (1, 1), (0, 1)], 1)


def test_sdf_sphere_approximate_volume_and_closed_surface():
    mesh = mesh_from_sdf(sdf_sphere(Vec3(), 1), Vec3(-1.2, -1.2, -1.2), Vec3(1.2, 1.2, 1.2), resolution=12)
    report = validate_mesh(mesh)
    assert report["valid"] and report["volume"] == pytest.approx(4 * math.pi / 3, rel=.05)


def test_cad_is_explicit_when_kernel_unavailable(monkeypatch):
    import ml.tools.code_engine as code_engine
    monkeypatch.setattr(code_engine, "run_python_sandboxed", lambda *a, **k: {
        "status": "unavailable", "stderr": "test", "stdout": ""})
    result = build_cad("box", {"length": 3, "width": 2, "height": 1})
    assert result["status"] == "pending" and result["step_exported"] is False
    assert result["analytic_volume_mm3"] == 6
    assert "cq.Workplane" in generate_cadquery_script("box", result["parameters_mm"])
    with pytest.raises(ValueError):
        analytic_volume("rounded_plate", {"length": 4, "width": 4, "thickness": 1, "corner_radius": 3})


def test_bounded_matrix_elimination_is_not_host_sympy():
    engine = MathEngine()
    result = engine.matrix_ops([[1, 2], [3, 4]])
    assert result["result"]["determinant"] == "-2" and result["result"]["rank"] == 2
    assert result["verified"] is None and "rational" in result["provenance"]
    assert engine.matrix_ops([[2, 4], [1, 2]])["result"]["determinant"] == "0"
    rectangular = engine.matrix_ops([[0, 1, 0], [1, 0, 2]])["result"]
    assert rectangular["rank"] == 2 and rectangular["determinant"] is None
    assert engine.matrix_ops([[0.1, 0], [0, 0.2]])["result"]["determinant"] == "1/50"
    for bad in ([], [[1], [1, 2]], [[True]], [[1e-200]], [[float("nan")]], [[1] * 17]):
        with pytest.raises(MathError):
            engine.matrix_ops(bad)


def test_seeded_matrix_rank_and_determinant_against_sympy():
    import random
    sympy = pytest.importorskip("sympy")  # independent reference; not used by the implementation
    random_source, engine = random.Random(9821), MathEngine()
    for n in range(1, 7):
        for m in range(1, 7):
            for _ in range(12):
                matrix = [[random_source.randint(-5, 5) for _ in range(m)] for _ in range(n)]
                actual, expected = engine.matrix_ops(matrix)["result"], sympy.Matrix(matrix)
                assert actual["rank"] == expected.rank()
                if n == m:
                    assert actual["determinant"] == str(expected.det())


def test_exact_display_preserves_large_integers_decimal_literals_and_fractions():
    engine = MathEngine()
    large = engine.calculate("100000000000000001 * 3")
    assert large["answer"] == "300000000000000003"
    assert large["result_exact_fraction"] == "300000000000000003"
    assert verify_fraction_result(large)["verified"] is True
    decimal = engine.calculate("1.234567890123456789 + 0.1")
    assert decimal["result_exact_fraction"] == "1334567890123456789/1000000000000000000"
    assert verify_fraction_result(decimal)["verified"] is True
    fraction = engine.calculate("1/3 + 1/6")
    assert fraction["answer"].startswith("1/2 (")
    assert verify_fraction_result(fraction)["verified"] is True
    fraction["answer"] = "1/2 (= 0.9)"
    assert verify_fraction_result(fraction)["verified"] is False
    floating_probability = engine.probability(.4, .8)
    assert floating_probability["verified"] is None and floating_probability["result_exact_fraction"] is None
    assert engine.probability(3, 12)["verified"] is True


def test_algebra_rejects_nonfinite_and_extreme_coefficients():
    engine = MathEngine()
    for coefficient in (float("inf"), float("nan"), 1e100, 1e-100, True):
        with pytest.raises(MathError):
            engine.solve_linear(coefficient, 1)
        with pytest.raises(MathError):
            engine.solve_quadratic(1, coefficient, 1)


def test_underflowing_float_is_not_verified_as_exact_zero():
    result = MathEngine().calculate("1e-1000 + 0")
    assert result["result"] == 0 and result["verified"] is False
    assert result["result_exact_fraction"] != "0"
    assert verify_fraction_result(result)["verified"] is False
