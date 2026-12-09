from copy import deepcopy

from scripts.ascend6_verify import verification_exit_code


def _passing():
    return {"autonomous_execution": False,
            "math_tool_assisted": {"n": 20, "correct": 20},
            "cube_roundtrips": {name: {"valid": True, "volume": 8.0} for name in ("ply", "glb_welded", "3mf")},
            "sandbox_probe": {"status": "completed"},
            "symbolic_derivative": {"status": "success", "result": "2*x + 3"},
            "coding_reference_solutions_not_model_generation": {"passed": 5, "n": 5}}


def test_verifier_exit_code_distinguishes_failures_from_unavailability():
    report = _passing()
    assert verification_exit_code(report) == 0
    bad = deepcopy(report)
    bad["autonomous_execution"] = True
    assert verification_exit_code(bad) == 1
    bad = deepcopy(report)
    bad["math_tool_assisted"]["correct"] = 19
    assert verification_exit_code(bad) == 1
    unavailable = deepcopy(report)
    unavailable["sandbox_probe"]["status"] = "unavailable"
    unavailable["coding_reference_solutions_not_model_generation"]["passed"] = 0
    assert verification_exit_code(unavailable) == 2
    failed_cas = deepcopy(report)
    failed_cas["symbolic_derivative"]["status"] = "failed"
    assert verification_exit_code(failed_cas) == 1
    wrong_result = deepcopy(report)
    wrong_result["symbolic_derivative"]["result"] = "unexpected result"
    assert verification_exit_code(wrong_result) == 1
    no_meshes = deepcopy(report)
    no_meshes["cube_roundtrips"] = {}
    assert verification_exit_code(no_meshes) == 1
