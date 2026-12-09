#!/usr/bin/env python3
"""ASCEND-5: sandboxed code execution, MCP tools, distillation gates."""
import pytest

from agent.mcp.server import VeyraMCPServer
from ml.distillation.distillation import DistillationDataset, TeacherRecord
from ml.tools.code_engine import CodeEngine, run_python_sandboxed


def test_sandbox_executes_and_isolates_env():
    result = run_python_sandboxed("def add(a, b):\n    return a + b\n",
                                  test_code="assert add(2, 3) == 5")
    if result["status"] == "unavailable":
        pytest.skip("kernel namespace isolation is unavailable; execution correctly failed closed")
    assert result["status"] == "completed" and result["test_pass"] is True
    leak = run_python_sandboxed("import os\nprint(os.environ.get('VEYRA_API_KEY'))")
    assert "None" in leak["stdout"]  # scrubbed env: host secrets never reach child


def test_sandbox_timeout_and_syntax_error():
    slow = run_python_sandboxed("import time\ntime.sleep(5)", timeout_seconds=1)
    if slow["status"] == "unavailable":
        pytest.skip("kernel namespace isolation is unavailable; execution correctly failed closed")
    assert slow["status"] == "timeout" and slow["timeout"] is True
    bad = run_python_sandboxed("def broken(:\n pass")
    assert bad["syntax_ok"] is False


def test_reproduction_first_debugger():
    engine = CodeEngine()
    result = engine.reproduction_first_debug(
        buggy_code="def add(a, b):\n    return a - b\n",
        fixed_code="def add(a, b):\n    return a + b\n",
        test_code="assert add(2, 3) == 5\nassert add(10, -4) == 6\n")
    if result["before"]["status"] == "unavailable":
        pytest.skip("kernel namespace isolation is unavailable; execution correctly failed closed")
    assert result["bug_reproduced_before_patch"] is True
    assert result["tests_pass_after_patch"] is True
    assert result["verified"] is True


def test_mcp_tools_list_and_call_with_validation():
    server = VeyraMCPServer()
    listed = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert "veyra.math_solve" in names
    called = server.call_tool("veyra.math_solve", {"text": "847 * 936"})
    assert called["structuredContent"]["answer"] == "792792"
    missing = server.call_tool("veyra.math_solve", {})
    assert missing["isError"] is True
    unknown = server.handle({"jsonrpc": "2.0", "id": 9, "method": "nope"})
    assert unknown["error"]["code"] == -32601


def test_distillation_license_and_verifier_gates():
    ds = DistillationDataset()
    unverified = TeacherRecord(prompt="What is 2 * 3?", teacher_id="t1", teacher_revision="r1",
                               answer="6", license="Apache-2.0", rights_verified=False, kind="math")
    assert ds.consider(unverified)["status"] == "rejected"
    wrong = TeacherRecord(prompt="What is 2 * 3?", teacher_id="t1", teacher_revision="r1",
                          answer="7", license="Apache-2.0", rights_verified=True, kind="math")
    assert ds.consider(wrong)["status"] == "rejected"  # verifier catches wrong math
    right = TeacherRecord(prompt="What is 2 * 3?", teacher_id="t1", teacher_revision="r1",
                          answer="6", license="Apache-2.0", rights_verified=True, kind="math")
    assert ds.consider(right)["status"] == "accepted"
    assert ds.summary()["accepted"] == 1


def test_distillation_multi_teacher_picks_verified_best():
    ds = DistillationDataset()
    a = TeacherRecord(prompt="What is 4 * 5?", teacher_id="bad", teacher_revision="r1",
                      answer="21", license="MIT", rights_verified=True, kind="math")
    b = TeacherRecord(prompt="What is 4 * 5?", teacher_id="good", teacher_revision="r2",
                      answer="20", license="MIT", rights_verified=True, kind="math")
    from ml.distillation.distillation import verify_math_answer
    scores = {0: verify_math_answer(a.prompt, a.answer), 1: verify_math_answer(b.prompt, b.answer)}
    ds.consider_many_scored([a, b], scores)
    assert ds.accepted and ds.accepted[0]["answer"] == "20"
