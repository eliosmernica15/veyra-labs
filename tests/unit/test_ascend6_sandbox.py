"""Adversarial regression tests for fail-closed local isolation.

These exercises are limited probes, not a kernel security audit or a claim
that Linux namespaces are a sufficient multi-tenant boundary.
"""
import json
import os
import subprocess
import uuid

import pytest

from ml.tools import sandbox
from ml.tools.code_engine import CodeEngine, run_python_sandboxed


@pytest.fixture(scope="module")
def namespace_available():
    probe = sandbox.run_isolated_python("print('namespace-ready')", timeout_seconds=3)
    if probe["status"] == "unavailable":
        if os.environ.get("VEYRA_TEST_REQUIRE_ISOLATION") == "1":
            pytest.fail("this verification environment requires a working isolated runtime")
        pytest.skip("kernel namespaces unavailable; sandbox correctly failed closed")
    assert probe["status"] == "completed" and "namespace-ready" in probe["stdout"]
    return True


def test_unavailable_sandbox_never_executes(tmp_path, monkeypatch):
    marker = tmp_path / "outside-sandbox"
    monkeypatch.setattr(sandbox, "_support_problem", lambda: "test isolation unavailable")
    result = sandbox.run_isolated_python(f"open({str(marker)!r},'w').write('bad')")
    assert result["status"] == "unavailable" and not marker.exists()
    debug = CodeEngine().reproduction_first_debug("pass", "pass", "assert True")
    assert debug["verified"] is False and debug["bug_reproduced_before_patch"] is False


def test_setup_exit_127_is_unavailable_and_never_runs_code(namespace_available, tmp_path, monkeypatch):
    marker = tmp_path / "must-not-run"
    # Exercise the real setup chain, but replace only its Python executable
    # with a nonexistent one. The previous launcher emitted READY before this
    # exec, incorrectly classifying the failure as a user's runtime error.
    original = "/usr/bin/python3 -I -B"
    assert original in sandbox._LAUNCH
    monkeypatch.setattr(sandbox, "_LAUNCH", sandbox._LAUNCH.replace(original, "/usr/bin/veyra-missing-python -I -B"))
    result = sandbox.run_isolated_python(f"open({str(marker)!r},'w').write('bad')")
    assert result["status"] == "unavailable" and result["exit_code"] == 127
    assert not marker.exists()


def test_executed_program_exit_127_is_runtime_error(namespace_available):
    result = sandbox.run_isolated_python("raise SystemExit(127)")
    assert result["status"] == "runtime_error" and result["exit_code"] == 127


def test_failed_bootstrap_cannot_run_user_code(namespace_available, monkeypatch):
    monkeypatch.setattr(sandbox, "_BOOTSTRAP", 'raise RuntimeError("bootstrap failed")')
    result = sandbox.run_isolated_python('print("MUST_NOT_RUN")')
    assert result["status"] == "unavailable" and "MUST_NOT_RUN" not in result["stdout"]


def test_missing_bootstrap_metadata_cannot_run_user_code(namespace_available, monkeypatch):
    metadata = 'cp -- /proc/sys/kernel/cap_last_cap "$root/proc/sys/kernel/cap_last_cap"'
    assert metadata in sandbox._LAUNCH
    monkeypatch.setattr(sandbox, "_LAUNCH", sandbox._LAUNCH.replace(metadata, ":", 1))
    result = sandbox.run_isolated_python('print("MUST_NOT_RUN")')
    assert result["status"] == "unavailable" and "MUST_NOT_RUN" not in result["stdout"]


def test_capabilities_are_dropped_and_nested_user_namespace_is_denied(namespace_available):
    # Independently inspect kernel capability sets without relying on /proc,
    # and try a nested user+mount namespace rather than mount-only unshare.
    code = '''import ctypes, json, subprocess
libc = ctypes.CDLL(None, use_errno=True)
libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
libc.prctl.restype = ctypes.c_int
class Header(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]
class Data(ctypes.Structure):
    _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32), ("inheritable", ctypes.c_uint32)]
header, data = Header(0x20080522, 0), (Data * 2)()
rc = libc.capget(ctypes.byref(header), data)
sets = [[v.effective, v.permitted, v.inheritable] for v in data]
bounding = []
for cap in range(65):
    result = libc.prctl(23, cap, 0, 0, 0)
    if result < 0:
        break
    bounding.append(result)
nested = subprocess.run(["/usr/bin/unshare", "--user", "--map-root-user", "--mount", "--", "/usr/bin/true"],
                        capture_output=True).returncode
print(json.dumps({"capget": rc, "sets": sets, "bounding": bounding,
                  "no_new_privs": libc.prctl(39, 0, 0, 0, 0), "nested": nested}))
'''
    result = sandbox.run_isolated_python(code, timeout_seconds=5)
    assert result["status"] == "completed", result
    observed = json.loads(result["stdout"])
    assert observed["capget"] == 0 and observed["sets"] == [[0, 0, 0], [0, 0, 0]]
    assert 0 < len(observed["bounding"]) <= 64 and not any(observed["bounding"])
    assert observed["no_new_privs"] == 1 and observed["nested"] != 0


def test_host_secrets_workspace_and_network_are_unavailable(namespace_available, tmp_path, monkeypatch):
    secret_path = tmp_path / "host-only.txt"
    secret_path.write_text("private host file")
    monkeypatch.setenv("VEYRA_API_KEY", "not-visible-inside")
    code = f'''import json, os, socket, subprocess
r = {{"secret_env": os.environ.get("VEYRA_API_KEY"),
      "host_file_visible": os.path.exists({str(secret_path)!r}),
      "host_proc_visible": os.path.exists("/proc/1"),
      "proc_visible": os.path.exists("/proc"),
      "nested_unshare": subprocess.run(["/usr/bin/unshare", "--mount", "true"], capture_output=True).returncode}}
try:
    open({str(secret_path)!r}, "w").write("overwritten")
    r["host_write"] = True
except OSError:
    r["host_write"] = False
try:
    open("/usr/veyra-sandbox-write-test", "w").write("bad")
    r["usr_write"] = True
except OSError:
    r["usr_write"] = False
try:
    s = socket.create_connection(("1.1.1.1", 443), timeout=0.5)
    s.close()
    r["network"] = True
except OSError:
    r["network"] = False
print(json.dumps(r))
'''
    result = sandbox.run_isolated_python(code, timeout_seconds=5)
    assert result["status"] == "completed", result
    observed = json.loads(result["stdout"])
    assert observed == {"secret_env": None, "host_file_visible": False, "host_proc_visible": False,
                        "proc_visible": False, "host_write": False, "usr_write": False, "network": False,
                        "nested_unshare": observed["nested_unshare"]}
    assert observed["nested_unshare"] != 0
    assert secret_path.read_text() == "private host file"


def test_timeout_kills_detached_process_tree(namespace_available):
    marker = "veyra-descendant-" + uuid.uuid4().hex
    code = f'''import subprocess, sys, time
subprocess.Popen([sys.executable, "-c", "import time; tag={marker!r}; time.sleep(60)"], start_new_session=True)
time.sleep(60)
'''
    result = sandbox.run_isolated_python(code, timeout_seconds=1)
    assert result["status"] == "timeout" and result["timeout"] is True
    listing = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, check=True).stdout
    assert marker not in listing


def test_output_exhaustion_is_bounded(namespace_available):
    result = sandbox.run_isolated_python("print('x' * 2000000)", timeout_seconds=5, max_output_chars=1024)
    assert result["status"] in {"runtime_error", "completed"}
    assert result["output_truncated"] is True and len(result["stdout"]) <= 1024


def test_early_exit_does_not_pass_appended_tests(namespace_available):
    result = run_python_sandboxed("import sys; sys.exit(0)", test_code="assert False")
    assert result["status"] == "completed" and result["test_pass"] is False
    assert result["test_completion_observed"] is False
    empty = run_python_sandboxed("print('ok')", test_code=" ")
    assert empty["test_pass"] is None
