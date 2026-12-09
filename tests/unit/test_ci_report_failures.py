from scripts.report_pytest_failures import failure_details


def test_report_names_failures_without_parameter_values_or_tracebacks(tmp_path):
    report = tmp_path / "pytest.xml"
    report.write_text('''<testsuites><testsuite>
      <testcase classname="tests.unit.example" name="test_pass" />
      <testcase classname="tests.unit.example" name="test_bad[PRIVATE_PARAMETER]">
        <failure message="PRIVATE_FAILURE_TEXT">PRIVATE_TRACEBACK assert 'timeout' == 'completed'</failure>
      </testcase>
      <testcase classname="tests.unit.example" name="test_bad[ANOTHER_PARAMETER]"><error /></testcase>
    </testsuite></testsuites>''')
    assert failure_details(report) == [
        "tests.unit.example::test_bad (setup-or-collection)",
        "tests.unit.example::test_bad (test-failure, sandbox-status-mentioned=completed/timeout)",
    ]


def test_isolation_probe_outputs_only_allowlisted_diagnostics(monkeypatch, capsys):
    from scripts import hosted_isolation_probe as probe

    original = probe.sandbox._LAUNCH
    calls = []
    def fake_run(code, *, timeout_seconds):
        calls.append(code)
        return {"status": "unavailable", "stdout": "PRIVATE_OUTPUT", "timeout": False, "exit_code": 127,
                "stderr": "PRIVATE_PATH No such file or directory\nVEYRA_PROBE_tmpfs-mounted\n"}
    monkeypatch.setattr(probe.sandbox, "run_isolated_python", fake_run)
    assert probe.main() == 0
    assert calls == ["print(123)", "print(123)"] and probe.sandbox._LAUNCH == original
    output = capsys.readouterr().out
    assert "last=tmpfs-mounted" in output and "missing-file-or-loader" in output
    assert "PRIVATE" not in output and "print(123)" not in output
