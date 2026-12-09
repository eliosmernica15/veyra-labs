from scripts.report_pytest_failures import case_counts, failure_details, skipped_names


def test_skipped_names_and_cli_do_not_expose_parameters_or_reasons(tmp_path, monkeypatch, capsys):
    from scripts import report_pytest_failures as reporter

    report = tmp_path / "report.xml"
    report.write_text('''<testsuites><testsuite>
      <testcase classname="tests.unit.example" name="test_skip[SECRET_PARAM]">
        <skipped message="SECRET_REASON">SECRET_DETAIL</skipped>
      </testcase>
      <testcase classname="tests.unit.example" name="test_skip[OTHER_SECRET]"><skipped /></testcase>
      <testcase classname="tests.unit.example" name="test_mixed"><skipped /><failure /></testcase>
      <testcase classname="tests.unit.example" name="test_pass" />
    </testsuite></testsuites>''')
    assert skipped_names(report) == ["tests.unit.example::test_skip"]
    monkeypatch.setattr(reporter.sys, "argv", ["report", str(report), "ASCEND-6"])
    assert reporter.main() == 0
    output = capsys.readouterr().out
    assert "tests=4 passed=1 failed=1 errors=0 skipped=2" in output
    assert output.count("::notice title=Pytest skipped::ASCEND-6 tests.unit.example::test_skip") == 1
    assert "test_mixed (test-failure)" in output
    assert "SECRET" not in output


def test_report_cli_handles_unreadable_report_without_disclosing_path(tmp_path, monkeypatch, capsys):
    from scripts import report_pytest_failures as reporter

    monkeypatch.setattr(reporter.sys, "argv", ["report", str(tmp_path / "PRIVATE_PATH")])
    assert reporter.main() == 0
    output = capsys.readouterr().out
    assert "did not produce a readable JUnit report" in output
    assert "PRIVATE_PATH" not in output


def test_report_names_failures_without_parameter_values_or_tracebacks(tmp_path):
    report = tmp_path / "pytest.xml"
    report.write_text('''<testsuites><testsuite>
      <testcase classname="tests.unit.example" name="test_pass" />
      <testcase classname="tests.unit.example" name="test_bad[PRIVATE_PARAMETER]">
        <failure message="PRIVATE_FAILURE_TEXT">PRIVATE_TRACEBACK assert 'timeout' == 'completed'</failure>
      </testcase>
      <testcase classname="tests.unit.example" name="test_bad[ANOTHER_PARAMETER]"><error /></testcase>
      <testcase classname="tests.unit.example" name="test_skip[PRIVATE_PARAMETER]"><skipped message="PRIVATE_SKIP" /></testcase>
    </testsuite></testsuites>''')
    assert case_counts(report) == {"tests": 4, "passed": 1, "failed": 1, "errors": 1, "skipped": 1}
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


def test_isolation_probe_exec_diagnostics_never_print_raw_output(monkeypatch, capsys):
    from scripts import hosted_isolation_probe as probe

    original = probe.sandbox._LAUNCH
    calls = []
    def fake_run(code, *, timeout_seconds):
        calls.append(code)
        is_setup = len(calls) <= 2
        return {"status": "unavailable", "stdout": "PRIVATE_OUTPUT", "timeout": False,
                "exit_code": 127 if is_setup else 0,
                "stderr": "PRIVATE_PATH setpriv: activate capabilities\nVEYRA_PROBE_cap-metadata-prepared\n"}
    monkeypatch.setattr(probe.sandbox, "run_isolated_python", fake_run)
    assert probe.main() == 0
    assert len(calls) == 2 + len(probe._EXEC_PROBES) and probe.sandbox._LAUNCH == original
    output = capsys.readouterr().out
    assert "stage=chroot exit=0" in output and "activate-capabilities" in output
    assert "PRIVATE" not in output and "print(123)" not in output
