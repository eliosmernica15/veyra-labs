from scripts.report_pytest_failures import failure_names


def test_report_names_failures_without_parameter_values_or_tracebacks(tmp_path):
    report = tmp_path / "pytest.xml"
    report.write_text('''<testsuites><testsuite>
      <testcase classname="tests.unit.example" name="test_pass" />
      <testcase classname="tests.unit.example" name="test_bad[PRIVATE_PARAMETER]">
        <failure message="PRIVATE_FAILURE_TEXT">PRIVATE_TRACEBACK</failure>
      </testcase>
      <testcase classname="tests.unit.example" name="test_bad[ANOTHER_PARAMETER]"><error /></testcase>
    </testsuite></testsuites>''')
    assert failure_names(report) == ["tests.unit.example::test_bad"]
