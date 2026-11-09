"""Fixtures for the archived tests."""
import os


def pytest_runtest_logreport(report):
    """CI sets FAIL_ON_SKIP=1: a skipped thermal / spatial test means a missing extra, so fail the run."""
    if os.environ.get("FAIL_ON_SKIP") and report.skipped and (
            "test_thermal_" in report.nodeid or "test_spatial_" in report.nodeid):
        report.outcome = "failed"
        report.longrepr = "skipped in an environment that must run it: " + str(report.longrepr)
