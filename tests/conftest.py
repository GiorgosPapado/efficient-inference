"""Fixtures shared by the ofa_transformer torch tests."""
import os

import pytest

from ofa_helpers import SPACE, STAGES, _windows
from ofa_transformer import data


@pytest.fixture()
def env(tmp_path):
    d = tmp_path / "npz"
    for name, n, s, base in (("train", 96, 1, 0), ("val", 40, 2, 10), ("test", 40, 3, 20)):
        data.save_npz(d / f"windows_{name}.npz", _windows(n, s, base))
    data.write_manifest(d, 0)
    cfg = {"seed": 5, "device": "cpu", "batch_size": 32, "data": {"dir": str(d)}, "search_space": dict(SPACE),
           "run": {"out_dir": str(tmp_path / "runs"), "id": "r1"},
           "test": {"ledger": str(tmp_path / "ledger" / "test_ledger.jsonl"), "max_archs": 5},
           "stages": [dict(s) for s in STAGES],
           "val": {"n_random_archs": 3, "arch_seed": 7, "batch_size": 64}}
    return cfg, tmp_path


def pytest_runtest_logreport(report):
    """CI sets FAIL_ON_SKIP=1: a skipped thermal / spatial test means a missing extra, so fail the run."""
    if os.environ.get("FAIL_ON_SKIP") and report.skipped and (
            "test_thermal_" in report.nodeid or "test_spatial_" in report.nodeid):
        report.outcome = "failed"
        report.longrepr = "skipped in an environment that must run it: " + str(report.longrepr)
