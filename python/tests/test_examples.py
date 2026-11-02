"""Smoke tests: the Python examples in examples/ run without errors (quick mode)."""

import os
import runpy
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.mark.parametrize("script", ["basic_regression.py", "compare_sklearn.py"])
def test_example_runs(script, monkeypatch, capsys):
    path = EXAMPLES / script
    if not path.exists():
        pytest.skip(f"{path} not found (tests run outside the source tree)")
    monkeypatch.setenv("SUPRB_EXAMPLES_QUICK", "1")
    runpy.run_path(str(path), run_name="__main__")
    out = capsys.readouterr().out
    assert ("JSON round trip" in out) if script == "basic_regression.py" else ("SupRB" in out)
