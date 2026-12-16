"""Smoke test that executes examples/basic_usage.py so it cannot rot unnoticed."""

import runpy
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = REPO_ROOT / "examples" / "basic_usage.py"


def test_basic_usage_example_runs(capsys):
    """The example must run end to end without raising."""
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    captured = capsys.readouterr()
    assert "All examples completed!" in captured.out
