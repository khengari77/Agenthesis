"""Run the zero-setup examples, so CI catches an example that breaks (issue #13)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
ZERO_SETUP = sorted(p.name for p in EXAMPLES.glob("*.py") if p.name != "conftest.py")


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        # Point the LangChain examples at a closed port so they skip quickly
        # even on a machine that happens to run a local LLM server.
        "LLM_URL": "http://127.0.0.1:9/v1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_there_are_zero_setup_examples() -> None:
    assert "vulnerable_support_bot.py" in ZERO_SETUP
    assert "strict_json_extractor.py" in ZERO_SETUP


def test_examples_pass_under_pytest() -> None:
    """The demos that fail on purpose are strict xfails, so the run is green."""
    pytest.importorskip("jsonschema")
    files = [f"examples/{name}" for name in ZERO_SETUP]
    result = _run("-m", "pytest", *files, "examples/langchain", "-p", "no:cacheprovider", "-q")
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "2 xfailed" in output, output
    assert "failed" not in output.replace("xfailed", ""), output


@pytest.mark.parametrize("name", ZERO_SETUP)
def test_example_runs_as_a_script(name: str) -> None:
    result = _run(f"examples/{name}")
    assert result.returncode == 0, result.stdout + result.stderr
