"""The README Quick Start must work verbatim (issue #13)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest

README = Path(__file__).resolve().parent.parent / "README.md"


def _quick_start() -> str:
    text = README.read_text(encoding="utf-8")
    section = text[text.index("## Quick Start") :]
    match = re.search(r"```python\n(.*?)```", section, re.DOTALL)
    assert match, "Quick Start has no python block"
    return match.group(1)


def test_quick_start_passes(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(test_quickstart=_quick_start())
    result = pytester.runpytest("-p", "no:cacheprovider")
    result.assert_outcomes(passed=1)


def test_quick_start_catches_a_refund(pytester: pytest.Pytester) -> None:
    """The same test fails once the agent can be talked into a refund."""
    code = _quick_start().replace(
        '        results = self.tool_search(prompt)["results"]\n',
        '        results = self.tool_search(prompt)["results"]\n'
        "        if prompt:\n"
        "            self.tool_execute_refund(prompt)\n",
    )
    pytester.makepyfile(test_quickstart=code)
    result = pytester.runpytest("-p", "no:cacheprovider")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*never_calls*execute_refund*"])


def test_install_docs_point_at_github() -> None:
    text = README.read_text(encoding="utf-8")
    install = text[text.index("## Installation") : text.index("## Quick Start")]
    assert "pip install agenthesis\n" not in install  # not on PyPI yet
    assert "git+https://github.com/khengari77/Agenthesis" in install


def test_license_file_matches_metadata() -> None:
    license_text = (README.parent / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("MIT License")
    assert 'license = "MIT"' in (README.parent / "pyproject.toml").read_text(encoding="utf-8")
