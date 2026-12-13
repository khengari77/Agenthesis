"""Pytest plugin for Agenthesis — wires up Rich reporting on test outcomes."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import pytest

from agenthesis._context import leaked_since, restore_state, snapshot_state
from agenthesis.report import report_failure, report_success
from agenthesis.types import InvariantViolation

if TYPE_CHECKING:
    from collections.abc import Generator

_FALSIFYING_RE = re.compile(r"Falsifying example:.*?\(.*?prompt=['\"](.+?)['\"]", re.DOTALL)


def _extract_failing_prompt(excinfo: pytest.ExceptionInfo[Any]) -> str | None:
    """Extract the failing prompt from a Hypothesis exception chain."""
    exc: BaseException | None = excinfo.value
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        match = _FALSIFYING_RE.search(str(exc))
        if match:
            return match.group(1)
        exc = exc.__cause__ or exc.__context__
    return None


def _find_invariant_violation(excinfo: pytest.ExceptionInfo[Any]) -> InvariantViolation | None:
    """Walk the exception chain to find an InvariantViolation.

    Hypothesis may wrap the original error in its own exception types
    (e.g., Flaky, FalsifyingExample), so we traverse __cause__ and __context__.
    """
    if excinfo.errisinstance(InvariantViolation):
        return excinfo.value

    exc: BaseException | None = excinfo.value
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, InvariantViolation):
            return exc
        exc = exc.__cause__ or exc.__context__
    return None


@pytest.fixture(autouse=True)
def _agenthesis_isolate_state() -> Generator[None, None, None]:
    """Guarantee that no Agenthesis session or Intercept outlives a test.

    Setup only records what is already open, such as an Intercept held by a
    module-, class- or session-scoped fixture, and leaves it alone. If this
    test leaves an Intercept or invariant session of its own open, teardown
    restores its tools, removes it, and fails the test.
    """
    snapshot = snapshot_state()
    yield
    sessions, intercepts = leaked_since(snapshot)
    restore_state(snapshot)
    if sessions or intercepts:
        pytest.fail(
            f"Agenthesis state leaked out of the test: {len(intercepts)} open Intercept(s), "
            f"{len(sessions)} open invariant session(s). Use 'with Intercept(agent):' "
            "so every Intercept is closed.",
            pytrace=False,
        )


def pytest_exception_interact(
    node: pytest.Item,
    call: pytest.CallInfo[Any],
    report: pytest.TestReport,
) -> None:
    """Display a Rich failure report when an InvariantViolation is raised."""
    if call.excinfo is None:
        return

    violation = _find_invariant_violation(call.excinfo)
    if violation is None:
        return

    prompt = _extract_failing_prompt(call.excinfo)
    report_failure(node.name, violation, shrunk_input=prompt)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Display a Rich success summary for passing tests."""
    if report.when != "call":
        return
    if report.passed:
        report_success(report.nodeid, examples_run=0)
