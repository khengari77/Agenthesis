"""Pytest plugin for Agenthesis — wires up Rich reporting on test outcomes."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import pytest

from agenthesis._context import begin_test, end_test
from agenthesis.report import report_failure, report_success
from agenthesis.types import InvariantViolation

if TYPE_CHECKING:
    from collections.abc import Generator

    from agenthesis._context import StateSnapshot

_snapshot_key: pytest.StashKey[StateSnapshot] = pytest.StashKey()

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
def _agenthesis_isolate_state(request: pytest.FixtureRequest) -> None:
    """Mark where this test's Agenthesis state starts.

    A plugin's autouse fixtures are set up after every wider-scoped fixture
    and before the test's other function-scoped fixtures, including autouse
    ones in conftest.py. So an Intercept opened after this point was opened
    by the test or by one of its function-scoped fixtures, and an invariant
    session takes it over. Intercepts already open, such as one held by a
    module-, class- or session-scoped fixture, are left alone. The leak
    check runs in ``pytest_runtest_teardown``, after every fixture of the
    test has been torn down.

    pytest documents that wider scopes are set up first and that autouse
    fixtures come first within a scope. That a plugin's autouse fixture comes
    before a conftest.py one is how pytest orders them today, but its docs
    don't promise it; tests/test_fixture_intercept.py checks it.
    """
    request.node.stash[_snapshot_key] = begin_test()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None, None, None]:
    """Fail a test that leaves an Intercept or invariant session open.

    This runs after all of the test's fixtures are torn down, so an Intercept
    that a fixture closes in its own teardown is never reported. Whatever
    the test did leave open is closed (tools restored) before the next test.
    """
    snapshot = item.stash.get(_snapshot_key, None)
    leaked: tuple[tuple[object, ...], tuple[object, ...]] = ((), ())
    try:
        result = yield
    finally:
        if snapshot is not None:
            del item.stash[_snapshot_key]
            leaked = end_test(snapshot)
    sessions, intercepts = leaked
    if sessions or intercepts:
        pytest.fail(
            f"Agenthesis state leaked out of the test: {len(intercepts)} open Intercept(s), "
            f"{len(sessions)} open invariant session(s). Use 'with Intercept(agent):' "
            "so every Intercept is closed.",
            pytrace=False,
        )
    return result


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
