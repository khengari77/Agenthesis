"""Pytest plugin for Agenthesis.

- Isolates Agenthesis state per test.
- When a test fails with an :class:`InvariantViolation`, adds an "Agenthesis"
  section to that test's failure report with the violation, the failing
  example Hypothesis found (all its arguments) and the tool-call trace.
- With ``--agenthesis-report``, lists the passing Agenthesis tests at the end
  of the run. Without it, the plugin prints nothing for passing tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from agenthesis._context import leaked_since, restore_state, snapshot_state
from agenthesis.live import LIVE_ATTR
from agenthesis.report import render_failure
from agenthesis.types import InvariantViolation

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

_INVARIANTS_ATTR = "__agenthesis_invariants__"
_RUNS_ATTR = "__agenthesis_runs__"
_GIVEN_ATTR = "__agenthesis_given__"
_EXAMPLE_LABELS = ("Failing test case:", "Falsifying example:")

_runs_key = pytest.StashKey[int]()
_passed_key = pytest.StashKey[list[str]]()


# ---------------------------------------------------------------------------
# Exceptions and Hypothesis's failing example
# ---------------------------------------------------------------------------


def _walk_exceptions(exc: BaseException | None) -> Iterator[BaseException]:
    """Yield exc, its causes/contexts and the members of exception groups."""
    queue: list[BaseException] = [exc] if exc is not None else []
    seen: set[int] = set()
    while queue:
        current = queue.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if isinstance(current, BaseExceptionGroup):
            queue.extend(current.exceptions)
        for linked in (current.__cause__, current.__context__):
            if linked is not None:
                queue.append(linked)


def _find_invariant_violation(exc: BaseException | None) -> InvariantViolation | None:
    """The first InvariantViolation in exc's chain or exception group."""
    for candidate in _walk_exceptions(exc):
        if isinstance(candidate, InvariantViolation):
            return candidate
    return None


def _example_from_text(text: str) -> str | None:
    """Pull ``test_fn(arg=..., ...)`` out of a Hypothesis report line."""
    for label in _EXAMPLE_LABELS:
        start = text.find(label)
        if start == -1:
            continue
        rest = text[start + len(label) :].lstrip()
        open_paren = rest.find("(")
        if open_paren == -1:
            return rest.splitlines()[0].strip() if rest else None
        depth = 0
        quote: str | None = None
        escaped = False
        for i, char in enumerate(rest[open_paren:], start=open_paren):
            if quote is not None:  # inside a string literal: brackets don't count
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
            elif char in "'\"":
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    return rest[: i + 1].strip()
        return rest.strip()
    return None


def _extract_failing_example(
    exc: BaseException | None, prefer: BaseException | None = None
) -> str | None:
    """The failing example Hypothesis reported, with all of its arguments.

    Hypothesis attaches it as an exception note ("Failing test case:" in
    current versions, "Falsifying example:" in older ones). The note on
    ``prefer`` (the violation being reported) wins when there are several.
    """
    candidates = list(_walk_exceptions(exc))
    if prefer is not None:
        candidates.insert(0, prefer)
    for candidate in candidates:
        texts = [*getattr(candidate, "__notes__", ()), str(candidate)]
        for text in texts:
            if isinstance(text, str) and (example := _example_from_text(text)):
                return example
    return None


# ---------------------------------------------------------------------------
# Which tests are Agenthesis tests
# ---------------------------------------------------------------------------


def _related_callables(obj: Any) -> Iterator[Any]:
    seen: set[int] = set()
    stack = [obj]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        stack.append(getattr(current, "__wrapped__", None))
        hypothesis_handle = getattr(current, "hypothesis", None)
        stack.append(getattr(hypothesis_handle, "inner_test", None))
        stack.append(getattr(getattr(current, LIVE_ATTR, None), "inner", None))


def _agenthesis_info(item: pytest.Item) -> tuple[bool, list[str], list[list[int]]]:
    """(is an Agenthesis test, invariant names, run counters) for a test item."""
    obj = getattr(item, "obj", None)
    is_agenthesis = False
    names: list[str] = []
    counters: list[list[int]] = []
    for fn in _related_callables(obj):
        if getattr(fn, _GIVEN_ATTR, False):
            is_agenthesis = True
        invariants = getattr(fn, _INVARIANTS_ATTR, None)
        if isinstance(invariants, list):
            is_agenthesis = True
            names.extend(inv.name for inv in invariants if inv.name not in names)
        runs = getattr(fn, _RUNS_ATTR, None)
        if isinstance(runs, list):
            counters.append(runs)
    return is_agenthesis, names, counters


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("agenthesis")
    group.addoption(
        "--agenthesis-report",
        action="store_true",
        default=False,
        help="List passing Agenthesis tests (invariants checked, examples run) at the end.",
    )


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


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, None, None]:
    """Count how many examples the test's invariant runner executed."""
    _, _, counters = _agenthesis_info(item)
    before = sum(c[0] for c in counters)
    try:
        return (yield)
    finally:
        item.stash[_runs_key] = sum(c[0] for c in counters) - before


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[Any]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if report.when != "call":
        return report

    if report.failed and call.excinfo is not None:
        violation = _find_invariant_violation(call.excinfo.value)
        if violation is not None:
            writer = item.config.get_terminal_writer()
            text = render_failure(
                item.nodeid,
                violation,
                failing_example=_extract_failing_example(call.excinfo.value, prefer=violation),
                markup=writer.hasmarkup,
                width=writer.fullwidth,
            )
            report.sections.append(("Agenthesis", text))
    elif report.passed and item.config.getoption("agenthesis_report", False):
        is_agenthesis, names, counters = _agenthesis_info(item)
        live_state = getattr(getattr(item, "obj", None), LIVE_ATTR, None)
        if is_agenthesis or live_state is not None:
            parts = []
            if live_state is not None and live_state.last_report is not None:
                parts.append(live_state.last_report.summary())
            elif counters:
                parts.append(f"{item.stash.get(_runs_key, 0)} examples")
            if names:
                parts.append("invariants: " + ", ".join(names))
            detail = f" ({'; '.join(parts)})" if parts else ""
            item.config.stash.setdefault(_passed_key, []).append(f"{item.nodeid}{detail}")
    return report


def pytest_terminal_summary(terminalreporter: Any, exitstatus: int, config: pytest.Config) -> None:
    passed = config.stash.get(_passed_key, [])
    if not passed:
        return
    terminalreporter.section("Agenthesis")
    for line in passed:
        terminalreporter.write_line(f"PASSED {line}", green=True)
