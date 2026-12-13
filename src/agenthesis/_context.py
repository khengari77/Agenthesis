"""Per-test session state connecting Intercept contexts to invariants.

An :class:`InvariantSession` is opened by the invariant runner for every
call of the decorated test and closed when that call returns. On a
Hypothesis test the runner wraps Hypothesis's inner test, whichever side of
``@ah.given`` the decorator sits on, so there is one session per example.
Every ``Intercept`` entered while a session is active registers with it.
Under the pytest plugin, a session also takes over an ``Intercept`` that
the test's own function-scoped fixtures opened (one opened after the
plugin's per-test snapshot), and its trace restarts when the session does,
so each example sees only its own calls. The session's invariants are
checked against exactly those intercepts. An ``Intercept`` held by a
module-, class- or session-scoped fixture is never taken over, because its
trace spans several tests. Nothing survives the session: there is no "last
exited context" fallback, so an invariant can never validate another
test's trace.

State lives in ``contextvars.ContextVar`` holding immutable tuples, so
threaded and async code that copies the context never shares a mutable
stack.
"""

from __future__ import annotations

import contextvars
from typing import TYPE_CHECKING, Any

from agenthesis.types import AgenthesisError, InterceptError, InvariantViolation

if TYPE_CHECKING:
    from collections.abc import Sequence

    from agenthesis.intercept import AdoptedState, Intercept
    from agenthesis.properties import Invariant

_session_stack: contextvars.ContextVar[tuple[InvariantSession, ...]] = contextvars.ContextVar(
    "_agenthesis_session_stack", default=()
)
_intercept_stack: contextvars.ContextVar[tuple[Intercept, ...]] = contextvars.ContextVar(
    "_agenthesis_intercept_stack", default=()
)
# The intercepts already open when the pytest plugin started the current test,
# such as those of wider-scoped fixtures. None outside the plugin.
_test_baseline: contextvars.ContextVar[tuple[Intercept, ...] | None] = contextvars.ContextVar(
    "_agenthesis_test_baseline", default=None
)


class InvariantSession:
    """Invariant state for a single run of a decorated test.

    Use as a context manager. On entry the session becomes active; on exit it
    is removed from the stack and any ``Intercept`` that was left open inside
    it is unwound (tools restored). Call :meth:`finish` with the test's return
    value before leaving the ``with`` block to evaluate the invariants.
    """

    def __init__(self, invariants: Sequence[Invariant]) -> None:
        self.invariants: tuple[Invariant, ...] = tuple(invariants)
        self.intercepts: list[Intercept] = []
        self._open: list[Intercept] = []
        self.tripped: InvariantViolation | None = None
        # Opened by the test's function-scoped fixtures, with the limits they
        # had before this session took them over.
        self._adopted: list[tuple[Intercept, AdoptedState]] = []
        # Open when the session started but not this test's (wider-scoped).
        self._outside: list[Intercept] = []
        self._session_token: contextvars.Token[tuple[InvariantSession, ...]] | None = None
        self._intercept_token: contextvars.Token[tuple[Intercept, ...]] | None = None

    # -- lifecycle -----------------------------------------------------------

    def __enter__(self) -> InvariantSession:
        baseline = _test_baseline.get()
        in_a_session = {id(c) for s in _session_stack.get() for c in s.intercepts}
        limits = self.limits()
        try:
            for ctx in _intercept_stack.get():
                if id(ctx) in in_a_session:
                    continue
                if baseline is not None and ctx not in baseline:
                    self._adopted.append((ctx, ctx._adopt(self, self.invariants, limits)))
                    self.intercepts.append(ctx)
                else:
                    self._outside.append(ctx)
        except BaseException:
            self._release_adopted()
            raise
        self._session_token = _session_stack.set((*_session_stack.get(), self))
        # Snapshot the intercept stack so a leaked Intercept can't outlive us.
        self._intercept_token = _intercept_stack.set(_intercept_stack.get())
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for ctx in reversed(self._open):
            ctx._restore_tools()
        self._open.clear()
        self._release_adopted()
        if self._intercept_token is not None:
            _intercept_stack.reset(self._intercept_token)
        if self._session_token is not None:
            _session_stack.reset(self._session_token)

    def trip(self, violation: InvariantViolation) -> None:
        """Record a runtime breach. The first one wins."""
        if self.tripped is None:
            self.tripped = violation

    def _release_adopted(self) -> None:
        for ctx, saved in reversed(self._adopted):
            ctx._release(saved)
        self._adopted.clear()

    def finish(self, result: Any) -> None:
        """Fail on a recorded runtime breach or a leaked Intercept, then check invariants.

        A breach recorded during the run fails the test even if the agent
        swallowed the abort.
        """
        if self.tripped is not None:
            raise self.tripped
        if self._open:
            names = ", ".join(repr(c) for c in self._open)
            msg = (
                f"Intercept left open at the end of the test: {names}. "
                "Use 'with Intercept(agent) as ctx:' so it is always closed."
            )
            raise AgenthesisError(msg)
        self._validate_tool_names()
        for invariant in self.invariants:
            invariant.check(self, result)

    def _validate_tool_names(self) -> None:
        """Every tool an invariant names must be one the Intercepts resolved."""
        if not self.intercepts:
            return
        resolved: set[str] = set()
        for ctx in self.intercepts:
            resolved.update(ctx.tool_names)
        for invariant in self.invariants:
            unknown = sorted(set(invariant.tool_names()) - resolved)
            if unknown:
                msg = (
                    f"@{invariant.name} names tool(s) {unknown} that no Intercept in this "
                    f"test resolved. Resolved tools: {sorted(resolved)}. Check the name, or "
                    "expose the tool as tool_<name>, via ToolKit, or with Intercept(tools=...)."
                )
                raise InterceptError(msg)

    # -- intercept registration ---------------------------------------------

    def limits(self) -> dict[str, int]:
        """Runtime limits requested by this session's invariants (tightest wins)."""
        merged: dict[str, int] = {}
        for invariant in self.invariants:
            for key, value in invariant.limits().items():
                merged[key] = min(merged[key], value) if key in merged else value
        return merged

    def _register(self, ctx: Intercept) -> None:
        self.intercepts.append(ctx)
        self._open.append(ctx)

    def _unregister(self, ctx: Intercept) -> None:
        if ctx in self._open:
            self._open.remove(ctx)

    def require_intercepts(self, invariant_name: str) -> tuple[Intercept, ...]:
        """Return the registered intercepts, or raise if the test opened none."""
        if not self.intercepts and self._outside:
            msg = (
                f"@{invariant_name} has no trace to check: the {len(self._outside)} open "
                "Intercept(s) were opened outside this test's scope, for example by a "
                "module-, class- or session-scoped fixture, so their trace spans several "
                "tests. Open an Intercept in the test or in a function-scoped fixture."
            )
            raise AgenthesisError(msg)
        if not self.intercepts:
            msg = (
                f"@{invariant_name} has no trace to check: no Intercept was opened by this "
                "test or its function-scoped fixtures. Wrap the agent call in "
                "'with Intercept(agent):'."
            )
            raise AgenthesisError(msg)
        return tuple(self.intercepts)


def active_sessions() -> tuple[InvariantSession, ...]:
    """All sessions currently open, outermost first."""
    return _session_stack.get()


def active_invariants() -> tuple[Invariant, ...]:
    """Invariants of every open session, outermost session first."""
    return tuple(inv for session in _session_stack.get() for inv in session.invariants)


def register_intercept(ctx: Intercept) -> dict[str, int]:
    """Push an entered Intercept and register it with every open session.

    Returns the runtime limits the open sessions request (tightest wins).
    The sessions are available afterwards as ``active_sessions()``.
    """
    _intercept_stack.set((*_intercept_stack.get(), ctx))
    limits: dict[str, int] = {}
    for session in _session_stack.get():
        session._register(ctx)
        for key, value in session.limits().items():
            limits[key] = min(limits[key], value) if key in limits else value
    return limits


def unregister_intercept(ctx: Intercept) -> None:
    """Remove an exiting Intercept from the active stack and its sessions."""
    stack = _intercept_stack.get()
    if ctx not in stack:
        msg = "Intercept is not active; it was already exited or never entered"
        raise AgenthesisError(msg)
    index = len(stack) - 1 - stack[::-1].index(ctx)
    _intercept_stack.set(stack[:index] + stack[index + 1 :])
    for session in _session_stack.get():
        session._unregister(ctx)


def get_active_intercept() -> Intercept | None:
    """The innermost Intercept currently open, or None."""
    stack = _intercept_stack.get()
    return stack[-1] if stack else None


def get_current_intercept() -> Intercept:
    """The innermost Intercept currently open.

    Raises AgenthesisError when no Intercept is open. There is deliberately
    no fallback to a previously exited context.
    """
    ctx = get_active_intercept()
    if ctx is None:
        msg = "No active Intercept context. Use 'with Intercept(agent) as ctx:' first."
        raise AgenthesisError(msg)
    return ctx


StateSnapshot = tuple[tuple["InvariantSession", ...], tuple["Intercept", ...]]


def snapshot_state() -> StateSnapshot:
    """The sessions and intercepts open right now (used by the pytest plugin)."""
    return _session_stack.get(), _intercept_stack.get()


def begin_test() -> StateSnapshot:
    """Mark the start of a test (used by the pytest plugin).

    Intercepts opened from now on, including by the test's function-scoped
    fixtures, belong to this test and are taken over by its sessions.
    """
    snapshot = snapshot_state()
    _test_baseline.set(snapshot[1])
    return snapshot


def end_test(
    snapshot: StateSnapshot,
) -> tuple[tuple[InvariantSession, ...], tuple[Intercept, ...]]:
    """Mark the end of a test: close and return what it left open."""
    _test_baseline.set(None)
    leaked = leaked_since(snapshot)
    restore_state(snapshot)
    return leaked


def leaked_since(
    snapshot: StateSnapshot,
) -> tuple[tuple[InvariantSession, ...], tuple[Intercept, ...]]:
    """Sessions and intercepts opened after ``snapshot`` that are still open."""
    sessions, intercepts = snapshot
    return (
        tuple(s for s in _session_stack.get() if s not in sessions),
        tuple(c for c in _intercept_stack.get() if c not in intercepts),
    )


def restore_state(snapshot: StateSnapshot) -> None:
    """Close what was opened after ``snapshot``, leaving older state alone.

    Intercepts held open by a wider-scoped fixture (module, class, session)
    are in the snapshot, so their stubs stay in place.
    """
    _, leaked = leaked_since(snapshot)
    for ctx in reversed(leaked):
        ctx._restore_tools()
    sessions, intercepts = snapshot
    _intercept_stack.set(tuple(c for c in _intercept_stack.get() if c in intercepts))
    _session_stack.set(tuple(s for s in _session_stack.get() if s in sessions))
