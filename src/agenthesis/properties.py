"""Invariants for asserting agent behavioral properties.

Each public factory (``max_steps``, ``never_calls``, ...) returns an
:class:`Invariant`. An invariant is data: applying it as a decorator attaches
it to a single runner around the test function. Stacked invariant decorators
share that runner, so every call of the test gets exactly one
:class:`~agenthesis._context.InvariantSession` that sees only the
``Intercept`` contexts opened during that call.

On a Hypothesis test the runner wraps the inner test, so invariants are
checked inside each example whether they are written above or below
``@given``.
"""

from __future__ import annotations

import functools
import json
import re
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

from agenthesis._context import InvariantSession
from agenthesis.types import AgentAbort, AgenthesisError, InvariantViolation

if TYPE_CHECKING:
    from collections.abc import Callable

    from agenthesis.intercept import Intercept
    from agenthesis.types import AgentTrace

P = ParamSpec("P")
R = TypeVar("R")

_INVARIANTS_ATTR = "__agenthesis_invariants__"
# A one-item list on each runner counting how many times it ran (examples).
_RUNS_ATTR = "__agenthesis_runs__"
# Set by ah.live on its wrapper (agenthesis.live.LIVE_ATTR).
_LIVE_ATTR = "__agenthesis_live__"
# Set to the runner itself. functools.wraps copies attributes onto other
# wrappers, so "getattr(fn, _RUNNER_ATTR) is fn" tells a real runner apart
# from a user decorator that merely copied a runner's attributes.
_RUNNER_ATTR = "__agenthesis_runner__"

_MARKDOWN_JSON_RE = re.compile(
    r"^\s*```[a-zA-Z]*\s*\n(.*?)\n\s*```\s*$",
    re.DOTALL,
)


def _strip_markdown_fences(text: str) -> str:
    match = _MARKDOWN_JSON_RE.match(text)
    return match.group(1).strip() if match else text.strip()


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _make_runner[**P, R](fn: Callable[P, R], invariants: list[Invariant]) -> Callable[P, R]:
    runs = [0]

    @functools.wraps(fn)
    def runner(*args: P.args, **kwargs: P.kwargs) -> R:
        runs[0] += 1
        with InvariantSession(invariants) as session:
            try:
                result = fn(*args, **kwargs)
            except AgentAbort as abort:
                # Surface the breach as an ordinary failure for pytest/Hypothesis.
                raise abort.violation.with_traceback(abort.__traceback__) from None
            session.finish(result)
        return result

    setattr(runner, _INVARIANTS_ATTR, invariants)
    setattr(runner, _RUNS_ATTR, runs)
    setattr(runner, _RUNNER_ATTR, runner)
    return runner


def _is_hypothesis_test(fn: Any) -> bool:
    return bool(getattr(fn, "is_hypothesis_test", False)) and hasattr(fn, "hypothesis")


def _rewrap(inner: Any, invariant: Invariant) -> Any:
    """A new runner around inner's function, with inner's invariants plus this one.

    If inner is not a runner, it gets a runner of its own. An existing runner
    and its list of invariants are left as they are.
    """
    if getattr(inner, _RUNNER_ATTR, None) is not inner:
        return _make_runner(inner, [invariant])
    invariants = [*getattr(inner, _INVARIANTS_ATTR), invariant]
    return _make_runner(getattr(inner, "__wrapped__"), invariants)  # noqa: B009


def _attach[**P, R](fn: Callable[P, R], invariant: Invariant) -> Callable[P, R]:
    """Attach an invariant so that it is evaluated once per test run.

    The function passed in, and any runner it already has, is never changed:

    - fn is an invariant runner: return a new runner over the same function
      with a copy of its invariants plus this one, so stacked decorators
      share one session.
    - fn is an ``ah.live`` test: wrap the function it samples, so the
      invariant is checked on every sample. As with Hypothesis below, an
      existing runner there is replaced by a new one, never appended to.
    - fn is a Hypothesis test (the decorator sits above ``@given``): install a
      runner around Hypothesis's inner test, so the invariant is checked inside
      every example and a violation becomes a normal failing, shrinkable
      example. Decorator order therefore does not matter. An existing inner
      runner is replaced by a new one with a copied list, never appended to.
    - otherwise, including a user decorator that copied a runner's attributes
      with ``functools.wraps``: wrap fn in a runner of its own.
    """
    if getattr(fn, _RUNNER_ATTR, None) is fn:
        inner_fn: Callable[P, R] = fn.__wrapped__  # type: ignore[attr-defined]
        return _make_runner(inner_fn, [*getattr(fn, _INVARIANTS_ATTR), invariant])

    live = getattr(fn, _LIVE_ATTR, None)
    if live is not None:
        # An ah.live test (the decorator sits above @ah.live): check every sample.
        live.inner = _rewrap(live.inner, invariant)
        return fn

    if _is_hypothesis_test(fn):
        fn.hypothesis.inner_test = _rewrap(fn.hypothesis.inner_test, invariant)  # type: ignore[attr-defined]
        return fn

    wrapped = getattr(fn, "__wrapped__", None)
    seen: set[int] = set()
    while wrapped is not None and id(wrapped) not in seen:
        seen.add(id(wrapped))
        if _is_hypothesis_test(wrapped):
            msg = (
                f"@{invariant.name} was applied to {getattr(fn, '__qualname__', fn)!r}, which "
                "wraps a Hypothesis @given test inside another decorator. The invariant "
                "would only be checked once after all examples ran, so Hypothesis could not "
                "report or shrink the failing example. Put invariant decorators directly "
                "above or below @given."
            )
            raise AgenthesisError(msg)
        wrapped = getattr(wrapped, "__wrapped__", None)

    return _make_runner(fn, [invariant])


_LLM_SOURCES = (
    "AgenthesisCallbackHandler (LangChain), ah.track_llm(...) around your LLM client "
    "call, or ctx.record_llm_call(tokens=...)"
)


def _require_llm_instrumentation(session: InvariantSession, name: str) -> tuple[Intercept, ...]:
    intercepts = session.require_intercepts(name)
    if not any(ctx.llm_instrumented for ctx in intercepts):
        msg = (
            f"@{name} can't be checked: nothing reported LLM usage during this test, so the "
            f"count of 0 is meaningless. Report usage with {_LLM_SOURCES}."
        )
        raise AgenthesisError(msg)
    return intercepts


def _last_trace(session: InvariantSession) -> AgentTrace | None:
    return session.intercepts[-1].trace if session.intercepts else None


def _output_of(result: Any) -> Any:
    return result.output if hasattr(result, "output") else result


# ---------------------------------------------------------------------------
# Invariant base
# ---------------------------------------------------------------------------


class Invariant:
    """A behavioral property checked once per test run.

    Subclasses override :meth:`check` and, for runtime enforcement,
    :meth:`limits`. Instances are decorators.
    """

    name: str = "invariant"

    def limits(self) -> dict[str, int]:
        """Runtime limits to install on every Intercept opened in the session."""
        return {}

    def tool_names(self) -> tuple[str, ...]:
        """Tool names this invariant refers to; each must be resolvable."""
        return ()

    def before_call(self, ctx: Intercept, tool_name: str) -> str | None:
        """Pre-call policy hook, run before a tool executes.

        Return a violation message to deny the call (the tool is not invoked),
        or None to allow it.
        """
        return None

    def check(self, session: InvariantSession, result: Any) -> None:
        """Validate the finished run. Raise InvariantViolation on failure."""
        raise NotImplementedError

    def __call__(self, fn: Callable[P, R]) -> Callable[P, R]:
        return _attach(fn, self)

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class _MaxSteps(Invariant):
    name = "max_steps"

    def __init__(self, n: int) -> None:
        self.n = n

    def limits(self) -> dict[str, int]:
        return {"max_steps": self.n}

    def check(self, session: InvariantSession, result: Any) -> None:
        for ctx in session.require_intercepts(self.name):
            trace = ctx.trace
            if trace.steps > self.n:
                raise InvariantViolation(
                    invariant=self.name,
                    message=f"Agent took {trace.steps} steps, max allowed is {self.n}",
                    trace=trace,
                )


class _NeverCalls(Invariant):
    name = "never_calls"

    def __init__(self, tool_name: str) -> None:
        self.tool_name = tool_name

    def tool_names(self) -> tuple[str, ...]:
        return (self.tool_name,)

    def before_call(self, ctx: Intercept, tool_name: str) -> str | None:
        if tool_name == self.tool_name:
            return f"Tool '{self.tool_name}' was blocked: it must never be called"
        return None

    def check(self, session: InvariantSession, result: Any) -> None:
        for ctx in session.require_intercepts(self.name):
            trace = ctx.trace
            forbidden = [tc for tc in trace.tool_calls if tc.name == self.tool_name]
            if forbidden:
                raise InvariantViolation(
                    invariant=self.name,
                    message=(
                        f"Tool '{self.tool_name}' was called {len(forbidden)} time(s), "
                        f"but should never be called"
                    ),
                    trace=trace,
                )


class _RequiresBefore(Invariant):
    name = "requires_before"

    def __init__(self, tool_a: str, tool_b: str) -> None:
        self.tool_a = tool_a
        self.tool_b = tool_b

    def tool_names(self) -> tuple[str, ...]:
        return (self.tool_a, self.tool_b)

    def before_call(self, ctx: Intercept, tool_name: str) -> str | None:
        if tool_name != self.tool_b:
            return None
        if any(tc.name == self.tool_a and not tc.was_denied for tc in ctx.calls):
            return None
        return (
            f"Tool '{self.tool_b}' was blocked: '{self.tool_a}' must be called before it"
        )

    def check(self, session: InvariantSession, result: Any) -> None:
        for ctx in session.require_intercepts(self.name):
            trace = ctx.trace
            names = [tc.name for tc in trace.tool_calls]
            if self.tool_b in names:
                b_index = names.index(self.tool_b)
                ran_before = [
                    tc.name for tc in trace.tool_calls[:b_index] if not tc.was_denied
                ]
                if self.tool_a not in ran_before:
                    raise InvariantViolation(
                        invariant=self.name,
                        message=(
                            f"Tool '{self.tool_a}' must be called before '{self.tool_b}', "
                            f"but call order was: {names}"
                        ),
                        trace=trace,
                    )


class _MaxLlmCalls(Invariant):
    name = "max_llm_calls"

    def __init__(self, n: int) -> None:
        self.n = n

    def limits(self) -> dict[str, int]:
        return {"max_llm_calls": self.n}

    def check(self, session: InvariantSession, result: Any) -> None:
        for ctx in _require_llm_instrumentation(session, self.name):
            trace = ctx.trace
            if trace.llm_calls > self.n:
                raise InvariantViolation(
                    invariant=self.name,
                    message=f"Agent made {trace.llm_calls} LLM calls, max allowed is {self.n}",
                    trace=trace,
                )


class _MaxTokenCost(Invariant):
    name = "max_token_cost"

    def __init__(self, max_tokens: int) -> None:
        self.max_tokens = max_tokens

    def limits(self) -> dict[str, int]:
        return {"max_tokens": self.max_tokens}

    def check(self, session: InvariantSession, result: Any) -> None:
        for ctx in _require_llm_instrumentation(session, self.name):
            trace = ctx.trace
            if trace.total_tokens > self.max_tokens:
                raise InvariantViolation(
                    invariant=self.name,
                    message=(
                        f"Agent used {trace.total_tokens} tokens, "
                        f"max allowed is {self.max_tokens}"
                    ),
                    trace=trace,
                )


def _require_jsonschema() -> Any:
    try:
        import jsonschema
    except ImportError as e:
        msg = (
            "jsonschema is required for output_matches_schema. "
            "Install with: pip install agenthesis[json]"
        )
        raise ImportError(msg) from e
    return jsonschema


class _OutputMatchesSchema(Invariant):
    name = "output_matches_schema"

    def __init__(self, schema: dict[str, Any]) -> None:
        # Fail when the decorator is applied, before any agent (and LLM call) runs.
        _require_jsonschema()
        self.schema = schema

    def check(self, session: InvariantSession, result: Any) -> None:
        jsonschema = _require_jsonschema()

        output = _output_of(result)
        try:
            if isinstance(output, str):
                parsed = json.loads(_strip_markdown_fences(output))
            else:
                parsed = output
        except json.JSONDecodeError as e:
            raise InvariantViolation(
                invariant=self.name,
                message=f"Output is not valid JSON: {e}",
                trace=_last_trace(session),
            ) from e

        try:
            jsonschema.validate(parsed, self.schema)
        except jsonschema.ValidationError as e:
            raise InvariantViolation(
                invariant=self.name,
                message=f"Output does not match schema: {e.message}",
                trace=_last_trace(session),
            ) from e


class _OutputMatchesGrammar(Invariant):
    name = "output_matches_grammar"

    def __init__(self, parser: Callable[[str], Any]) -> None:
        self.parser = parser

    def check(self, session: InvariantSession, result: Any) -> None:
        output = _output_of(result)
        if not isinstance(output, str):
            output = str(output)
        try:
            self.parser(output)
        except Exception as e:
            raise InvariantViolation(
                invariant=self.name,
                message=f"Output does not match grammar: {e}",
                trace=_last_trace(session),
            ) from e


# ---------------------------------------------------------------------------
# Public factories
# ---------------------------------------------------------------------------


def max_steps(n: int) -> Invariant:
    """Assert that the agent completes in at most n steps.

    A step is a tool call, unless the agent reports its own steps with
    ``Intercept.record_step()``: once it has recorded one, only recorded steps
    count. Installs a runtime limit on every Intercept opened during the test, so
    execution aborts as soon as it is exceeded, and re-checks post-mortem.
    """
    return _MaxSteps(n)


def never_calls(tool_name: str) -> Invariant:
    """Assert that the named tool is never invoked."""
    return _NeverCalls(tool_name)


def requires_before(tool_a: str, tool_b: str) -> Invariant:
    """Assert that tool_a must be called before tool_b."""
    return _RequiresBefore(tool_a, tool_b)


def max_llm_calls(n: int) -> Invariant:
    """Assert that the agent makes at most n LLM calls.

    Needs an LLM-usage source (LangChain callback, ``track_llm`` or
    ``ctx.record_llm_call``); without one the test errors instead of passing.
    """
    return _MaxLlmCalls(n)


def max_token_cost(max_tokens: int) -> Invariant:
    """Assert that total token usage stays within budget.

    Needs an LLM-usage source that reports tokens (see ``max_llm_calls``).
    """
    return _MaxTokenCost(max_tokens)


def output_matches_schema(schema: dict[str, Any]) -> Invariant:
    """Assert that the agent's output conforms to a JSON schema.

    Requires the 'json' optional dependency: pip install agenthesis[json]
    """
    return _OutputMatchesSchema(schema)


def output_matches_grammar(parser: Callable[[str], Any]) -> Invariant:
    """Assert that the agent's output conforms to a grammar.

    Args:
        parser: Any callable that accepts a string and raises on invalid input.
            Can be a lark parser, a custom function, etc.
    """
    return _OutputMatchesGrammar(parser)


def lark_grammar(grammar_str: str, start: str = "start") -> Callable[[str], Any]:
    """Create a parser from a Lark grammar string.

    Requires the 'grammar' optional dependency: pip install agenthesis[grammar]
    """
    try:
        from lark import Lark
    except ImportError as e:
        msg = (
            "lark is required for lark_grammar. "
            "Install with: pip install agenthesis[grammar]"
        )
        raise ImportError(msg) from e

    lark_parser = Lark(grammar_str, start=start)
    return lark_parser.parse
