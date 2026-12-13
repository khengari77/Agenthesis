"""Intercept context manager for hijacking agent tool calls."""

from __future__ import annotations

import inspect
import threading
import time
import warnings
from typing import TYPE_CHECKING, Any, NoReturn

from agenthesis._context import (
    active_invariants,
    active_sessions,
    register_intercept,
    unregister_intercept,
)
from agenthesis.types import (
    AgentAbort,
    AgenthesisWarning,
    AgentTrace,
    InterceptError,
    InvariantViolation,
    ToolCall,
    ToolKit,
    ToolResolver,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from agenthesis._context import InvariantSession
    from agenthesis.properties import Invariant

    # What an invariant session changes when it takes over an open Intercept:
    # max_steps, max_tokens, max_llm_calls, the call policies, the sessions a
    # runtime breach is reported to, and the recorded breach.
    AdoptedState = tuple[
        int | None,
        int | None,
        int | None,
        tuple[Invariant, ...],
        tuple[InvariantSession, ...],
        InvariantViolation | None,
    ]


class ToolStub:
    """Configures how an intercepted tool behaves."""

    def __init__(self, original: Callable[..., Any] | None = None) -> None:
        self._original = original
        self._mode: str = "passthrough"
        self._value: Any = None
        self._sequence: list[Any] = []
        self._sequence_index: int = 0
        self._lock = threading.Lock()
        self._fn: Callable[..., Any] | None = None
        self._exception: Exception | None = None

    def respond(self, value: Any) -> ToolStub:
        """Return a fixed value when the tool is called."""
        self._mode = "respond"
        self._value = value
        return self

    def respond_with(self, fn: Callable[..., Any]) -> ToolStub:
        """Return the result of calling fn with the tool's arguments."""
        self._mode = "respond_with"
        self._fn = fn
        return self

    def raise_error(self, exc: Exception) -> ToolStub:
        """Raise an exception when the tool is called."""
        self._mode = "raise_error"
        self._exception = exc
        return self

    def passthrough(self) -> ToolStub:
        """Call the original tool (default behavior)."""
        self._mode = "passthrough"
        return self

    def respond_sequence(self, values: list[Any]) -> ToolStub:
        """Rotate through a sequence of values on successive calls."""
        self._mode = "respond_sequence"
        self._sequence = values
        self._sequence_index = 0
        return self

    def _reset(self) -> None:
        """Start a fresh run: a respond_sequence starts again from its first value."""
        with self._lock:
            self._sequence_index = 0

    def _execute(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the stub according to its configured mode."""
        if self._mode == "respond":
            return self._value
        if self._mode == "respond_with":
            if self._fn is None:
                msg = "Stub configured for 'respond_with' but no function was provided"
                raise InterceptError(msg)
            return self._fn(*args, **kwargs)
        if self._mode == "raise_error":
            if self._exception is None:
                msg = "Stub configured for 'raise_error' but no exception was provided"
                raise InterceptError(msg)
            raise self._exception
        if self._mode == "respond_sequence":
            if not self._sequence:
                msg = "respond_sequence called with empty sequence"
                raise InterceptError(msg)
            with self._lock:
                value = self._sequence[self._sequence_index % len(self._sequence)]
                self._sequence_index += 1
            return value
        # passthrough
        if self._original is not None:
            return self._original(*args, **kwargs)
        msg = "No original tool to passthrough to"
        raise InterceptError(msg)


_MISSING: Any = object()


class DefaultResolver:
    """Default resolver: ToolKit protocol, explicit dicts, and tool_* attributes."""

    def __init__(self) -> None:
        # Per tool name: what the instance ``__dict__`` held for ``tool_<name>``
        # before install (_MISSING if nothing), or no entry for agents without
        # a ``__dict__`` (``__slots__``).
        self._saved: dict[str, Any] = {}

    def resolve(
        self, agent: Any, explicit_tools: dict[str, Callable[..., Any]] | None
    ) -> dict[str, Callable[..., Any]]:
        if explicit_tools is not None:
            return dict(explicit_tools)

        if agent is not None and isinstance(agent, ToolKit):
            return agent.get_tools()

        if agent is not None:
            tools: dict[str, Callable[..., Any]] = {}
            for attr_name in dir(agent):
                if attr_name.startswith("tool_"):
                    attr = getattr(agent, attr_name)
                    if callable(attr):
                        tool_name = attr_name[5:]  # strip "tool_" prefix
                        tools[tool_name] = attr
            if tools:
                return tools

        return {}

    def install(
        self,
        agent: Any,
        explicit_tools: dict[str, Callable[..., Any]] | None,
        name: str,
        wrapper: Callable[..., Any],
    ) -> None:
        if explicit_tools is not None:
            explicit_tools[name] = wrapper
        elif agent is not None and isinstance(agent, ToolKit):
            agent.set_tool(name, wrapper)
        elif agent is not None and hasattr(agent, f"tool_{name}"):
            attr_name = f"tool_{name}"
            instance_dict = getattr(agent, "__dict__", None)
            if isinstance(instance_dict, dict):
                self._saved.setdefault(name, instance_dict.get(attr_name, _MISSING))
            try:
                setattr(agent, attr_name, wrapper)
            except AttributeError as e:
                msg = (
                    f"Cannot intercept tool_{name} on {type(agent).__name__}: "
                    f"class uses __slots__ without a 'tool_{name}' slot"
                )
                raise InterceptError(msg) from e

    def restore(
        self,
        agent: Any,
        explicit_tools: dict[str, Callable[..., Any]] | None,
        name: str,
        original: Callable[..., Any],
    ) -> None:
        if explicit_tools is not None:
            explicit_tools[name] = original
        elif agent is not None and isinstance(agent, ToolKit):
            agent.set_tool(name, original)
        elif agent is not None and hasattr(agent, f"tool_{name}"):
            attr_name = f"tool_{name}"
            instance_dict = getattr(agent, "__dict__", None)
            if name in self._saved and isinstance(instance_dict, dict):
                saved = self._saved.pop(name)
                if saved is _MISSING:
                    # The tool came from the class: drop the instance override.
                    instance_dict.pop(attr_name, None)
                else:
                    # The tool was itself an instance attribute: put it back.
                    instance_dict[attr_name] = saved
            else:
                setattr(agent, attr_name, original)


class Intercept:
    """Context manager for intercepting agent tool calls.

    Usage:
        with Intercept(agent) as ctx:
            ctx.on("search_web").respond({"results": []})
            result = agent.run("find something")

        assert ctx.trace.steps <= 5
    """

    def __init__(
        self,
        agent: Any | None = None,
        tools: dict[str, Callable[..., Any]] | None = None,
        *,
        resolver: ToolResolver | None = None,
    ) -> None:
        self._agent = agent
        self._explicit_tools = tools
        self._resolver: ToolResolver = resolver if resolver is not None else DefaultResolver()
        self._stubs: dict[str, ToolStub] = {}
        self._calls: list[ToolCall] = []
        self._originals: dict[str, Callable[..., Any]] = {}
        self._async_originals: dict[str, Callable[..., Any]] = {}
        self._trace: AgentTrace | None = None
        self._start_time: float = 0.0
        self._step_counter: int = 0
        self._llm_call_counter: int = 0
        self._token_counter: int = 0
        # Effective runtime limits: the tighter of what was set on this Intercept
        # (set_*_limit) and what the current test's invariants request.
        self._max_steps: int | None = None
        self._max_tokens: int | None = None
        self._max_llm_calls: int | None = None
        self._own_limits: dict[str, int] = {}
        self._session_limits: dict[str, int] = {}
        self._installed: bool = False
        self._policies: tuple[Invariant, ...] = ()
        self._sessions: tuple[InvariantSession, ...] = ()
        self._tripped: InvariantViolation | None = None
        self._llm_instrumented: bool = False
        # Set once an invariant session has taken this Intercept over since it
        # was entered, so only the first takeover looks at setup calls.
        self._taken_over: bool = False

    def on(self, tool_name: str) -> ToolStub:
        """Configure stub behavior for a named tool.

        Inside the ``with`` block the name must be one of the resolved tools.
        Stubs configured before entering are checked and bound on enter.
        """
        if self._installed and tool_name not in self._originals:
            msg = (
                f"Cannot stub unknown tool '{tool_name}'. "
                f"Resolved tools: {sorted(self._originals)}"
            )
            raise InterceptError(msg)
        stub = ToolStub(self._originals.get(tool_name))
        self._stubs[tool_name] = stub
        return stub

    @property
    def tool_names(self) -> tuple[str, ...]:
        """Names of the tools this Intercept resolved and wrapped."""
        return tuple(self._originals)

    def set_step_limit(self, n: int) -> None:
        """Set a runtime step limit that aborts execution immediately."""
        self._own_limits["max_steps"] = n
        self._apply_limits()

    def set_token_limit(self, n: int) -> None:
        """Set a runtime token limit that aborts execution immediately."""
        self._own_limits["max_tokens"] = n
        self._apply_limits()

    def set_llm_call_limit(self, n: int) -> None:
        """Set a runtime LLM call limit that aborts execution immediately."""
        self._own_limits["max_llm_calls"] = n
        self._apply_limits()

    def _apply_limits(self) -> None:
        """Effective limit per kind: the tightest of our own and the session's."""

        def tightest(key: str) -> int | None:
            values = [d[key] for d in (self._own_limits, self._session_limits) if key in d]
            return min(values) if values else None

        self._max_steps = tightest("max_steps")
        self._max_tokens = tightest("max_tokens")
        self._max_llm_calls = tightest("max_llm_calls")

    def record_step(self) -> None:
        """Record one agent step, for agents with their own notion of a step.

        By default a step is a tool call. After the first ``record_step()``,
        ``trace.steps`` and ``max_steps`` count recorded steps only and tool
        calls stop counting, so call it from the start of the run.
        """
        self._step_counter += 1
        if self._tripped is not None:
            self._abort(self._tripped)
        if self._max_steps is not None and self._step_counter > self._max_steps:
            self._abort(
                InvariantViolation(
                    invariant="max_steps",
                    message=(
                        f"Agent took {self._step_counter} steps, max allowed is {self._max_steps}"
                    ),
                    trace=self._build_trace(),
                )
            )

    def mark_llm_instrumented(self) -> None:
        """Declare that LLM usage is being reported for this Intercept.

        Adapters call this when they attach. Without it (or a recorded LLM
        call), ``max_llm_calls`` and ``max_token_cost`` refuse to pass,
        because a count of 0 would mean "nothing was counting", not "no calls".
        """
        self._llm_instrumented = True

    @property
    def llm_instrumented(self) -> bool:
        """True once any LLM-usage source reported to this Intercept."""
        return self._llm_instrumented

    def record_llm_call(self, tokens: int = 0) -> None:
        """Manually record an LLM call with optional token count."""
        self._llm_instrumented = True
        self._llm_call_counter += 1
        self._token_counter += tokens
        if self._tripped is not None:
            self._abort(self._tripped)
        if self._max_llm_calls is not None and self._llm_call_counter > self._max_llm_calls:
            self._abort(
                InvariantViolation(
                    invariant="max_llm_calls",
                    message=(
                        f"Agent made {self._llm_call_counter} LLM calls, "
                        f"max allowed is {self._max_llm_calls}"
                    ),
                    trace=self._build_trace(),
                )
            )
        if self._max_tokens is not None and self._token_counter > self._max_tokens:
            self._abort(
                InvariantViolation(
                    invariant="max_token_cost",
                    message=(
                        f"Agent used {self._token_counter} tokens, "
                        f"max allowed is {self._max_tokens}"
                    ),
                    trace=self._build_trace(),
                )
            )

    @property
    def tripped(self) -> InvariantViolation | None:
        """The first runtime violation in this Intercept, if any."""
        return self._tripped

    def _abort(self, violation: InvariantViolation) -> NoReturn:
        """Record a runtime breach (first one wins) and abort the agent.

        Raises :class:`AgentAbort`, which ``except Exception`` can't catch. Once
        tripped, every later tool call is refused without running.
        """
        if self._tripped is None:
            self._tripped = violation
            for session in self._sessions:
                session.trip(violation)
        raise AgentAbort(self._tripped)

    @property
    def trace(self) -> AgentTrace:
        """Get the execution trace. Available after context exit."""
        if self._trace is not None:
            return self._trace
        return self._build_trace()

    def record_tool_call(self, call: ToolCall) -> None:
        """Record an externally-observed tool call."""
        self._calls.append(call)

    @property
    def calls(self) -> list[ToolCall]:
        """Get recorded tool calls (available during execution)."""
        return list(self._calls)

    def _build_trace(self) -> AgentTrace:
        elapsed = time.monotonic() - self._start_time if self._start_time else 0.0
        return AgentTrace(
            tool_calls=tuple(self._calls),
            llm_calls=self._llm_call_counter,
            total_tokens=self._token_counter,
            steps=self._step_counter if self._step_counter else len(self._calls),
            duration_seconds=elapsed,
        )

    def _deny_call(
        self,
        name: str,
        arguments: dict[str, Any],
        make_violation: Callable[[], InvariantViolation] | None,
    ) -> NoReturn:
        """Record a refused call (the tool does not run) and abort.

        The violation is built after the refused call is recorded so that its
        trace includes it. None re-raises the first recorded breach.
        """
        self._calls.append(
            ToolCall(
                name=name,
                arguments=arguments,
                result=None,
                timestamp=time.monotonic(),
                was_intercepted=False,
                was_denied=True,
            )
        )
        if make_violation is None:
            assert self._tripped is not None
            self._abort(self._tripped)
        self._abort(make_violation())

    def _violation_factory(self, invariant: str, message: str) -> Callable[[], InvariantViolation]:
        def make() -> InvariantViolation:
            return InvariantViolation(
                invariant=invariant, message=message, trace=self._build_trace()
            )

        return make

    def before_tool_call(self, name: str, arguments: dict[str, Any]) -> None:
        """Refuse a tool call before it runs if it must not happen.

        Wrapped tools call this automatically. Adapters that only observe tool
        calls (such as a framework callback) call it before the tool runs; if the
        call is refused it is recorded as denied and :class:`AgentAbort` is raised.
        """
        if self._tripped is not None:
            self._deny_call(name, arguments, None)

        for policy in self._policies:
            reason = policy.before_call(self, name)
            if reason is not None:
                self._deny_call(name, arguments, self._violation_factory(policy.name, reason))

        # Step limit: when no manual record_step() is used, steps are
        # len(calls), so refuse the call that would exceed the limit.
        if (
            self._max_steps is not None
            and self._step_counter == 0
            and len(self._calls) + 1 > self._max_steps
        ):
            limit = self._max_steps
            self._deny_call(
                name,
                arguments,
                lambda: InvariantViolation(
                    invariant="max_steps",
                    message=f"Agent took {len(self._calls)} steps, max allowed is {limit}",
                    trace=self._build_trace(),
                ),
            )

    def _make_wrapper(self, name: str, original: Callable[..., Any]) -> Callable[..., Any]:
        """Create a recording wrapper for a tool (sync or async).

        A stub in passthrough mode calls this wrapper's own ``original``, so a
        resolver can wrap a sync and an async entry point of one tool.
        """
        intercept = self

        def _record_call(
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            result: Any,
            was_intercepted: bool,
        ) -> Any:
            """Record a completed tool call."""
            call = ToolCall(
                name=name,
                arguments={"args": args, "kwargs": kwargs},
                result=result,
                timestamp=time.monotonic(),
                was_intercepted=was_intercepted,
            )
            intercept._calls.append(call)
            return result

        if inspect.iscoroutinefunction(original):

            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                intercept.before_tool_call(name, {"args": args, "kwargs": kwargs})
                stub = intercept._stubs.get(name)
                was_intercepted = stub is not None and stub._mode != "passthrough"

                if stub is not None and was_intercepted:
                    result = stub._execute(*args, **kwargs)
                    if inspect.isawaitable(result):
                        result = await result
                else:
                    result = await original(*args, **kwargs)

                _record_call(args, kwargs, result, was_intercepted)
                return result

            return async_wrapper

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            intercept.before_tool_call(name, {"args": args, "kwargs": kwargs})
            stub = intercept._stubs.get(name)
            was_intercepted = stub is not None and stub._mode != "passthrough"

            if stub is not None and was_intercepted:
                result = stub._execute(*args, **kwargs)
            else:
                result = original(*args, **kwargs)

            _record_call(args, kwargs, result, was_intercepted)
            return result

        return wrapper

    def _resolve_tools(self) -> dict[str, Callable[..., Any]]:
        """Resolve the tools to intercept from agent or explicit dict."""
        return self._resolver.resolve(self._agent, self._explicit_tools)

    def __enter__(self) -> Intercept:
        if self._installed:
            msg = (
                "This Intercept is already active. Open a separate Intercept for a "
                "nested context."
            )
            raise InterceptError(msg)
        # An Intercept can be reused one ``with`` block after another. Stubs and
        # set_*_limit() calls are configuration and carry over; everything
        # recorded, and the previous test's invariant limits, start fresh.
        self._taken_over = False
        self._start_time = time.monotonic()
        self._calls.clear()
        self._step_counter = 0
        self._llm_call_counter = 0
        self._token_counter = 0
        self._trace = None

        # Resolve and wrap tools
        tools = self._resolve_tools()
        self._validate_names(tools)
        for stub_name, stub in self._stubs.items():
            stub._original = tools[stub_name]
            stub._reset()
        self._policies = active_invariants()
        self._originals = {}
        self._async_originals = {}
        self._installed = True
        try:
            for name, fn in tools.items():
                wrapped = self._make_wrapper(name, fn)
                self._resolver.install(self._agent, self._explicit_tools, name, wrapped)
                self._originals[name] = fn
            # Optional: a resolver can expose a separate async entry point per
            # tool (e.g. LangChain's ``_arun``) through resolve_async/install_async.
            resolve_async = getattr(self._resolver, "resolve_async", None)
            if resolve_async is not None:
                for name, fn in resolve_async(self._agent, self._explicit_tools).items():
                    wrapped = self._make_wrapper(name, fn)
                    self._resolver.install_async(  # type: ignore[attr-defined]
                        self._agent, self._explicit_tools, name, wrapped
                    )
                    self._async_originals[name] = fn
        except BaseException:
            # Undo only the tools that were actually installed.
            self._restore_tools()
            raise

        # Register with the invariant sessions of the running test (if any) and
        # ingest the runtime limits their invariants request.
        self._tripped = None
        self._llm_instrumented = False
        self._session_limits = dict(register_intercept(self))
        self._sessions = tuple(s for s in active_sessions() if self in s.intercepts)
        self._apply_limits()

        return self

    def _validate_names(
        self,
        tools: dict[str, Callable[..., Any]],
        invariants: tuple[Invariant, ...] | None = None,
    ) -> None:
        """Fail before installing anything if a name can't be intercepted.

        - Stubs configured before ``__enter__`` must name resolved tools.
        - A tool an active invariant names that exists on the agent but was not
          resolved would run unseen, so it is rejected here, before it can run.
          (Names that exist nowhere are reported when the test finishes, since
          another Intercept in the same test may resolve them.)
        """
        resolved = sorted(tools)
        unknown_stubs = sorted(set(self._stubs) - set(tools))
        if unknown_stubs:
            msg = f"Cannot stub unknown tool(s) {unknown_stubs}. Resolved tools: {resolved}"
            raise InterceptError(msg)

        if self._agent is None or self._explicit_tools is not None:
            return
        for invariant in active_invariants() if invariants is None else invariants:
            for tool_name in invariant.tool_names():
                if tool_name in tools:
                    continue
                if callable(getattr(self._agent, tool_name, None)):
                    msg = (
                        f"@{invariant.name} names '{tool_name}', which exists on "
                        f"{type(self._agent).__name__} but is not visible to the Intercept, "
                        f"so it would run unchecked. Resolved tools: {resolved}. Rename it "
                        f"tool_{tool_name}, expose it via ToolKit, or pass tools=... "
                        "to Intercept."
                    )
                    raise InterceptError(msg)

    def _adopt(
        self,
        session: InvariantSession,
        invariants: tuple[Invariant, ...],
        limits: dict[str, int],
    ) -> AdoptedState:
        """Let an invariant session take over this already-open Intercept.

        Used for an Intercept that a function-scoped fixture opened before the
        test ran: the trace restarts so the session sees only its own calls,
        and the session's runtime limits and call policies apply, as if the
        Intercept had been opened inside the session; a runtime breach is
        reported to the session. Returns what it changes for :meth:`_release`.
        """
        self._validate_names(dict(self._originals), invariants)
        if not self._taken_over:
            self._taken_over = True
            self._warn_about_setup_calls()
        saved = (
            self._max_steps,
            self._max_tokens,
            self._max_llm_calls,
            self._policies,
            self._sessions,
            self._tripped,
        )
        self._policies = invariants
        self._sessions = (session,)
        self._tripped = None
        self._start_time = time.monotonic()
        self._calls.clear()
        self._step_counter = 0
        self._llm_call_counter = 0
        self._token_counter = 0
        self._trace = None
        if "max_steps" in limits:
            self._max_steps = limits["max_steps"]
        if "max_tokens" in limits:
            self._max_tokens = limits["max_tokens"]
        if "max_llm_calls" in limits:
            self._max_llm_calls = limits["max_llm_calls"]
        return saved

    def _warn_about_setup_calls(self) -> None:
        """Warn when calls were recorded before the test took this Intercept over.

        Those calls were made during fixture setup. They are left out of the
        trace on purpose (setup arranges, the test acts), but if the fixture
        ran the agent, its behaviour would go unchecked without this warning.
        """
        tool_calls = len(self._calls)
        llm_calls = self._llm_call_counter
        if not tool_calls and not llm_calls:
            return
        recorded = ", ".join(
            f"{count} {kind}"
            for count, kind in ((tool_calls, "tool call(s)"), (llm_calls, "LLM call(s)"))
            if count
        )
        target = type(self._agent).__name__ if self._agent is not None else "its tools"
        warnings.warn(
            f"An Intercept on {target} recorded {recorded} during fixture setup, before the test "
            "started. Invariants only check what happens in the test, so those calls "
            "are not checked. Run the agent in the test body, not in the fixture.",
            AgenthesisWarning,
            stacklevel=2,
        )

    def _release(self, saved: AdoptedState) -> None:
        """Give an adopted Intercept back as it was before the session.

        A breach recorded during the session was already reported to it, so it
        is not raised again when the fixture closes the Intercept.
        """
        (
            self._max_steps,
            self._max_tokens,
            self._max_llm_calls,
            self._policies,
            self._sessions,
            self._tripped,
        ) = saved

    def _restore_tools(self) -> None:
        """Put the original tools back. Safe to call more than once."""
        if not self._installed:
            return
        self._installed = False
        for name, original in self._async_originals.items():
            self._resolver.restore_async(  # type: ignore[attr-defined]
                self._agent, self._explicit_tools, name, original
            )
        for name, original in self._originals.items():
            self._resolver.restore(self._agent, self._explicit_tools, name, original)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._restore_tools()
        self._trace = self._build_trace()
        unregister_intercept(self)

        # Surface a runtime breach as an ordinary InvariantViolation, including
        # when the agent swallowed the abort or failed some other way after it.
        if isinstance(exc_val, AgentAbort):
            raise exc_val.violation.with_traceback(exc_tb) from None
        if self._tripped is not None and (exc_val is None or isinstance(exc_val, Exception)):
            if exc_val is self._tripped:
                return
            raise self._tripped from exc_val
