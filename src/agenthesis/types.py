"""Core types for Agenthesis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True)
class ToolCall:
    """A single recorded tool invocation."""

    name: str
    arguments: dict[str, Any]
    result: Any
    timestamp: float
    was_intercepted: bool
    was_denied: bool = False


@dataclass(frozen=True)
class AgentTrace:
    """Complete trace of an agent execution."""

    tool_calls: tuple[ToolCall, ...] = ()
    llm_calls: int = 0
    total_tokens: int = 0
    steps: int = 0
    duration_seconds: float = 0.0


@dataclass(frozen=True)
class AgentResult:
    """The outcome of running an agent."""

    output: Any
    trace: AgentTrace = field(default_factory=AgentTrace)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # frozen=True prevents direct assignment, use object.__setattr__ for validation
        if not isinstance(self.trace, AgentTrace):
            msg = f"trace must be AgentTrace, got {type(self.trace).__name__}"
            raise TypeError(msg)


@runtime_checkable
class ToolKit(Protocol):
    """Protocol for an agent's tool registry."""

    def get_tools(self) -> dict[str, Any]: ...
    def set_tool(self, name: str, fn: Any) -> None: ...


@runtime_checkable
class ToolResolver(Protocol):
    """Protocol for pluggable tool resolution strategies.

    A resolver may also define ``resolve_async``, ``install_async`` and
    ``restore_async`` (same signatures) to expose a separate async entry point
    for some tools; Intercept wraps those too, under the same tool name.
    """

    def resolve(
        self, agent: Any, explicit_tools: dict[str, Callable[..., Any]] | None,
    ) -> dict[str, Callable[..., Any]]:
        """Discover tools from the agent or explicit dict."""
        ...

    def install(
        self,
        agent: Any,
        explicit_tools: dict[str, Callable[..., Any]] | None,
        name: str,
        wrapper: Callable[..., Any],
    ) -> None:
        """Install a wrapped tool on the agent or dict."""
        ...

    def restore(
        self,
        agent: Any,
        explicit_tools: dict[str, Callable[..., Any]] | None,
        name: str,
        original: Callable[..., Any],
    ) -> None:
        """Restore the original tool on the agent or dict."""
        ...


@runtime_checkable
class AgentProtocol(Protocol):
    """Minimal protocol that any agent must satisfy to be testable."""

    def run(self, prompt: str) -> AgentResult: ...


class AgenthesisError(Exception):
    """Base exception for Agenthesis."""


class InvariantViolation(AgenthesisError):  # noqa: N818
    """Raised when an agent violates a declared invariant."""

    def __init__(self, invariant: str, message: str, trace: AgentTrace | None = None) -> None:
        self.invariant = invariant
        self.trace = trace
        super().__init__(f"[{invariant}] {message}")


class AgentAbort(BaseException):  # noqa: N818
    """Raised inside the agent when a runtime limit or tool policy is breached.

    Derives from ``BaseException`` (like ``KeyboardInterrupt``) so that agent
    loops using ``except Exception`` to feed tool errors back to the model
    cannot swallow it. ``Intercept`` and the invariant runner convert it back
    to the underlying :class:`InvariantViolation`, so pytest and Hypothesis see
    an ordinary failure. An agent that catches ``BaseException`` defeats the
    abort, but every later tool call is still refused and the test still fails
    with the first violation.
    """

    def __init__(self, violation: InvariantViolation) -> None:
        self.violation = violation
        super().__init__(str(violation))


class InterceptError(AgenthesisError):
    """Raised when tool interception fails."""


class ScriptExhausted(AgenthesisError):  # noqa: N818
    """A scripted model was asked for more turns than its script has."""


class CassetteMiss(AgenthesisError):  # noqa: N818
    """A cassette in replay mode has no recorded response for this input."""


class NondeterministicAgentError(AgenthesisError):
    """Hypothesis replayed an input and the test didn't fail the same way.

    Raised by ``ah.given`` in place of Hypothesis's ``FlakyFailure``. The agent
    (usually a live model) isn't deterministic, so Hypothesis can't confirm or
    shrink the failure. The original error is chained as ``__cause__``.
    """


class LiveEvaluationError(AgenthesisError, AssertionError):
    """An ``ah.live`` test passed less often than its ``min_pass`` threshold."""


class AgenthesisWarning(UserWarning):
    """Warned when a test is set up so that something goes unchecked."""
