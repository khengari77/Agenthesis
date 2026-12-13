"""Thin wrapper around hypothesis.given with agent-friendly defaults."""

from __future__ import annotations

import functools
import inspect
from typing import TYPE_CHECKING, Any

from hypothesis import HealthCheck, settings
from hypothesis import given as _hypothesis_given
from hypothesis.errors import FlakyFailure
from hypothesis.strategies import SearchStrategy

from agenthesis.types import AgenthesisError, NondeterministicAgentError

if TYPE_CHECKING:
    from collections.abc import Callable

# Agent-friendly defaults, applied per decorated function (never globally).
_AGENT_DEFAULTS: dict[str, Any] = {"max_examples": 10, "deadline": None}
_AGENT_SUPPRESSED = (HealthCheck.too_slow,)

# Names hypothesis.settings accepts (max_examples, deadline, ...).
_SETTINGS_NAMES = frozenset(inspect.signature(settings.__init__).parameters) - {"self", "parent"}


def _effective_settings(user: settings | None, overrides: dict[str, Any]) -> settings:
    """Agent defaults, then the test's own ``@settings``, then ``ac.given`` kwargs.

    A ``hypothesis.settings`` object doesn't record which values were passed
    explicitly, so a value in the test's ``@settings`` counts as set when it
    differs from the current Hypothesis profile. The ``too_slow`` health check
    stays suppressed alongside any the test suppresses.
    """
    profile = settings()  # the current Hypothesis profile
    values: dict[str, Any] = {}
    for key, default in _AGENT_DEFAULTS.items():
        if user is None or getattr(user, key) == getattr(profile, key):
            values[key] = default
    base = user if user is not None else profile
    values["suppress_health_check"] = list(
        dict.fromkeys([*base.suppress_health_check, *_AGENT_SUPPRESSED])
    )
    values.update(overrides)
    return settings(parent=user, **values)


_NONDETERMINISTIC_HINT = (
    "The test didn't fail the same way when Hypothesis ran the same input again, so the "
    "agent (usually a live model) isn't deterministic and Hypothesis can't confirm or "
    "shrink the failure. To test the agent's own code, script the model with "
    "ac.ScriptedLLM (ScriptedChatModel for LangChain). To measure a live model, use "
    "@ac.live(samples=..., min_pass=...), which reports a pass rate instead."
)


def _explain_flaky(test: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a Hypothesis test so a FlakyFailure becomes a NondeterministicAgentError.

    The wrapper shares the test's ``hypothesis`` handle and copies its other
    attributes, and copies back any Hypothesis attribute a decorator above it
    sets (``@seed``, ``@reproduce_failure``) before each call.
    """

    @functools.wraps(test)
    def explained(*args: Any, **kwargs: Any) -> Any:
        for key, value in vars(explained).items():
            if key.startswith("_hypothesis") and getattr(test, key, None) is not value:
                setattr(test, key, value)
        try:
            return test(*args, **kwargs)
        except FlakyFailure as exc:
            first = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            msg = f"{_NONDETERMINISTIC_HINT}\nHypothesis said: {first}"
            raise NondeterministicAgentError(msg) from exc

    return explained


def given(*args: Any, **kwargs: Any) -> Callable[..., Any]:
    """Agenthesis's @given decorator.

    Wraps hypothesis.given with agent-appropriate defaults applied only to the
    decorated function:

    - ``max_examples=10`` (agent calls are expensive)
    - ``deadline=None`` (agent calls are slow)
    - the ``too_slow`` health check suppressed

    Override them with Hypothesis settings as keyword arguments, which are
    merged over the defaults::

        @ac.given(prompt=ac.st.adversarial_prompts(), max_examples=50)

    A ``@settings(...)`` placed *below* ``@ac.given`` (closer to the function)
    is merged the same way. A ``@settings(...)`` placed *above* ``@ac.given``
    is rejected by Hypothesis, because the function already has settings.

    A keyword argument whose value is a strategy is always passed to
    Hypothesis as a strategy, even if it shares a settings name.

    If the test doesn't fail the same way when Hypothesis replays an input
    (a live model), Hypothesis's ``FlakyFailure`` is raised as
    :class:`~agenthesis.types.NondeterministicAgentError`, which says to use
    a scripted model or ``@ac.live``.
    """
    overrides = {
        key: kwargs.pop(key)
        for key in list(kwargs)
        if key in _SETTINGS_NAMES and not isinstance(kwargs[key], SearchStrategy)
    }

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        if getattr(fn, "__agenthesis_live__", None) is not None:
            msg = (
                f"{fn.__qualname__} is an ac.live test; it draws its own inputs and must "
                "not be shrunk. Put the strategies in ac.live(...) instead of @ac.given."
            )
            raise AgenthesisError(msg)
        wrapped: Any = _hypothesis_given(*args, **kwargs)(fn)
        wrapped.__agenthesis_given__ = True  # lets the pytest plugin spot Agenthesis tests
        if getattr(wrapped, "_hypothesis_internal_settings_applied", False):
            # The test has its own @settings (below @ac.given): merge over it.
            user = wrapped._hypothesis_internal_use_settings
            wrapped._hypothesis_internal_use_settings = _effective_settings(user, overrides)
        else:
            wrapped = _effective_settings(None, overrides)(wrapped)
        return _explain_flaky(wrapped)

    return decorator
