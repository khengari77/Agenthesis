"""Thin wrapper around hypothesis.given with agent-friendly defaults."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any

from hypothesis import HealthCheck, settings
from hypothesis import given as _hypothesis_given
from hypothesis.strategies import SearchStrategy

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
    """
    overrides = {
        key: kwargs.pop(key)
        for key in list(kwargs)
        if key in _SETTINGS_NAMES and not isinstance(kwargs[key], SearchStrategy)
    }

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        wrapped: Any = _hypothesis_given(*args, **kwargs)(fn)
        wrapped.__agenthesis_given__ = True  # lets the pytest plugin spot Agenthesis tests
        if getattr(wrapped, "_hypothesis_internal_settings_applied", False):
            # The test has its own @settings (below @ac.given): merge over it.
            user = wrapped._hypothesis_internal_use_settings
            wrapped._hypothesis_internal_use_settings = _effective_settings(user, overrides)
            return wrapped
        return _effective_settings(None, overrides)(wrapped)

    return decorator
