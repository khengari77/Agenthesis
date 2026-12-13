"""LLM usage instrumentation.

``max_llm_calls`` and ``max_token_cost`` can only check what something
reports. Usage reaches the active ``Intercept`` from one of these sources:

- :class:`agenthesis.integrations.langchain.AgenthesisCallbackHandler`
  for LangChain runnables,
- :func:`track_llm`, which wraps any LLM-calling function (an OpenAI or
  Anthropic client method, or your own), and
- ``ctx.record_llm_call(tokens=...)`` as the low-level escape hatch.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from agenthesis._context import get_active_intercept

if TYPE_CHECKING:
    from collections.abc import Callable

_TOTAL_KEYS = ("total_tokens",)
_PART_KEYS = (
    ("input_tokens", "output_tokens"),  # Anthropic, LangChain usage_metadata
    ("prompt_tokens", "completion_tokens"),  # OpenAI
)


def _get(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _tokens_from_usage(usage: Any) -> int | None:
    """Token total from a usage record (mapping or object), or None if absent."""
    if usage is None:
        return None
    for key in _TOTAL_KEYS:
        value = _get(usage, key)
        if isinstance(value, int):
            return value
    for first, second in _PART_KEYS:
        a, b = _get(usage, first), _get(usage, second)
        if isinstance(a, int) or isinstance(b, int):
            return (a if isinstance(a, int) else 0) + (b if isinstance(b, int) else 0)
    return None


def extract_token_usage(response: Any) -> int | None:
    """Best-effort total token count from an LLM response.

    Understands LangChain messages (``usage_metadata``), OpenAI and Anthropic
    SDK responses (``usage``), raw usage mappings, and the legacy LangChain
    ``llm_output`` shapes (``token_usage`` / ``usage``). Returns None when the
    response carries no usage information.
    """
    for attr in ("usage_metadata", "usage", "token_usage"):
        tokens = _tokens_from_usage(_get(response, attr))
        if tokens is not None:
            return tokens
    return _tokens_from_usage(response)


def track_llm[**P, R](
    fn: Callable[P, R], *, tokens: Callable[[R], int | None] | None = None
) -> Callable[P, R]:
    """Wrap an LLM-calling function so each call is reported to the active Intercept.

    Example::

        client.chat.completions.create = ac.track_llm(client.chat.completions.create)

    Each call records one LLM call. Tokens come from ``tokens(response)`` if
    given, otherwise from :func:`extract_token_usage`. With no open Intercept
    the wrapper just calls through. Works for sync and async functions.
    """
    extract = tokens if tokens is not None else extract_token_usage

    def _record(response: Any) -> None:
        ctx = get_active_intercept()
        if ctx is not None:
            ctx.record_llm_call(tokens=extract(response) or 0)

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
            response = await fn(*args, **kwargs)  # type: ignore[misc]
            _record(response)
            return response

        return async_wrapper  # type: ignore[return-value]

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        response = fn(*args, **kwargs)
        _record(response)
        return response

    return wrapper
