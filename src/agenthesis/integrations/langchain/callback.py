"""LangChain callback handler for Agenthesis instrumentation."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from langchain_core.callbacks import BaseCallbackHandler

from agenthesis._context import get_active_intercept
from agenthesis.llm import extract_token_usage
from agenthesis.types import ToolCall

if TYPE_CHECKING:
    from uuid import UUID

    from langchain_core.outputs import LLMResult


def _tokens_from_llm_result(response: LLMResult) -> int:
    """Total tokens for one LLM run.

    Prefers per-message ``usage_metadata`` (current chat models), then falls
    back to the provider's ``llm_output`` (``token_usage`` / ``usage``).
    """
    found = False
    total = 0
    for generations in response.generations:
        for generation in generations:
            message = getattr(generation, "message", None)
            tokens = extract_token_usage(message) if message is not None else None
            if tokens is not None:
                found = True
                total += tokens
    if found:
        return total
    if isinstance(response.llm_output, dict):
        return extract_token_usage(response.llm_output) or 0
    return 0


class AgenthesisCallbackHandler(BaseCallbackHandler):
    """LangChain callback handler that records events into the active Intercept context.

    It reports LLM calls and token usage. Tool calls are recorded by the
    Intercept's wrappers when ``LangChainResolver`` wrapped the tool; the
    handler records only tools the Intercept did not wrap, so each call is
    recorded once. ``raise_error`` is set so that a refused call or a breached
    limit is not swallowed by LangChain's callback manager.
    """

    raise_error: bool = True

    def __init__(self) -> None:
        super().__init__()
        self._llm_calls: int = 0
        self._total_tokens: int = 0
        self._tool_calls: int = 0
        self._pending_tools: dict[UUID, dict[str, Any]] = {}

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], **kwargs: Any) -> None:
        ctx = get_active_intercept()
        if ctx is not None:
            ctx.mark_llm_instrumented()

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[Any]], **kwargs: Any
    ) -> None:
        ctx = get_active_intercept()
        if ctx is not None:
            ctx.mark_llm_instrumented()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        ctx = get_active_intercept()
        if ctx is None:
            return  # No open Intercept: nothing to record into

        total_tokens = _tokens_from_llm_result(response)
        # Count locally first so the adapter's trace includes the call that
        # breached a limit; the breach then propagates (raise_error=True).
        self._llm_calls += 1
        self._total_tokens += total_tokens
        ctx.record_llm_call(tokens=total_tokens)

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        **kwargs: Any,
    ) -> None:
        self._tool_calls += 1
        ctx = get_active_intercept()
        if ctx is None:
            return  # No open Intercept: nothing to record into

        name = (serialized or {}).get("name") or kwargs.get("name") or "unknown"
        if name in ctx.tool_names:
            return  # The Intercept's wrapper records this call.

        arguments = {"input": kwargs.get("inputs") or input_str}
        # Refuses the call (recorded as denied) if a policy or limit forbids it.
        ctx.before_tool_call(name, arguments)
        run_id = kwargs.get("run_id")
        if run_id is not None:
            self._pending_tools[run_id] = {"name": name, "arguments": arguments}

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        self._finish_tool(kwargs.get("run_id"), output)

    def on_tool_error(
        self,
        error: BaseException,
        **kwargs: Any,
    ) -> None:
        self._finish_tool(kwargs.get("run_id"), error)

    def _finish_tool(self, run_id: UUID | None, result: Any) -> None:
        info = self._pending_tools.pop(run_id, None) if run_id is not None else None
        if info is None:
            return
        ctx = get_active_intercept()
        if ctx is None:
            return
        ctx.record_tool_call(
            ToolCall(
                name=info["name"],
                arguments=info["arguments"],
                result=result,
                timestamp=time.monotonic(),
                was_intercepted=False,
            )
        )

    def get_trace(self) -> dict[str, int]:
        """Return counter dict for adapter use."""
        return {
            "llm_calls": self._llm_calls,
            "total_tokens": self._total_tokens,
            "tool_calls": self._tool_calls,
        }

    def reset(self) -> None:
        """Clear all state for reuse."""
        self._llm_calls = 0
        self._total_tokens = 0
        self._tool_calls = 0
        self._pending_tools.clear()
