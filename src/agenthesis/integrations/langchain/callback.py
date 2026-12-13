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
    """LangChain callback handler that records events into the active Intercept context."""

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

        # The breach propagates — NOT inside try/except.
        # Increment local counters AFTER ctx call so they stay in sync on violation.
        ctx.record_llm_call(tokens=total_tokens)
        self._llm_calls += 1
        self._total_tokens += total_tokens

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        **kwargs: Any,
    ) -> None:
        ctx = get_active_intercept()
        if ctx is None:
            return  # No open Intercept: nothing to record into

        run_id = kwargs.get("run_id")
        if run_id is not None:
            self._pending_tools[run_id] = {
                "name": serialized.get("name", "unknown"),
                "input": input_str,
                "start_time": time.monotonic(),
            }

        # InvariantViolation propagates — NOT inside try/except
        # Increment local counter AFTER ctx call so they stay in sync on violation.
        ctx.record_step()
        self._tool_calls += 1

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        ctx = get_active_intercept()
        if ctx is None:
            return

        run_id = kwargs.get("run_id")
        if run_id is not None and run_id in self._pending_tools:
            info = self._pending_tools.pop(run_id)
            tool_name = info["name"]
            tool_input = info["input"]
        else:
            tool_name = "unknown"
            tool_input = ""

        call = ToolCall(
            name=tool_name,
            arguments={"input": tool_input},
            result=output,
            timestamp=time.monotonic(),
            was_intercepted=False,
        )
        ctx.record_tool_call(call)

    def on_tool_error(
        self,
        error: BaseException,
        **kwargs: Any,
    ) -> None:
        run_id = kwargs.get("run_id")
        if run_id is not None:
            self._pending_tools.pop(run_id, None)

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
