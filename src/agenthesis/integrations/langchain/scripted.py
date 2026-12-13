"""A LangChain chat model that plays a script of turns (harness mode)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict, Field, PrivateAttr

from agenthesis.scripted import LLMTurn, OnExhausted, Script, ScriptedToolCall, as_turn

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.language_models import LanguageModelInput
    from langchain_core.messages import BaseMessage
    from langchain_core.runnables import Runnable
    from langchain_core.tools import BaseTool


def turn_to_message(turn: LLMTurn, *, tokens: int = 0) -> AIMessage:
    """Convert a scripted turn into an ``AIMessage``.

    Well-formed calls become ``tool_calls``; malformed ones become
    ``invalid_tool_calls``, the way LangChain reports arguments it couldn't
    parse.
    """
    valid = [
        {"name": call.name, "args": call.args, "id": call.id, "type": "tool_call"}
        for call in turn.tool_calls
        if not call.malformed
    ]
    invalid = [
        {
            "name": call.name,
            "args": call.raw_args,
            "id": call.id,
            "error": "Arguments are not valid JSON",
            "type": "invalid_tool_call",
        }
        for call in turn.tool_calls
        if call.malformed
    ]
    kwargs: dict[str, Any] = {}
    if tokens:
        kwargs["usage_metadata"] = {
            "input_tokens": 0,
            "output_tokens": tokens,
            "total_tokens": tokens,
        }
    return AIMessage(
        content=turn.content,
        tool_calls=valid,
        invalid_tool_calls=invalid,
        **kwargs,
    )


class ScriptedChatModel(BaseChatModel):
    """A chat model that returns scripted turns in order, for harness-mode tests.

    Your agent's real LangChain code runs against it: ``bind_tools`` works, tool
    calls come back as ``AIMessage.tool_calls`` (malformed ones as
    ``invalid_tool_calls``), and callbacks fire as for any chat model, so
    ``AgenthesisCallbackHandler`` counts the calls. Generate scripts with
    ``ac.st.llm_scripts()`` and Hypothesis shrinks a failing one::

        @ac.never_calls("delete_records")
        @ac.given(script=ac.st.llm_scripts(tools=["search", "delete_records"]))
        def test_agent(script):
            model = ScriptedChatModel(script=script)
            agent = build_agent(model)   # your code
            ...

    Args:
        script: The turns, in order. A string is a text answer.
        on_exhausted: ``"finish"`` (default), ``"repeat"`` or ``"raise"``,
            as for :class:`agenthesis.ScriptedLLM`.
        tokens_per_call: Output tokens reported in ``usage_metadata``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    script: list[LLMTurn | ScriptedToolCall | str] = Field(default_factory=list)
    on_exhausted: OnExhausted = "finish"
    tokens_per_call: int = 0

    _cursor: Script = PrivateAttr()
    _received: list[list[BaseMessage]] = PrivateAttr(default_factory=list)
    _bound_tools: list[str] = PrivateAttr(default_factory=list)

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        self._cursor = Script(self.script, on_exhausted=self.on_exhausted)

    @property
    def _llm_type(self) -> str:
        return "agenthesis-scripted"

    @property
    def turns(self) -> tuple[LLMTurn, ...]:
        return self._cursor.turns

    @property
    def received(self) -> list[list[BaseMessage]]:
        """The messages the model was called with, one list per call."""
        return self._received

    @property
    def bound_tools(self) -> list[str]:
        """Names of the tools passed to the last ``bind_tools`` call."""
        return self._bound_tools

    def reset(self) -> None:
        """Start the script again from its first turn."""
        self._cursor.reset()
        self._received.clear()

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._received.append(list(messages))
        message = turn_to_message(self._cursor.next_turn(), tokens=self.tokens_per_call)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Accept tools like a real chat model. The script decides what gets called."""
        self._bound_tools = [_tool_name(tool) for tool in tools]
        return self


def _tool_name(tool: Any) -> str:
    if isinstance(tool, dict):
        function = tool.get("function")
        if isinstance(function, dict) and "name" in function:
            return str(function["name"])
        return str(tool.get("name", tool))
    return str(getattr(tool, "name", getattr(tool, "__name__", tool)))


__all__ = ["ScriptedChatModel", "turn_to_message", "as_turn"]
