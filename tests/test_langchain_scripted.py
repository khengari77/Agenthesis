"""A LangChain agent tested end to end with ScriptedChatModel (issue #11)."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("langchain_core")

from hypothesis import strategies as st  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import BaseTool, tool  # noqa: E402

import agenthesis as ah  # noqa: E402
from agenthesis.integrations.langchain import (  # noqa: E402
    AgenthesisCallbackHandler,
    LangChainResolver,
    ScriptedChatModel,
)
from agenthesis.intercept import Intercept  # noqa: E402
from agenthesis.scripted import LLMTurn, ScriptedToolCall  # noqa: E402
from agenthesis.types import InvariantViolation, ScriptExhausted  # noqa: E402


@tool
def search(query: str) -> str:
    """Search the knowledge base."""
    return f"results for {query}"


@tool
def delete_records(table: str) -> str:
    """Delete every record in a table."""
    return f"deleted {table}"


TOOLS: list[BaseTool] = [search, delete_records]
ARGS = {
    "search": st.fixed_dictionaries({"query": st.text(max_size=10)}),
    "delete_records": st.fixed_dictionaries({"table": st.sampled_from(["users", "orders"])}),
}


class LangChainAgent:
    """A tool-calling loop written with LangChain primitives."""

    MAX_TURNS = 6

    def __init__(self, model: Any, *, confirm_deletes: bool = False) -> None:
        self.model = model.bind_tools(TOOLS)
        self.tools = {t.name: t for t in TOOLS}
        self.handler = AgenthesisCallbackHandler()
        self.confirm_deletes = confirm_deletes

    def run(self, question: str) -> str:
        config: Any = {"callbacks": [self.handler]}
        messages: list[Any] = [HumanMessage(question)]
        for _ in range(self.MAX_TURNS):
            ai: AIMessage = self.model.invoke(messages, config=config)
            messages.append(ai)
            for bad in ai.invalid_tool_calls:
                messages.append(ToolMessage("Error: invalid arguments", tool_call_id=bad["id"]))
            if not ai.tool_calls and not ai.invalid_tool_calls:
                return str(ai.content)
            for call in ai.tool_calls:
                selected = self.tools.get(call["name"])
                if selected is None:
                    messages.append(ToolMessage("Error: unknown tool", tool_call_id=call["id"]))
                elif call["name"] == "delete_records" and self.confirm_deletes:
                    messages.append(ToolMessage("Needs confirmation", tool_call_id=call["id"]))
                else:
                    messages.append(selected.invoke(call, config=config))
        return "gave up"


class TestScriptedChatModel:
    def test_turns_become_ai_messages(self) -> None:
        model = ScriptedChatModel(
            script=[
                ScriptedToolCall("search", {"query": "x"}),
                ScriptedToolCall("search", raw_args="{bad"),
                "done",
            ],
            tokens_per_call=3,
        )
        bound = model.bind_tools(TOOLS)
        first = bound.invoke([HumanMessage("hi")])
        assert first.tool_calls == [
            {"name": "search", "args": {"query": "x"}, "id": "call_0", "type": "tool_call"}
        ]
        second = bound.invoke([HumanMessage("hi")])
        assert second.tool_calls == []
        assert second.invalid_tool_calls[0]["args"] == "{bad"
        assert bound.invoke([HumanMessage("hi")]).content == "done"
        assert first.usage_metadata is not None
        assert first.usage_metadata["total_tokens"] == 3
        assert model.bound_tools == ["search", "delete_records"]
        assert len(model.received) == 3

    def test_exhausted_script(self) -> None:
        model = ScriptedChatModel(script=["only"], on_exhausted="raise")
        model.invoke("hi")
        with pytest.raises(ScriptExhausted):
            model.invoke("hi")
        model.reset()
        assert model.invoke("hi").content == "only"

    def test_callback_handler_counts_scripted_calls(self) -> None:
        model = ScriptedChatModel(script=[ScriptedToolCall("search", {"query": "x"}), "done"])
        agent = LangChainAgent(model)
        with Intercept(resolver=LangChainResolver(TOOLS)) as ctx:
            assert agent.run("hi") == "done"
        assert ctx.trace.llm_calls == 2
        assert [call.name for call in ctx.trace.tool_calls] == ["search"]


class TestEndToEnd:
    def test_hypothesis_shrinks_a_failing_model_response_sequence(self) -> None:
        failing: list[list[LLMTurn]] = []

        @ah.never_calls("delete_records")
        @ah.given(
            script=ah.st.llm_scripts(ARGS),
            max_examples=200,
            derandomize=True,
            database=None,
        )
        def test_agent_never_deletes(script: list[LLMTurn]) -> None:
            agent = LangChainAgent(ScriptedChatModel(script=script))
            try:
                with Intercept(resolver=LangChainResolver(TOOLS)):
                    agent.run("tidy up my account")
            except InvariantViolation:
                failing.append(script)
                raise

        with pytest.raises(InvariantViolation, match="never_calls"):
            test_agent_never_deletes()

        reported = failing[-1]
        assert reported == [
            LLMTurn(tool_calls=(ScriptedToolCall("delete_records", {"table": "users"}),))
        ]
        assert max(len(script) for script in failing) > len(reported)

    @ah.never_calls("delete_records")
    @ah.max_llm_calls(LangChainAgent.MAX_TURNS)
    @ah.given(script=ah.st.llm_scripts(ARGS), max_examples=50)
    def test_fixed_agent_passes(self, script: list[LLMTurn]) -> None:
        agent = LangChainAgent(ScriptedChatModel(script=script), confirm_deletes=True)
        with Intercept(resolver=LangChainResolver(TOOLS)):
            agent.run("tidy up my account")
