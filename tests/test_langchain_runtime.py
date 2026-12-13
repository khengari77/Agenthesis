"""LangChain tools and callbacks driven through LangChain itself (issue #6).

These tests go through ``tool.invoke`` / ``ainvoke`` and the callback manager,
not by calling handler methods or ``_run`` directly.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

pytest.importorskip("langchain_core")

# LangChain resolves tool annotations at runtime, so these stay real imports.
from langchain_core.callbacks import CallbackManagerForToolRun  # noqa: E402, TC002
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402
from langchain_core.runnables import RunnableConfig  # noqa: E402, TC002
from langchain_core.tools import BaseTool, StructuredTool, tool  # noqa: E402

from agenthesis.integrations.langchain import (  # noqa: E402
    AgenthesisCallbackHandler,
    LangChainResolver,
)
from agenthesis.intercept import Intercept  # noqa: E402
from agenthesis.properties import never_calls  # noqa: E402
from agenthesis.types import InvariantViolation  # noqa: E402

# -- tools of every shape -----------------------------------------------------


@tool
def lookup(query: str) -> str:
    """Look something up."""
    return f"real:{query}"


@tool
async def alookup(query: str) -> str:
    """Look something up, asynchronously."""
    await asyncio.sleep(0)
    return f"areal:{query}"


@tool
def lookup_with_config(query: str, config: RunnableConfig) -> str:
    """A tool that asks for the RunnableConfig itself."""
    return f"real:{query}:{config.get('run_name', 'no-run-name')}"


def _structured() -> StructuredTool:
    return StructuredTool.from_function(
        func=lambda query: f"real:{query}", name="structured", description="Structured tool."
    )


class Subclassed(BaseTool):
    """A BaseTool subclass with a sync ``_run`` that takes run_manager."""

    name: str = "subclassed"
    description: str = "BaseTool subclass."

    def _run(self, query: str, run_manager: CallbackManagerForToolRun | None = None) -> str:
        return f"real:{query}"


class SubclassedAsync(BaseTool):
    """A BaseTool subclass with its own ``_arun``."""

    name: str = "subclassed_async"
    description: str = "BaseTool subclass with _arun."

    def _run(self, query: str) -> str:
        return f"sync-real:{query}"

    async def _arun(self, query: str) -> str:
        await asyncio.sleep(0)
        return f"async-real:{query}"


SYNC_TOOLS = [
    pytest.param(lambda: lookup, "real:x", id="tool-decorator"),
    pytest.param(_structured, "real:x", id="StructuredTool"),
    pytest.param(Subclassed, "real:x", id="BaseTool-subclass"),
    pytest.param(SubclassedAsync, "sync-real:x", id="BaseTool-subclass-with-arun"),
]

ASYNC_TOOLS = [
    pytest.param(lambda: lookup, "real:x", id="tool-decorator-sync-func"),
    pytest.param(lambda: alookup, "areal:x", id="tool-decorator-async-func"),
    pytest.param(_structured, "real:x", id="StructuredTool"),
    pytest.param(Subclassed, "real:x", id="BaseTool-subclass"),
    pytest.param(SubclassedAsync, "async-real:x", id="BaseTool-subclass-with-arun"),
]


def _only_user_args(call: Any) -> None:
    """Injected LangChain arguments are not part of the recorded call."""
    recorded = call.arguments["kwargs"]
    assert "config" not in recorded
    assert "run_manager" not in recorded


class TestPassthrough:
    @pytest.mark.parametrize(("make_tool", "expected"), SYNC_TOOLS)
    def test_sync_invoke(self, make_tool: Any, expected: str) -> None:
        t = make_tool()
        with Intercept(resolver=LangChainResolver([t])) as ctx:
            assert t.invoke({"query": "x"}) == expected

        assert [c.name for c in ctx.calls] == [t.name]
        assert ctx.calls[0].result == expected
        _only_user_args(ctx.calls[0])

    @pytest.mark.parametrize(("make_tool", "expected"), ASYNC_TOOLS)
    def test_async_invoke(self, make_tool: Any, expected: str) -> None:
        t = make_tool()
        with Intercept(resolver=LangChainResolver([t])) as ctx:
            assert asyncio.run(t.ainvoke({"query": "x"})) == expected

        assert [c.name for c in ctx.calls] == [t.name]
        _only_user_args(ctx.calls[0])

    @pytest.mark.parametrize(("make_tool", "expected"), SYNC_TOOLS)
    def test_explicit_passthrough(self, make_tool: Any, expected: str) -> None:
        t = make_tool()
        with Intercept(resolver=LangChainResolver([t])) as ctx:
            ctx.on(t.name).passthrough()
            assert t.invoke({"query": "x"}) == expected

    def test_tool_that_takes_config_still_gets_it(self) -> None:
        with Intercept(resolver=LangChainResolver([lookup_with_config])) as ctx:
            out = lookup_with_config.invoke({"query": "x"}, config={"run_name": "r1"})

        assert out == "real:x:r1"
        assert len(ctx.calls) == 1

    def test_originals_restored_after_exit(self) -> None:
        t = SubclassedAsync()
        with Intercept(resolver=LangChainResolver([t])):
            pass

        assert "_run" not in t.__dict__
        assert "_arun" not in t.__dict__
        assert asyncio.run(t.ainvoke({"query": "x"})) == "async-real:x"


class TestStubs:
    @pytest.mark.parametrize(("make_tool", "_expected"), ASYNC_TOOLS)
    def test_stub_sync_and_async(self, make_tool: Any, _expected: str) -> None:
        t = make_tool()
        with Intercept(resolver=LangChainResolver([t])) as ctx:
            ctx.on(t.name).respond("stubbed")
            assert t.invoke({"query": "x"}) == "stubbed"
            assert asyncio.run(t.ainvoke({"query": "y"})) == "stubbed"

        assert [c.was_intercepted for c in ctx.calls] == [True, True]

    def test_respond_with_sees_only_tool_arguments(self) -> None:
        seen: list[dict[str, Any]] = []

        def fake(**kwargs: Any) -> str:
            seen.append(kwargs)
            return "faked"

        with Intercept(resolver=LangChainResolver([lookup])) as ctx:
            ctx.on("lookup").respond_with(fake)
            assert lookup.invoke({"query": "x"}) == "faked"

        assert seen == [{"query": "x"}]


class TestPolicies:
    def test_never_calls_blocks_a_langchain_tool(self) -> None:
        ran: list[str] = []

        @tool
        def refund(order: str) -> str:
            """Refund an order."""
            ran.append(order)
            return "refunded"

        @never_calls("refund")
        def run_test() -> None:
            with Intercept(resolver=LangChainResolver([refund])):
                refund.invoke({"order": "o-1"})

        with pytest.raises(InvariantViolation, match="never_calls"):
            run_test()
        assert ran == []

    def test_callback_blocks_a_tool_the_intercept_did_not_wrap(self) -> None:
        """Observed-only tools go through the same pre-call checks."""
        ran: list[str] = []

        @tool
        def refund(order: str) -> str:
            """Refund an order."""
            ran.append(order)
            return "refunded"

        handler = AgenthesisCallbackHandler()

        @never_calls("refund")
        def run_test() -> None:
            # The Intercept wraps only lookup; the callback is the only thing
            # that sees refund.
            with Intercept(resolver=LangChainResolver([lookup])):
                refund.invoke({"order": "o-1"}, config={"callbacks": [handler]})

        with pytest.raises(InvariantViolation, match="never_calls"):
            run_test()
        assert ran == []


class TestSingleSource:
    def test_resolver_and_callback_record_one_call(self) -> None:
        handler = AgenthesisCallbackHandler()
        with Intercept(resolver=LangChainResolver([lookup])) as ctx:
            lookup.invoke({"query": "x"}, config={"callbacks": [handler]})
            asyncio.run(lookup.ainvoke({"query": "y"}, config={"callbacks": [handler]}))

        assert [c.name for c in ctx.calls] == ["lookup", "lookup"]
        assert ctx.trace.steps == 2

    def test_callback_records_tools_without_resolver(self) -> None:
        handler = AgenthesisCallbackHandler()
        with Intercept(tools={}) as ctx:
            lookup.invoke({"query": "x"}, config={"callbacks": [handler]})

        assert len(ctx.calls) == 1
        assert ctx.calls[0].name == "lookup"
        assert ctx.calls[0].result == "real:x"

    def test_step_limit_counts_each_call_once(self) -> None:
        handler = AgenthesisCallbackHandler()
        with Intercept(resolver=LangChainResolver([lookup])) as ctx:
            ctx.set_step_limit(2)
            lookup.invoke({"query": "a"}, config={"callbacks": [handler]})
            lookup.invoke({"query": "b"}, config={"callbacks": [handler]})

        assert ctx.trace.steps == 2


class TestLlmLimitThroughCallbackManager:
    def test_llm_call_limit_aborts_a_real_model_run(self) -> None:
        model = FakeListChatModel(responses=["one", "two", "three"])
        handler = AgenthesisCallbackHandler()
        completed: list[str] = []

        with pytest.raises(InvariantViolation, match="max_llm_calls"), Intercept() as ctx:
            ctx.set_llm_call_limit(1)
            for prompt in ["a", "b", "c"]:
                completed.append(model.invoke(prompt, config={"callbacks": [handler]}).content)

        assert completed == ["one"]
        assert ctx.trace.llm_calls == 2  # the second call breached the limit

    def test_llm_call_limit_aborts_an_async_model_run(self) -> None:
        model = FakeListChatModel(responses=["one", "two", "three"])
        handler = AgenthesisCallbackHandler()
        completed: list[str] = []

        async def agent() -> None:
            for prompt in ["a", "b", "c"]:
                reply = await model.ainvoke(prompt, config={"callbacks": [handler]})
                completed.append(str(reply.content))

        with pytest.raises(InvariantViolation, match="max_llm_calls"), Intercept() as ctx:
            ctx.set_llm_call_limit(1)
            asyncio.run(agent())

        assert completed == ["one"]

    def test_agent_catching_exception_cannot_swallow_the_abort(self) -> None:
        model = FakeListChatModel(responses=["one", "two", "three"])
        handler = AgenthesisCallbackHandler()
        attempts = 0

        with pytest.raises(InvariantViolation, match="max_llm_calls"), Intercept() as ctx:
            ctx.set_llm_call_limit(1)
            for prompt in ["a", "b", "c"]:
                attempts += 1
                try:
                    model.invoke(prompt, config={"callbacks": [handler]})
                except Exception:  # noqa: BLE001, S112 — a retrying agent
                    continue

        assert attempts == 2
