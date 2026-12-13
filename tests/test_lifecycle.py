"""Tools are restored exactly, and an Intercept can be reused cleanly (issue #7)."""

from __future__ import annotations

from typing import Any

import pytest

from agenthesis.intercept import Intercept
from agenthesis.properties import max_steps
from agenthesis.types import InterceptError, InvariantViolation


def _search_client(query: str = "") -> str:
    return f"client:{query}"


class InstanceToolAgent:
    """The tool is an instance attribute set in __init__ (the repro)."""

    def __init__(self) -> None:
        self.tool_search = _search_client


class ClassToolAgent:
    def tool_search(self, query: str = "") -> str:
        return f"method:{query}"


class MixedAgent:
    """One tool from the class, one assigned on the instance."""

    def __init__(self) -> None:
        self.tool_lookup = _search_client

    def tool_search(self, query: str = "") -> str:
        return f"method:{query}"


class SlotsAgent:
    __slots__ = ("tool_search",)

    def __init__(self) -> None:
        self.tool_search = _search_client


class TestRestore:
    def test_instance_attribute_tool_is_put_back(self) -> None:
        agent = InstanceToolAgent()

        with Intercept(agent) as ctx:
            ctx.on("search").respond("stubbed")
            assert agent.tool_search("x") == "stubbed"

        assert agent.__dict__["tool_search"] is _search_client
        assert agent.tool_search("x") == "client:x"

    def test_class_method_tool_leaves_no_instance_attribute(self) -> None:
        agent = ClassToolAgent()

        with Intercept(agent):
            assert "tool_search" in agent.__dict__

        assert "tool_search" not in agent.__dict__
        assert agent.tool_search("x") == "method:x"

    def test_mixed_agent(self) -> None:
        agent = MixedAgent()

        with Intercept(agent) as ctx:
            assert sorted(ctx.tool_names) == ["lookup", "search"]

        assert agent.__dict__ == {"tool_lookup": _search_client}
        assert agent.tool_search("x") == "method:x"
        assert agent.tool_lookup("x") == "client:x"

    def test_slots_agent(self) -> None:
        agent = SlotsAgent()

        with Intercept(agent) as ctx:
            ctx.on("search").respond("stubbed")
            assert agent.tool_search("x") == "stubbed"

        assert agent.tool_search is _search_client

    def test_restored_after_the_body_raises(self) -> None:
        agent = InstanceToolAgent()

        with pytest.raises(RuntimeError), Intercept(agent):
            raise RuntimeError("agent crashed")

        assert agent.tool_search is _search_client

    def test_nested_intercepts_unwind_in_order(self) -> None:
        agent = InstanceToolAgent()
        outer = Intercept(agent)
        inner = Intercept(agent)

        with outer:
            outer_wrapper = agent.tool_search
            with inner:
                agent.tool_search("x")
            assert agent.tool_search is outer_wrapper
            agent.tool_search("y")

        assert agent.tool_search is _search_client
        assert len(inner.calls) == 1
        assert len(outer.calls) == 2  # the inner wrapper passes through the outer one


class TestReuse:
    def test_reentering_an_active_intercept_raises(self) -> None:
        agent = InstanceToolAgent()
        ctx = Intercept(agent)

        with ctx:
            with pytest.raises(InterceptError, match="already active"), ctx:
                pass
            # The failed re-entry changed nothing.
            assert agent.tool_search("x") == "client:x"
            assert len(ctx.calls) == 1

        assert agent.tool_search is _search_client

    def test_sequential_reuse_starts_from_clean_records(self) -> None:
        agent = ClassToolAgent()
        ctx = Intercept(agent)
        ctx.on("search").respond_sequence(["a", "b"])

        with ctx:
            assert agent.tool_search() == "a"
            ctx.record_llm_call(tokens=5)

        with ctx:
            # Stubs are configuration and carry over; their sequence restarts.
            assert agent.tool_search() == "a"
            ctx.record_llm_call(tokens=5)
            assert len(ctx.calls) == 1
            assert ctx.trace.llm_calls == 1
            assert ctx.trace.total_tokens == 5

        assert "tool_search" not in agent.__dict__

    def test_previous_tests_invariant_limit_does_not_carry_over(self) -> None:
        agent = ClassToolAgent()
        ctx = Intercept(agent)

        @max_steps(1)
        def limited() -> None:
            with ctx:
                agent.tool_search()
                agent.tool_search()

        with pytest.raises(InvariantViolation, match="max_steps"):
            limited()

        # Same Intercept, no invariant this time: no limit.
        with ctx:
            for _ in range(3):
                agent.tool_search()
        assert len(ctx.calls) == 3

    def test_own_limit_and_invariant_limit_tightest_wins(self) -> None:
        agent = ClassToolAgent()
        ctx = Intercept(agent)
        ctx.set_step_limit(1)

        @max_steps(5)
        def loose_invariant() -> Any:
            with ctx:
                agent.tool_search()
                agent.tool_search()

        with pytest.raises(InvariantViolation, match="max allowed is 1"):
            loose_invariant()

        # set_step_limit is configuration: it still applies on the next use.
        with pytest.raises(InvariantViolation, match="max allowed is 1"), ctx:
            agent.tool_search()
            agent.tool_search()
