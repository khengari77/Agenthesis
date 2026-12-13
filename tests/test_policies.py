"""Forbidden tools are blocked before they run; unseen tools fail (issue #3)."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import agenthesis as ah
from agenthesis.intercept import Intercept
from agenthesis.properties import never_calls, requires_before
from agenthesis.types import InterceptError, InvariantViolation


class RefundAgent:
    """Exposes tools via the tool_ prefix and records real side effects."""

    def __init__(self) -> None:
        self.ledger: list[str] = []

    def tool_refund(self) -> str:
        self.ledger.append("MONEY MOVED")
        return "refunded"

    def tool_verify(self) -> str:
        self.ledger.append("verified")
        return "ok"

    def tool_search(self) -> str:
        return "REAL"


class HiddenRefundAgent:
    """'refund' is a plain method, so the default resolver doesn't see it."""

    def __init__(self) -> None:
        self.ledger: list[str] = []

    def refund(self) -> str:
        self.ledger.append("MONEY MOVED")
        return "refunded"

    def tool_search(self) -> str:
        return "REAL"


class TestNeverCallsBlocks:
    def test_forbidden_tool_never_runs(self) -> None:
        """Repro: the refund used to execute before the violation was raised."""
        agent = RefundAgent()

        @never_calls("refund")
        def run_test() -> None:
            with Intercept(agent):
                agent.tool_refund()

        with pytest.raises(InvariantViolation, match="never_calls"):
            run_test()
        assert agent.ledger == []

    def test_denied_call_is_recorded(self) -> None:
        agent = RefundAgent()
        seen: list[Intercept] = []

        @never_calls("refund")
        def run_test() -> None:
            with Intercept(agent) as ctx:
                seen.append(ctx)
                agent.tool_refund(42)

        with pytest.raises(InvariantViolation) as excinfo:
            run_test()
        (call,) = seen[0].trace.tool_calls
        assert call.name == "refund"
        assert call.was_denied is True
        assert call.arguments == {"args": (42,), "kwargs": {}}
        assert excinfo.value.trace is not None
        assert excinfo.value.trace.tool_calls[-1].was_denied

    def test_swallowed_denial_still_fails(self) -> None:
        agent = RefundAgent()

        @never_calls("refund")
        def run_test() -> None:
            # A careless agent swallows even BaseException.
            with Intercept(agent), contextlib.suppress(BaseException):
                agent.tool_refund()

        with pytest.raises(InvariantViolation, match="never_calls"):
            run_test()
        assert agent.ledger == []

    def test_stubbed_forbidden_tool_is_also_blocked(self) -> None:
        agent = RefundAgent()
        stub_calls: list[int] = []

        @never_calls("refund")
        def run_test() -> None:
            with Intercept(agent) as ctx:
                ctx.on("refund").respond_with(lambda *a, **k: stub_calls.append(1))
                agent.tool_refund()

        with pytest.raises(InvariantViolation):
            run_test()
        assert stub_calls == []

    def test_async_forbidden_tool_never_runs(self) -> None:
        ran: list[bool] = []

        async def refund() -> str:
            ran.append(True)
            return "refunded"

        tools: dict[str, Any] = {"refund": refund}

        @never_calls("refund")
        def run_test() -> None:
            with Intercept(tools=tools):
                asyncio.run(tools["refund"]())

        with pytest.raises(InvariantViolation, match="never_calls"):
            run_test()
        assert ran == []

    def test_blocking_inside_hypothesis_examples(self) -> None:
        @settings(max_examples=20, database=None)
        @ah.never_calls("refund")
        @given(prompt=st.sampled_from(["hi", "refund me"]))
        def run_test(prompt: str) -> None:
            agent = RefundAgent()
            with Intercept(agent):
                if "refund" in prompt:
                    agent.tool_refund()
                assert agent.ledger == []

        with pytest.raises(InvariantViolation, match="never_calls"):
            run_test()


class TestRequiresBeforeBlocks:
    def test_out_of_order_call_never_runs(self) -> None:
        agent = RefundAgent()

        @requires_before("verify", "refund")
        def run_test() -> None:
            with Intercept(agent):
                agent.tool_refund()

        with pytest.raises(InvariantViolation, match="requires_before"):
            run_test()
        assert agent.ledger == []

    def test_in_order_call_runs(self) -> None:
        agent = RefundAgent()

        @requires_before("verify", "refund")
        def run_test() -> None:
            with Intercept(agent):
                agent.tool_verify()
                agent.tool_refund()

        run_test()
        assert agent.ledger == ["verified", "MONEY MOVED"]


class TestUnseenTools:
    def test_never_calls_on_unresolved_method_fails_before_it_runs(self) -> None:
        """Repro: a plain refund() method used to run and the test passed."""
        agent = HiddenRefundAgent()

        @never_calls("refund")
        def run_test() -> None:
            with Intercept(agent):
                agent.refund()

        with pytest.raises(InterceptError, match="not visible to the Intercept") as excinfo:
            run_test()
        assert "['search']" in str(excinfo.value)
        assert agent.ledger == []

    def test_requires_before_on_unresolved_method_fails(self) -> None:
        agent = HiddenRefundAgent()

        @requires_before("search", "refund")
        def run_test() -> None:
            with Intercept(agent):
                agent.refund()

        with pytest.raises(InterceptError, match="Resolved tools: \\['search'\\]"):
            run_test()
        assert agent.ledger == []

    def test_unknown_name_fails_when_test_finishes(self) -> None:
        agent = RefundAgent()

        @never_calls("refnud")  # typo
        def run_test() -> None:
            with Intercept(agent):
                agent.tool_search()

        with pytest.raises(InterceptError, match="\\['refnud'\\].*Resolved tools"):
            run_test()

    def test_name_resolved_by_another_intercept_is_accepted(self) -> None:
        """Multi-agent: a tool only one of the agents has is still a valid name."""
        refunder = RefundAgent()

        class SearchOnly:
            def tool_search(self) -> str:
                return "REAL"

        searcher = SearchOnly()

        @never_calls("verify")
        def run_test() -> None:
            with Intercept(searcher):
                searcher.tool_search()
            with Intercept(refunder):
                refunder.tool_search()

        run_test()


class TestOnValidation:
    def test_on_unknown_tool_raises(self) -> None:
        """Repro: on() for a plain method used to create a stub that never ran."""
        agent = HiddenRefundAgent()
        with Intercept(agent) as ctx, pytest.raises(InterceptError, match="Resolved tools"):
            ctx.on("refund").respond("STUB")

    def test_on_lists_resolved_names(self) -> None:
        agent = RefundAgent()
        with Intercept(agent) as ctx, pytest.raises(InterceptError) as excinfo:
            ctx.on("serach")
        assert "['refund', 'search', 'verify']" in str(excinfo.value)

    def test_stub_before_enter_binds_original(self) -> None:
        agent = RefundAgent()
        ctx = Intercept(agent)
        ctx.on("search").passthrough()
        with ctx:
            assert agent.tool_search() == "REAL"
        assert ctx.trace.tool_calls[0].name == "search"

    def test_stub_before_enter_with_unknown_name_raises_on_enter(self) -> None:
        agent = RefundAgent()
        ctx = Intercept(agent)
        ctx.on("nope").respond(1)
        with pytest.raises(InterceptError, match="\\['nope'\\]"), ctx:
            pass
        assert "tool_search" not in agent.__dict__
