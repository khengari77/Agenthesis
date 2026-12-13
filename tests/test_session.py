"""Per-test invariant sessions: no state may leak between tests (issue #1)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from agenthesis._context import InvariantSession, get_active_intercept, leaked_state
from agenthesis.intercept import Intercept
from agenthesis.properties import max_steps, never_calls
from agenthesis.types import AgenthesisError, InvariantViolation

if TYPE_CHECKING:
    from agenthesis._testing import DummyAgent


class RefundAgent:
    def __init__(self) -> None:
        self.refunds: list[str] = []

    def tool_refund(self) -> str:
        self.refunds.append("MONEY MOVED")
        return "refunded"

    def tool_search(self) -> str:
        return "results"


class TestNoStaleState:
    def test_undecorated_intercept_does_not_leak_into_next_test(
        self, pytester: pytest.Pytester
    ) -> None:
        """Repro: an undecorated test's trace used to be checked by the next test."""
        pytester.makepyfile(
            """
            from agenthesis import Intercept, never_calls

            class Agent:
                def tool_refund(self):
                    return "refunded"

                def tool_search(self):
                    return "results"

            def test_a_undecorated():
                agent = Agent()
                with Intercept(agent):
                    agent.tool_refund()

            @never_calls("refund")
            def test_b_decorated():
                agent = Agent()
                with Intercept(agent):
                    agent.tool_search()
            """
        )
        result = pytester.runpytest("-p", "no:cacheprovider")
        result.assert_outcomes(passed=2)

    def test_check_without_intercept_raises_instead_of_reusing_old_trace(
        self, agent: DummyAgent
    ) -> None:
        """Repro: @max_steps(0) with no Intercept used to check the previous trace."""
        with Intercept(agent):
            agent.run("search for something")

        @max_steps(0)
        def run_test() -> None:
            agent.run("hello")

        with pytest.raises(AgenthesisError, match="no Intercept was opened") as excinfo:
            run_test()
        assert not isinstance(excinfo.value, InvariantViolation)

    def test_langchain_callback_after_exit_is_a_noop(self, agent: DummyAgent) -> None:
        """Repro: callbacks after an Intercept exited used to hit its old limits."""
        pytest.importorskip("langchain_core")
        from agenthesis.integrations.langchain import AgenthesisCallbackHandler

        with Intercept(agent) as ctx:
            ctx.set_step_limit(1)

        handler = AgenthesisCallbackHandler()
        handler.on_tool_start({"name": "search"}, "q")
        handler.on_tool_start({"name": "search"}, "q")
        assert ctx.trace.steps == 0


class TestSessionScoping:
    def test_each_call_gets_a_fresh_session(self) -> None:
        agent = RefundAgent()
        calls: list[bool] = []

        @never_calls("refund")
        def run_test(do_refund: bool) -> None:
            calls.append(do_refund)
            with Intercept(agent):
                if do_refund:
                    agent.tool_refund()
                else:
                    agent.tool_search()

        with pytest.raises(InvariantViolation, match="never_calls"):
            run_test(True)
        run_test(False)  # the earlier violating trace must not be re-checked
        assert calls == [True, False]

    def test_session_state_is_empty_after_a_run(self) -> None:
        agent = RefundAgent()

        @never_calls("refund")
        def run_test() -> None:
            with Intercept(agent):
                agent.tool_search()

        run_test()
        assert leaked_state() == ((), ())
        assert get_active_intercept() is None

    def test_stacked_decorators_share_one_session(self) -> None:
        agent = RefundAgent()
        seen: list[int] = []

        @max_steps(3)
        @never_calls("refund")
        def run_test() -> None:
            from agenthesis._context import active_sessions

            seen.append(len(active_sessions()))
            with Intercept(agent) as ctx:
                assert ctx._max_steps == 3

        run_test()
        assert seen == [1]

    def test_tightest_limit_wins(self) -> None:
        agent = RefundAgent()

        @max_steps(5)
        @max_steps(2)
        def run_test() -> None:
            with Intercept(agent) as ctx:
                assert ctx._max_steps == 2

        run_test()


class TestLeakedIntercept:
    def test_open_intercept_fails_the_decorated_test(self) -> None:
        agent = RefundAgent()
        original = RefundAgent.tool_refund

        @never_calls("refund")
        def run_test() -> None:
            Intercept(agent).__enter__()  # never exited

        with pytest.raises(AgenthesisError, match="Intercept left open"):
            run_test()
        # Tools were restored and nothing is left on the stack.
        assert "tool_refund" not in agent.__dict__
        assert type(agent).tool_refund is original
        assert get_active_intercept() is None

    def test_open_intercept_fails_an_undecorated_test(self, pytester: pytest.Pytester) -> None:
        pytester.makepyfile(
            """
            from agenthesis import Intercept
            from agenthesis._context import get_active_intercept

            class Agent:
                def tool_search(self):
                    return "results"

            def test_leaks():
                Intercept(Agent()).__enter__()

            def test_next_starts_clean():
                assert get_active_intercept() is None
            """
        )
        result = pytester.runpytest("-p", "no:cacheprovider")
        result.assert_outcomes(passed=2, errors=1)
        result.stdout.fnmatch_lines(["*Agenthesis state leaked out of the test*"])

    def test_session_exit_restores_without_raising_on_test_error(self) -> None:
        agent = RefundAgent()

        @never_calls("refund")
        def run_test() -> None:
            Intercept(agent).__enter__()
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            run_test()
        assert get_active_intercept() is None
        assert "tool_refund" not in agent.__dict__


class TestInterceptStack:
    def test_exiting_twice_raises(self) -> None:
        agent = RefundAgent()
        ctx = Intercept(agent)
        with ctx:
            pass
        with pytest.raises(AgenthesisError, match="not active"):
            ctx.__exit__(None, None, None)

    def test_nested_sessions_both_see_inner_intercepts(self) -> None:
        agent = RefundAgent()
        with InvariantSession([]) as outer, InvariantSession([]) as inner:
            with Intercept(agent) as ctx:
                pass
            assert inner.intercepts == [ctx]
        assert outer.intercepts == [ctx]
