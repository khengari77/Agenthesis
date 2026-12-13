"""Per-test invariant sessions: no state may leak between tests (issue #1)."""

from __future__ import annotations

import functools
import sys
from typing import TYPE_CHECKING

import pytest

from agenthesis._context import InvariantSession, get_active_intercept, snapshot_state
from agenthesis.intercept import Intercept
from agenthesis.properties import max_steps, never_calls, output_matches_schema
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
        # The old Intercept had a step limit of 1, so two recorded steps would
        # raise. After exit the callbacks must not reach it at all.
        handler.on_tool_start({"name": "search"}, "q")
        handler.on_tool_start({"name": "search"}, "q")
        assert ctx._step_counter == 0
        assert ctx.calls == []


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
        assert snapshot_state() == ((), ())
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


class TestWiderScopedFixtures:
    """Review of #15, item 1: the plugin must not tear down another fixture's Intercept."""

    @pytest.mark.parametrize("scope", ["module", "class", "session"])
    def test_intercept_held_by_a_wider_fixture_stays_stubbed(
        self, pytester: pytest.Pytester, scope: str
    ) -> None:
        pytester.makepyfile(
            f"""
            import pytest
            from agenthesis import Intercept

            SIDE_EFFECTS = []

            class Agent:
                def tool_refund(self):
                    SIDE_EFFECTS.append("REAL REFUND EXECUTED")
                    return "REAL"

            AGENT = Agent()

            @pytest.fixture(scope="{scope}")
            def stubbed():
                with Intercept(AGENT) as c:
                    c.on("refund").respond("STUBBED")
                    yield c

            class TestRefunds:
                def test_one(self, stubbed):
                    assert AGENT.tool_refund() == "STUBBED", SIDE_EFFECTS

                def test_two(self, stubbed):
                    assert AGENT.tool_refund() == "STUBBED", SIDE_EFFECTS
            """
        )
        result = pytester.runpytest("-p", "no:cacheprovider")
        result.assert_outcomes(passed=2)

    def test_a_leak_next_to_a_module_fixture_is_still_caught(
        self, pytester: pytest.Pytester
    ) -> None:
        pytester.makepyfile(
            """
            import pytest
            from agenthesis import Intercept

            class Agent:
                def tool_refund(self):
                    return "REAL"

            HELD, LEAKY = Agent(), Agent()

            @pytest.fixture(scope="module")
            def stubbed():
                with Intercept(HELD) as c:
                    c.on("refund").respond("STUBBED")
                    yield c

            def test_leaks(stubbed):
                Intercept(LEAKY).__enter__()

            def test_held_one_still_stubbed(stubbed):
                assert HELD.tool_refund() == "STUBBED"
                assert LEAKY.tool_refund() == "REAL"
            """
        )
        result = pytester.runpytest("-p", "no:cacheprovider")
        result.assert_outcomes(passed=2, errors=1)
        result.stdout.fnmatch_lines(["*1 open Intercept(s)*"])


class _SearchAgent:
    def tool_search(self) -> str:
        return "results"

    def tool_refund(self) -> str:
        return "refunded"


def _two_searches() -> None:
    agent = _SearchAgent()
    with Intercept(agent):
        agent.tool_search()
        agent.tool_search()


class TestDecoratingNeverMutates:
    """Review of #15, item 2: decorating a function must not change it."""

    def test_decorating_a_runner_returns_a_new_object(self) -> None:
        safe_run = never_calls("refund")(_two_searches)
        strict_run = max_steps(1)(safe_run)

        assert strict_run is not safe_run
        safe_run()  # still only checks never_calls, so 2 steps are fine
        with pytest.raises(InvariantViolation, match="max_steps"):
            strict_run()

    def test_a_wraps_decorator_in_between_keeps_invariants_apart(self) -> None:
        def log_calls(fn):  # type: ignore[no-untyped-def]
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):  # type: ignore[no-untyped-def]
                return fn(*args, **kwargs)

            return wrapper

        inner = never_calls("refund")(_two_searches)
        outer = max_steps(1)(log_calls(inner))

        inner()  # max_steps(1) belongs to outer only
        with pytest.raises(InvariantViolation, match="max_steps"):
            outer()

    def test_a_retry_decorator_cannot_swallow_an_outer_violation(self) -> None:
        agent = _SearchAgent()
        attempts: list[int] = []

        def retry_once(fn):  # type: ignore[no-untyped-def]
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):  # type: ignore[no-untyped-def]
                try:
                    return fn(*args, **kwargs)
                except InvariantViolation:
                    return fn(*args, **kwargs)

            return wrapper

        @never_calls("refund")  # checks the whole retried run
        @retry_once
        @max_steps(10)
        def flaky() -> None:
            attempts.append(1)
            with Intercept(agent):
                if len(attempts) == 1:
                    agent.tool_refund()
                else:
                    agent.tool_search()

        with pytest.raises(InvariantViolation, match="never_calls"):
            flaky()


class TestSchemaNeedsJsonschemaUpFront:
    """Review of #15, item 4: a missing jsonschema fails before the agent runs."""

    def test_missing_jsonschema_fails_when_the_decorator_is_applied(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "jsonschema", None)
        ran: list[str] = []

        with pytest.raises(ImportError, match=r"agenthesis\[json\]"):

            @output_matches_schema({"type": "object"})
            def run_agent() -> str:
                ran.append("agent ran")
                return "{}"

        assert ran == []
