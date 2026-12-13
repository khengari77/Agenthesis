"""Runtime limit breaches can't be swallowed by the agent (issue #4)."""

from __future__ import annotations

import contextlib
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import agenthesis as ah
from agenthesis.intercept import Intercept
from agenthesis.properties import max_llm_calls, max_steps
from agenthesis.types import AgentAbort, InvariantViolation


class LoopingAgent:
    """Feeds tool errors back to the 'model' like most agent loops do."""

    def __init__(self, iterations: int = 50) -> None:
        self.iterations = iterations
        self.real_calls = 0
        self.errors: list[str] = []

    def tool_search(self) -> str:
        self.real_calls += 1
        return "results"

    def run(self) -> None:
        for _ in range(self.iterations):
            try:
                self.tool_search()
            except Exception as e:  # noqa: BLE001
                self.errors.append(str(e))


class StubbornAgent(LoopingAgent):
    """Catches BaseException too, defeating the abort."""

    def run(self) -> None:
        for _ in range(self.iterations):
            try:
                self.tool_search()
            except BaseException as e:  # noqa: BLE001
                self.errors.append(type(e).__name__)


class TestAbortIsNotSwallowed:
    def test_except_exception_loop_stops_at_the_limit(self) -> None:
        """Repro: 50 real tool calls ran under @max_steps(3)."""
        agent = LoopingAgent()

        @max_steps(3)
        def run_test() -> None:
            with Intercept(agent):
                agent.run()

        with pytest.raises(InvariantViolation, match="max_steps") as excinfo:
            run_test()
        assert agent.real_calls == 3  # the 4th call was refused, not run
        assert agent.errors == []  # the agent never saw the abort as a tool error
        assert not isinstance(excinfo.value, AgentAbort)

    def test_base_exception_catcher_still_fails_and_tools_stay_refused(self) -> None:
        agent = StubbornAgent()

        @max_steps(3)
        def run_test() -> None:
            with Intercept(agent):
                agent.run()

        with pytest.raises(InvariantViolation, match="max_steps") as excinfo:
            run_test()
        assert agent.real_calls == 3
        assert set(agent.errors) == {"AgentAbort"}
        # The first violation is reported, not a later refusal.
        assert "took 4 steps" in str(excinfo.value)

    def test_swallowed_llm_limit_fails_post_mortem(self) -> None:
        agent = LoopingAgent()

        @max_llm_calls(1)
        def run_test() -> None:
            with Intercept(agent) as ctx:
                for _ in range(3):
                    with contextlib.suppress(BaseException):
                        ctx.record_llm_call()

        with pytest.raises(InvariantViolation, match="max_llm_calls"):
            run_test()

    def test_tool_calls_refused_after_an_llm_limit_trips(self) -> None:
        agent = LoopingAgent(iterations=5)

        @max_llm_calls(0)
        def run_test() -> None:
            with Intercept(agent) as ctx:
                with contextlib.suppress(BaseException):
                    ctx.record_llm_call()
                StubbornAgent.run(agent)

        with pytest.raises(InvariantViolation, match="max_llm_calls"):
            run_test()
        assert agent.real_calls == 0

    def test_standalone_intercept_converts_abort(self) -> None:
        agent = LoopingAgent()
        with pytest.raises(InvariantViolation, match="max_steps"), Intercept(agent) as ctx:
            ctx.set_step_limit(2)
            agent.run()
        assert agent.real_calls == 2

    def test_standalone_intercept_fails_when_abort_was_swallowed(self) -> None:
        agent = StubbornAgent()
        with pytest.raises(InvariantViolation, match="max_steps"), Intercept(agent) as ctx:
            ctx.set_step_limit(2)
            agent.run()

    def test_other_error_after_breach_reports_the_breach(self) -> None:
        agent = StubbornAgent()

        def run() -> None:
            with Intercept(agent) as ctx:
                ctx.set_step_limit(1)
                agent.run()
                raise ValueError("agent crashed later")

        with pytest.raises(InvariantViolation, match="max_steps") as excinfo:
            run()
        assert isinstance(excinfo.value.__cause__, ValueError)

    def test_reentering_resets_the_breach(self) -> None:
        agent = LoopingAgent(iterations=1)
        ctx = Intercept(agent)
        with pytest.raises(InvariantViolation), ctx:
            ctx.set_step_limit(0)
            agent.run()
        ctx.set_step_limit(5)
        with ctx:
            agent.run()
        assert ctx.tripped is None


class TestHypothesisStillShrinks:
    def test_breach_is_a_hypothesis_failing_example(self) -> None:
        @ah.max_steps(3)
        @settings(max_examples=50, database=None)
        @given(n=st.integers(min_value=0, max_value=20))
        def run_test(n: int) -> None:
            agent = LoopingAgent(iterations=n)
            with Intercept(agent):
                agent.run()

        with pytest.raises(InvariantViolation, match="max_steps") as excinfo:
            run_test()
        notes: Any = "\n".join(getattr(excinfo.value, "__notes__", []))
        assert "n=4" in notes  # shrunk to the smallest breaching input
