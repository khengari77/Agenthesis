"""What max_steps counts, as the README documents it (issue #13)."""

from __future__ import annotations

import pytest

import agenthesis as ah
from agenthesis import Intercept, InvariantViolation


class Agent:
    def tool_search(self, query: str) -> str:
        return query


@pytest.fixture
def agent() -> Agent:
    return Agent()


def test_steps_are_tool_calls_by_default(agent: Agent) -> None:
    with Intercept(agent) as ctx:
        agent.tool_search("a")
        agent.tool_search("b")
    assert ctx.trace.steps == 2


def test_recorded_steps_replace_tool_calls(agent: Agent) -> None:
    with Intercept(agent) as ctx:
        ctx.record_step()
        agent.tool_search("a")
        agent.tool_search("b")
        agent.tool_search("c")
    assert ctx.trace.steps == 1
    assert len(ctx.calls) == 3


def test_max_steps_counts_tool_calls(agent: Agent) -> None:
    @ah.max_steps(2)
    def run() -> None:
        with Intercept(agent):
            for query in "abc":
                agent.tool_search(query)

    with pytest.raises(InvariantViolation, match="max_steps"):
        run()


def test_max_steps_counts_recorded_steps(agent: Agent) -> None:
    @ah.max_steps(2)
    def many_calls_few_steps() -> None:
        with Intercept(agent) as ctx:
            for _turn in range(2):
                ctx.record_step()
                for query in "abc":
                    agent.tool_search(query)

    many_calls_few_steps()  # 6 tool calls, 2 recorded steps

    @ah.max_steps(2)
    def too_many_steps() -> None:
        with Intercept(agent) as ctx:
            for _turn in range(3):
                ctx.record_step()

    with pytest.raises(InvariantViolation, match="3 steps"):
        too_many_steps()
