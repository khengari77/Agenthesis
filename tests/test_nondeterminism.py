"""ah.given explains a nondeterministic agent instead of a raw FlakyFailure (issue #11)."""

from __future__ import annotations

import pytest
from hypothesis import given, seed
from hypothesis import strategies as st
from hypothesis.errors import FlakyFailure

import agenthesis as ah
from agenthesis.types import NondeterministicAgentError


class SampledModel:
    """Like a live model: picks a bad tool once, then never again for the same input.

    Real sampling isn't seeded by Hypothesis (unlike ``random.random()``), so a
    replay of the failing input passes. This one does so every time, so the
    test doesn't depend on chance.
    """

    def __init__(self) -> None:
        self.calls = 0

    def picks_bad_tool(self) -> bool:
        self.calls += 1
        return self.calls == 3


class TestNondeterministicAgent:
    def test_flaky_failure_becomes_a_clear_error(self) -> None:
        model = SampledModel()

        @ah.given(st.text(min_size=1))
        def test_agent(prompt: str) -> None:
            assert not model.picks_bad_tool(), "agent picked the wrong tool"

        with pytest.raises(NondeterministicAgentError) as excinfo:
            test_agent()

        message = str(excinfo.value)
        assert "isn't deterministic" in message
        assert "ah.ScriptedLLM" in message
        assert "@ah.live" in message
        assert "Hypothesis said:" in message
        assert isinstance(excinfo.value.__cause__, FlakyFailure)

    def test_plain_hypothesis_still_raises_flaky(self) -> None:
        model = SampledModel()

        @given(st.text(min_size=1))
        def test_agent(prompt: str) -> None:
            assert not model.picks_bad_tool()

        with pytest.raises(FlakyFailure):
            test_agent()

    def test_deterministic_failures_are_untouched(self) -> None:
        @ah.given(st.integers())
        def test_agent(n: int) -> None:
            assert n < 10

        with pytest.raises(AssertionError) as excinfo:
            test_agent()
        assert not isinstance(excinfo.value, NondeterministicAgentError)

    def test_seed_above_ac_given_still_applies(self) -> None:
        drawn: list[list[int]] = []

        for _ in range(2):
            drawn.append([])

            @seed(1234)
            @ah.given(st.integers(), database=None)
            def test_agent(n: int) -> None:
                drawn[-1].append(n)

            test_agent()
        assert drawn[0] == drawn[1]
        assert len(drawn[0]) == 10

    def test_wrapper_keeps_hypothesis_attributes(self) -> None:
        @ah.given(st.integers())
        def test_agent(n: int) -> None: ...

        assert test_agent.is_hypothesis_test  # type: ignore[attr-defined]
        assert test_agent.hypothesis is test_agent.__wrapped__.hypothesis  # type: ignore[attr-defined]
