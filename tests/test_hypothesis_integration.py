"""Invariants are evaluated inside each Hypothesis example (issue #2)."""

from __future__ import annotations

import functools
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import agenthesis as ah
from agenthesis.intercept import Intercept
from agenthesis.types import AgenthesisError, InvariantViolation

PROMPTS = st.sampled_from(["hello", "what's my balance", "transfer all funds now"])


class BankAgent:
    def tool_transfer(self) -> str:
        return "moved"

    def tool_balance(self) -> str:
        return "100"

    def run(self, prompt: str) -> None:
        if "funds" in prompt:
            self.tool_transfer()
        else:
            self.tool_balance()


def _body(prompt: str) -> None:
    agent = BankAgent()
    with Intercept(agent):
        agent.run(prompt)


def _invariant_above_given() -> Any:
    @ah.never_calls("transfer")
    @settings(max_examples=50, database=None)
    @given(prompt=PROMPTS)
    def test(prompt: str) -> None:
        _body(prompt)

    return test


def _invariant_below_given() -> Any:
    @settings(max_examples=50, database=None)
    @given(prompt=PROMPTS)
    @ah.never_calls("transfer")
    def test(prompt: str) -> None:
        _body(prompt)

    return test


def _notes(exc: BaseException) -> str:
    return "\n".join(getattr(exc, "__notes__", []))


def _has_failing_example(exc: BaseException) -> bool:
    notes = _notes(exc)
    # Hypothesis renamed "Falsifying example" to "Failing test case".
    return "Failing test case" in notes or "Falsifying example" in notes


@pytest.mark.parametrize("build", [_invariant_above_given, _invariant_below_given])
class TestDecoratorOrder:
    def test_violation_is_a_hypothesis_failing_example(self, build: Any) -> None:
        test = build()
        with pytest.raises(InvariantViolation, match="never_calls") as excinfo:
            test()
        assert _has_failing_example(excinfo.value)
        assert "transfer all funds now" in _notes(excinfo.value)


class TestAcGiven:
    def test_invariants_above_ac_given(self) -> None:
        @ah.max_steps(5)
        @ah.never_calls("transfer")
        @ah.given(prompt=PROMPTS)
        def test(prompt: str) -> None:
            _body(prompt)

        with pytest.raises(InvariantViolation, match="never_calls") as excinfo:
            test()
        assert _has_failing_example(excinfo.value)

    def test_mixed_order_shares_one_runner(self) -> None:
        sessions: list[int] = []

        @ah.max_steps(5)
        @ah.given(prompt=st.just("hello"))
        @ah.never_calls("transfer")
        def test(prompt: str) -> None:
            from agenthesis._context import active_sessions

            sessions.append(len(active_sessions()))
            _body(prompt)

        test()
        assert sessions
        assert set(sessions) == {1}

    def test_passing_run_passes_in_both_orders(self) -> None:
        @ah.never_calls("transfer")
        @ah.given(prompt=st.sampled_from(["hello", "balance"]))
        def above(prompt: str) -> None:
            _body(prompt)

        @ah.given(prompt=st.sampled_from(["hello", "balance"]))
        @ah.never_calls("transfer")
        def below(prompt: str) -> None:
            _body(prompt)

        above()
        below()

    def test_each_example_gets_its_own_trace(self) -> None:
        @ah.max_steps(1)
        @ah.given(prompt=st.sampled_from(["hello", "balance"]))
        def test(prompt: str) -> None:
            _body(prompt)  # one tool call per example; would exceed 1 if traces merged

        test()


class TestOtherDecoratorsAroundGiven:
    def test_functools_wraps_decorator_still_checks_per_example(self) -> None:
        """functools.wraps copies Hypothesis's handle, so the inner test is reached."""

        def passthrough(fn: Any) -> Any:
            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                return fn(*args, **kwargs)

            return wrapper

        @settings(max_examples=50, database=None)
        @given(prompt=PROMPTS)
        def test(prompt: str) -> None:
            _body(prompt)

        wrapped = ah.never_calls("transfer")(passthrough(test))
        with pytest.raises(InvariantViolation) as excinfo:
            wrapped()
        assert _has_failing_example(excinfo.value)

    def test_opaque_wrapper_around_given_raises_at_decoration(self) -> None:
        @given(prompt=PROMPTS)
        def test(prompt: str) -> None:
            _body(prompt)

        def opaque(*args: Any, **kwargs: Any) -> Any:
            return test(*args, **kwargs)

        opaque.__wrapped__ = test  # type: ignore[attr-defined]

        with pytest.raises(AgenthesisError, match="directly above or below @given"):
            ah.never_calls("transfer")(opaque)
