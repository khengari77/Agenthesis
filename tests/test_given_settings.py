"""ac.given merges settings over the agent defaults (issue #8)."""

from __future__ import annotations

import datetime
from typing import Any

import pytest
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.errors import InvalidArgument

import agenthesis as ac
from agenthesis.properties import max_steps


def _effective(fn: Any) -> settings:
    return fn._hypothesis_internal_use_settings


class TestDefaults:
    def test_plain_given_uses_agent_defaults(self) -> None:
        @ac.given(x=st.integers())
        def t(x: int) -> None:
            pass

        s = _effective(t)
        assert s.max_examples == 10
        assert s.deadline is None
        assert HealthCheck.too_slow in s.suppress_health_check


class TestKeywordOverrides:
    def test_max_examples_keeps_deadline_none(self) -> None:
        runs: list[int] = []

        @ac.given(x=st.integers(), max_examples=3)
        def t(x: int) -> None:
            runs.append(x)

        s = _effective(t)
        assert s.max_examples == 3
        assert s.deadline is None
        assert HealthCheck.too_slow in s.suppress_health_check
        t()
        assert 1 <= len(runs) <= 3

    def test_positional_strategies_with_overrides(self) -> None:
        @ac.given(st.integers(), deadline=datetime.timedelta(seconds=2))
        def t(x: int) -> None:
            pass

        s = _effective(t)
        assert s.deadline == datetime.timedelta(seconds=2)
        assert s.max_examples == 10
        t()

    def test_strategy_named_like_a_setting_is_still_a_strategy(self) -> None:
        seen: list[int] = []

        @ac.given(max_examples=st.just(7))
        def t(max_examples: int) -> None:
            seen.append(max_examples)

        assert _effective(t).max_examples == 10
        t()
        assert set(seen) == {7}

    def test_invalid_setting_value_is_reported(self) -> None:
        with pytest.raises(InvalidArgument):

            @ac.given(x=st.integers(), max_examples=0)
            def t(x: int) -> None:
                pass


class TestUserSettingsDecorator:
    def test_settings_below_given_is_merged(self) -> None:
        @ac.given(x=st.integers())
        @settings(max_examples=4)
        def t(x: int) -> None:
            pass

        s = _effective(t)
        assert s.max_examples == 4
        assert s.deadline is None  # agent default kept
        assert HealthCheck.too_slow in s.suppress_health_check

    def test_user_deadline_below_given_wins(self) -> None:
        @ac.given(x=st.integers())
        @settings(deadline=500)
        def t(x: int) -> None:
            pass

        s = _effective(t)
        assert s.deadline == datetime.timedelta(milliseconds=500)
        assert s.max_examples == 10

    def test_user_suppressed_health_checks_are_added_to(self) -> None:
        @ac.given(x=st.integers())
        @settings(suppress_health_check=[HealthCheck.filter_too_much])
        def t(x: int) -> None:
            pass

        suppressed = set(_effective(t).suppress_health_check)
        assert {HealthCheck.filter_too_much, HealthCheck.too_slow} <= suppressed

    def test_keyword_overrides_beat_settings_decorator(self) -> None:
        @ac.given(x=st.integers(), max_examples=2)
        @settings(max_examples=4)
        def t(x: int) -> None:
            pass

        assert _effective(t).max_examples == 2

    def test_settings_above_given_is_rejected_by_hypothesis(self) -> None:
        with pytest.raises(InvalidArgument, match="already been decorated"):

            @settings(max_examples=4)
            @ac.given(x=st.integers())
            def t(x: int) -> None:
                pass


class TestProfiles:
    def test_profile_loaded_after_import_is_respected(self) -> None:
        previous = settings.get_current_profile_name()
        settings.register_profile("agenthesis-test-derandomize", derandomize=True)
        settings.load_profile("agenthesis-test-derandomize")
        try:

            @ac.given(x=st.integers())
            def t(x: int) -> None:
                pass

            s = _effective(t)
            assert s.derandomize is True
            assert s.max_examples == 10
        finally:
            settings.load_profile(previous)


class TestWithInvariants:
    @pytest.mark.parametrize("invariant_on_top", [True, False])
    def test_settings_survive_invariant_attachment(self, invariant_on_top: bool) -> None:
        calls: list[str] = []

        def body(prompt: str) -> str:
            calls.append(prompt)
            return prompt

        if invariant_on_top:
            t = max_steps(5)(ac.given(prompt=st.text(), max_examples=3)(body))
        else:
            t = ac.given(prompt=st.text(), max_examples=3)(max_steps(5)(body))

        assert _effective(t).max_examples == 3
        assert _effective(t).deadline is None
