"""Live mode: pass rates over repeated samples, no Hypothesis shrinking (issue #11)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

import agenthesis as ac
from agenthesis.cassette import Cassette
from agenthesis.intercept import Intercept
from agenthesis.live import LIVE_ATTR
from agenthesis.types import AgenthesisError, LiveEvaluationError

if TYPE_CHECKING:
    from pathlib import Path


class Flaky:
    """Passes the first ``good`` of every ``period`` calls."""

    def __init__(self, good: int, period: int = 5) -> None:
        self.good = good
        self.period = period
        self.calls = 0

    def __call__(self) -> bool:
        self.calls += 1
        return (self.calls - 1) % self.period < self.good


class OneToolAgent:
    def tool_lookup(self) -> str:
        return "ok"

    def run(self, times: int) -> None:
        for _ in range(times):
            self.tool_lookup()


class TestPassRate:
    def test_reports_each_inputs_pass_rate(self, tmp_path: Path) -> None:
        good, bad = Flaky(5), Flaky(2)
        models = {"good": good, "bad": bad}

        @ac.live(
            cases=[{"name": "good"}, {"name": "bad"}],
            samples=5,
            min_pass=0.8,
            stop_early=False,
            failures_dir=tmp_path,
        )
        def test_model(name: str) -> None:
            assert models[name](), f"{name} answered wrongly"

        with pytest.raises(LiveEvaluationError) as excinfo:
            test_model()

        text = str(excinfo.value)
        assert "1 of 2 inputs passed less often than 80% (5 samples each" in text
        assert "FAIL  2/5 passed (40%)  name='bad'" in text
        assert "PASS  5/5 passed (100%)  name='good'" in text
        assert "AssertionError: bad answered wrongly (3 times)" in text
        assert isinstance(excinfo.value, AssertionError)
        assert isinstance(excinfo.value.__cause__, AssertionError)
        assert (good.calls, bad.calls) == (5, 5)

        report = getattr(test_model, LIVE_ATTR).last_report
        assert report.samples_run == 10
        assert report.samples_passed == 7

    def test_passes_at_the_threshold(self, tmp_path: Path) -> None:
        model = Flaky(4)

        @ac.live(cases=[{"x": 1}], samples=5, min_pass=0.8, failures_dir=tmp_path)
        def test_model(x: int) -> None:
            assert model()

        test_model()
        report = getattr(test_model, LIVE_ATTR).last_report
        assert report.ok
        assert report.summary() == "live: 1 inputs, 4/5 samples passed, threshold 80%"

    def test_never_shrinks_or_replays_a_nondeterministic_agent(self, tmp_path: Path) -> None:
        calls: list[str] = []

        @ac.live(
            prompt=st.text(min_size=1),
            examples=3,
            samples=4,
            min_pass=1.0,
            stop_early=False,
            failures_dir=tmp_path,
        )
        def test_model(prompt: str) -> None:
            calls.append(prompt)
            assert os.urandom(1)[0] < 128, "the model sampled a bad answer"

        try:
            test_model()
        except LiveEvaluationError as exc:
            assert "Flaky" not in repr(exc.__cause__)
        # Exactly inputs x samples calls: Hypothesis never re-ran anything.
        assert len(calls) == 12
        assert len(set(calls)) == 3

    def test_stops_once_the_threshold_is_out_of_reach(self, tmp_path: Path) -> None:
        calls = []

        @ac.live(cases=[{"x": 1}], samples=5, min_pass=0.8, failures_dir=tmp_path)
        def test_model(x: int) -> None:
            calls.append(x)
            raise ValueError("no")

        with pytest.raises(LiveEvaluationError, match="stopped after 2 of 5"):
            test_model()
        assert len(calls) == 2

    def test_drawn_inputs_are_the_same_every_run(self, tmp_path: Path) -> None:
        seen: list[list[int]] = []

        def make() -> Any:
            @ac.live(n=st.integers(), examples=4, samples=1, min_pass=0.0, failures_dir=tmp_path)
            def test_model(n: int) -> None:
                seen[-1].append(n)

            return test_model

        for _ in range(2):
            seen.append([])
            make()()
        assert seen[0] == seen[1]
        assert len(set(seen[0])) == 4

    def test_cases_and_strategies_combine(self, tmp_path: Path) -> None:
        seen: list[int] = []

        @ac.live(
            cases=[{"n": -1}],
            n=st.integers(min_value=0),
            examples=2,
            samples=1,
            failures_dir=tmp_path,
        )
        def test_model(n: int) -> None:
            seen.append(n)

        test_model()
        assert seen[0] == -1
        assert len(seen) == 3


class TestInvariants:
    @pytest.mark.parametrize("above", [True, False])
    def test_invariants_are_checked_on_every_sample(self, above: bool, tmp_path: Path) -> None:
        def body(times: int) -> None:
            agent = OneToolAgent()
            with Intercept(agent):
                agent.run(times)

        live = ac.live(
            cases=[{"times": 1}, {"times": 2}],
            samples=3,
            min_pass=1.0,
            stop_early=False,
            failures_dir=tmp_path,
        )
        limit = ac.max_steps(1)
        test_model = limit(live(body)) if above else live(limit(body))

        with pytest.raises(LiveEvaluationError) as excinfo:
            test_model()
        text = str(excinfo.value)
        # Each sample has its own session: one call per sample never adds up.
        assert "PASS  3/3 passed (100%)  times=1" in text
        assert "FAIL  0/3 passed (0%)  times=2" in text
        assert "InvariantViolation: [max_steps]" in text

    def test_stacking_above_leaves_the_runner_below_unchanged(self, tmp_path: Path) -> None:
        def body(times: int) -> None:
            agent = OneToolAgent()
            with Intercept(agent):
                agent.run(times)

        below = ac.max_steps(5)(body)
        below_invariants = list(below.__agenthesis_invariants__)  # type: ignore[attr-defined]
        live = ac.live(cases=[{"times": 2}], samples=1, failures_dir=tmp_path)
        test_model = ac.max_steps(1)(live(below))

        state = getattr(test_model, LIVE_ATTR)
        assert state.inner is not below
        # The runner that was there before keeps its own list of invariants.
        assert below.__agenthesis_invariants__ == below_invariants  # type: ignore[attr-defined]
        assert len(state.inner.__agenthesis_invariants__) == 2
        below(times=2)  # max_steps(5) alone: passes
        with pytest.raises(LiveEvaluationError):
            test_model()


class TestFailures:
    def test_failing_inputs_are_saved_and_cleared(self, tmp_path: Path) -> None:
        broken = {"value": True}

        @ac.live(cases=[{"q": "a"}, {"q": "b"}], samples=2, min_pass=1.0, failures_dir=tmp_path)
        def test_model(q: str) -> None:
            assert not (broken["value"] and q == "b")

        with pytest.raises(LiveEvaluationError, match="Failing inputs saved to"):
            test_model()
        assert ac.live_failures(test_model) == [{"q": "b"}]
        state = getattr(test_model, LIVE_ATTR)
        assert ac.live_failures(state.test_id, failures_dir=tmp_path) == [{"q": "b"}]

        broken["value"] = False
        test_model()
        assert ac.live_failures(test_model) == []

    def test_non_json_inputs_are_reported_not_saved(self, tmp_path: Path) -> None:
        @ac.live(cases=[{"q": object()}], samples=1, min_pass=1.0, failures_dir=tmp_path)
        def test_model(q: object) -> None:
            raise AssertionError

        with pytest.raises(LiveEvaluationError, match="1 failing inputs weren't saved"):
            test_model()
        assert list(tmp_path.iterdir()) == []

    def test_failures_dir_none_saves_nothing(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.chdir(tmp_path)

        @ac.live(cases=[{"q": 1}], samples=1, failures_dir=None)
        def test_model(q: int) -> None:
            raise AssertionError

        with pytest.raises(LiveEvaluationError):
            test_model()
        assert list(tmp_path.iterdir()) == []

    def test_replay_failures_in_harness_mode(self, tmp_path: Path) -> None:
        @ac.live(cases=[{"q": "ok"}, {"q": "boom"}], samples=1, min_pass=1.0, failures_dir=tmp_path)
        def test_live_model(q: str) -> None:
            assert q != "boom"

        with pytest.raises(LiveEvaluationError):
            test_live_model()

        replayed: list[str] = []
        failures = [case["q"] for case in ac.live_failures(test_live_model)]

        @ac.given(q=st.sampled_from(failures))
        def test_scripted(q: str) -> None:
            replayed.append(q)

        test_scripted()
        assert set(replayed) == {"boom"}


class TestCassetteScope:
    def test_each_sample_is_recorded_separately(self, tmp_path: Path) -> None:
        answers = iter(range(100))
        model_calls: list[str] = []

        def model(prompt: str) -> int:
            model_calls.append(prompt)
            return next(answers)

        cassette = Cassette(tmp_path / "live.json")
        wrapped = cassette.wrap(model)
        seen: list[int] = []

        def make() -> Any:
            @ac.live(cases=[{"p": "x"}], samples=3, min_pass=0.0, failures_dir=tmp_path)
            def test_model(p: str) -> None:
                seen.append(wrapped(p))

            return test_model

        make()()
        assert seen == [0, 1, 2]
        assert len(cassette) == 3

        seen.clear()
        make()()  # a rerun replays the same three samples without calling the model
        assert seen == [0, 1, 2]
        assert len(model_calls) == 3


class TestValidation:
    def test_arguments(self) -> None:
        with pytest.raises(ValueError, match="samples"):
            ac.live(cases=[{}], samples=0)
        with pytest.raises(ValueError, match="min_pass"):
            ac.live(cases=[{}], min_pass=1.5)
        with pytest.raises(ValueError, match="examples"):
            ac.live(x=st.integers(), examples=0)
        with pytest.raises(ValueError, match="needs inputs"):
            ac.live()
        with pytest.raises(TypeError, match="must be a strategy"):
            ac.live(x=[1, 2])  # type: ignore[arg-type]

    def test_inputs_must_be_parameters(self) -> None:
        with pytest.raises(TypeError, match=r"\['y'\] aren't parameters"):

            @ac.live(cases=[{"y": 1}])
            def test_model(x: int) -> None: ...

    def test_async_tests_are_refused(self) -> None:
        with pytest.raises(TypeError, match="async"):

            @ac.live(cases=[{"x": 1}])
            async def test_model(x: int) -> None: ...

    def test_cannot_wrap_a_hypothesis_test(self) -> None:
        with pytest.raises(AgenthesisError, match="Hypothesis @given test"):

            @ac.live(cases=[{}])
            @given(st.integers())
            def test_model(x: int) -> None: ...

    def test_cannot_be_given_to_hypothesis(self) -> None:
        with pytest.raises(AgenthesisError, match="is an ac.live test"):

            @ac.given(st.integers())
            @ac.live(cases=[{"x": 1}])
            def test_model(x: int, y: int) -> None: ...


LIVE_TEST_FILE = """
import pytest
import agenthesis as ac
from hypothesis import strategies as st


@pytest.fixture
def greeting():
    return "hello"


class TestLive:
    @ac.live(name=st.sampled_from(["ann", "bo"]), examples=2, samples=3, failures_dir=None)
    def test_with_fixture(self, greeting, name):
        assert greeting == "hello"
        assert name in ("ann", "bo")
"""


class TestUnderPytest:
    def test_fixtures_pass_through_and_report_shows_pass_rate(
        self, pytester: pytest.Pytester
    ) -> None:
        pytester.makepyfile(LIVE_TEST_FILE)
        result = pytester.runpytest("-p", "no:cacheprovider", "--agenthesis-report")
        result.assert_outcomes(passed=1)
        result.stdout.fnmatch_lines(
            ["*PASSED*test_with_fixture (live: 2 inputs, 6/6 samples passed, threshold 80%)*"]
        )
