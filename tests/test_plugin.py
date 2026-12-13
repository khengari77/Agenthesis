"""Tests for the pytest plugin: failing-example extraction and report output (issue #9)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agenthesis.plugin import _extract_failing_example, _find_invariant_violation
from agenthesis.types import InvariantViolation

if TYPE_CHECKING:
    import pytest

HYPOTHESIS_NOTE = "Failing test case: test_fn(\n    prompt='0000',\n    n=2,\n)"


def _violation() -> InvariantViolation:
    return InvariantViolation(invariant="max_steps", message="too many steps")


class TestExtractFailingExample:
    def test_reads_current_hypothesis_note(self) -> None:
        exc = _violation()
        exc.add_note(HYPOTHESIS_NOTE)
        exc.add_note("Explanation:")

        assert _extract_failing_example(exc) == "test_fn(\n    prompt='0000',\n    n=2,\n)"

    def test_reads_older_falsifying_example_label(self) -> None:
        exc = Exception("Falsifying example: test_fn(prompt='hello world', n=1)")
        assert _extract_failing_example(exc) == "test_fn(prompt='hello world', n=1)"

    def test_keeps_all_arguments_not_only_prompt(self) -> None:
        exc = _violation()
        exc.add_note("Failing test case: test_fn(query='x', retries=3)")
        assert _extract_failing_example(exc) == "test_fn(query='x', retries=3)"

    def test_nested_parentheses(self) -> None:
        exc = _violation()
        exc.add_note("Failing test case: test_fn(pair=(1, (2, 3)), s='a)')")
        assert _extract_failing_example(exc) == "test_fn(pair=(1, (2, 3)), s='a)')"

    def test_walks_exception_chain(self) -> None:
        inner = _violation()
        inner.add_note("Failing test case: func(prompt='nested')")
        outer = RuntimeError("wrapper")
        outer.__cause__ = inner

        assert _extract_failing_example(outer) == "func(prompt='nested')"

    def test_prefers_the_reported_violation_in_a_group(self) -> None:
        other = ValueError("unrelated")
        other.add_note("Failing test case: t(n=1)")
        violation = _violation()
        violation.add_note("Failing test case: t(n=2)")
        group = ExceptionGroup("Hypothesis found 2 distinct failures.", [other, violation])

        assert _extract_failing_example(group, prefer=violation) == "t(n=2)"

    def test_returns_none_for_non_hypothesis(self) -> None:
        assert _extract_failing_example(Exception("some other error")) is None

    def test_no_infinite_loop_on_cycle(self) -> None:
        exc = Exception("no match")
        exc.__cause__ = exc
        assert _extract_failing_example(exc) is None


class TestFindInvariantViolation:
    def test_direct(self) -> None:
        violation = _violation()
        assert _find_invariant_violation(violation) is violation

    def test_inside_exception_group(self) -> None:
        violation = _violation()
        group = ExceptionGroup("2 failures", [ValueError("x"), violation])
        assert _find_invariant_violation(group) is violation

    def test_nested_group_and_cause(self) -> None:
        violation = _violation()
        wrapper = RuntimeError("wrapped")
        wrapper.__cause__ = violation
        group = ExceptionGroup("outer", [ExceptionGroup("inner", [wrapper])])
        assert _find_invariant_violation(group) is violation

    def test_none_when_absent(self) -> None:
        assert _find_invariant_violation(ValueError("x")) is None


FAILING_TEST = """
import agenthesis as ah
from hypothesis import strategies as st
from agenthesis.intercept import Intercept
from agenthesis.properties import max_steps


class Agent:
    def tool_search(self, q=""):
        return "ok"


@max_steps(1)
@ah.given(prompt=st.text(), n=st.integers(0, 5))
def test_steps(prompt, n):
    agent = Agent()
    with Intercept(agent):
        for _ in range(n):
            agent.tool_search("q")
"""

PASSING_TESTS = """
import agenthesis as ah
from hypothesis import strategies as st
from agenthesis.intercept import Intercept
from agenthesis.properties import max_steps


class Agent:
    def tool_search(self, q=""):
        return "ok"


@max_steps(3)
@ah.given(prompt=st.text(), max_examples=4)
def test_agent(prompt):
    agent = Agent()
    with Intercept(agent):
        agent.tool_search(prompt)


def test_plain():
    assert 1 + 1 == 2
"""


class TestPluginOutput:
    def test_failing_test_shows_minimal_arguments(self, pytester: pytest.Pytester) -> None:
        pytester.makepyfile(FAILING_TEST)
        result = pytester.runpytest("-p", "no:cacheprovider")

        result.assert_outcomes(failed=1)
        out = result.stdout.str()
        assert "Agenthesis" in out
        assert "INVARIANT VIOLATION: max_steps" in out
        # Hypothesis shrinks to the smallest failing example: n=2, all args shown.
        result.stdout.re_match_lines([r".*Failing example:.*", r".*test_steps\(.*"])
        assert "n=2," in out
        assert "prompt=" in out

    def test_plain_test_gets_no_extra_output(self, pytester: pytest.Pytester) -> None:
        pytester.makepyfile("def test_plain():\n    assert True\n")
        with_plugin = pytester.runpytest("-p", "no:cacheprovider")
        without_plugin = pytester.runpytest("-p", "no:cacheprovider", "-p", "no:agenthesis")

        with_plugin.assert_outcomes(passed=1)
        assert "Agenthesis" not in with_plugin.stdout.str()
        assert "PASSED" not in with_plugin.stdout.str()
        assert "\x1b[" not in with_plugin.stdout.str() + with_plugin.stderr.str()
        assert with_plugin.stderr.str() == without_plugin.stderr.str()
        assert len(with_plugin.stdout.lines) == len(without_plugin.stdout.lines)

    def test_passing_agenthesis_tests_are_quiet_by_default(self, pytester: pytest.Pytester) -> None:
        pytester.makepyfile(PASSING_TESTS)
        result = pytester.runpytest("-p", "no:cacheprovider")

        result.assert_outcomes(passed=2)
        assert "Agenthesis" not in result.stdout.str()
        assert "examples" not in result.stdout.str() + result.stderr.str()

    def test_report_flag_lists_only_agenthesis_tests(self, pytester: pytest.Pytester) -> None:
        pytester.makepyfile(PASSING_TESTS)
        result = pytester.runpytest("-p", "no:cacheprovider", "--agenthesis-report")

        result.assert_outcomes(passed=2)
        result.stdout.fnmatch_lines(
            [
                "*= Agenthesis =*",
                "PASSED test_report_flag_lists_only_agenthesis_tests.py::test_agent "
                "(4 examples; invariants: max_steps)",
            ]
        )
        assert "::test_plain" not in result.stdout.str()


class TestAutoShrinkIntegration:
    def test_auto_shrink_produces_shorter_input(self) -> None:
        """Verify auto-shrinking produces a result no longer than the original."""
        from agenthesis.shrink import PromptShrinker

        def test_fn(p: str) -> bool:
            return "fail" in p

        shrinker = PromptShrinker(test_fn, max_iterations=20)
        result = shrinker.shrink("this will fail because of the keyword")

        assert "fail" in result
        assert len(result) <= len("this will fail because of the keyword")
