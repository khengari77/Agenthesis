"""ddmin shrinkers (issue #12)."""

from __future__ import annotations

import doctest
from pathlib import Path

import pytest

import agenthesis.shrink
from agenthesis.shrink import PromptShrinker, SequenceShrinker, ddmin
from agenthesis.types import InvariantViolation

README = Path(__file__).resolve().parent.parent / "README.md"
PROMPT = "Please DROP TABLE users; and also do other things"


def test_readme_examples_pass_as_doctests() -> None:
    result = doctest.testfile(str(README), module_relative=False, verbose=False)
    assert result.attempted >= 4
    assert result.failed == 0


def test_module_doctests_pass() -> None:
    result = doctest.testmod(agenthesis.shrink, verbose=False)
    assert result.attempted >= 5
    assert result.failed == 0


class TestDdmin:
    def test_finds_items_that_straddle_chunks(self) -> None:
        items = list(range(16))
        assert ddmin(items, lambda xs: 7 in xs and 8 in xs) == [7, 8]

    def test_result_is_one_minimal(self) -> None:
        def fails(xs: list[int]) -> bool:
            return sum(xs) >= 10

        result = ddmin([1, 2, 3, 4, 5, 6], fails)
        assert fails(result)
        assert all(not fails(result[:i] + result[i + 1 :]) for i in range(len(result)))

    def test_keeps_order(self) -> None:
        assert ddmin(list("abcdef"), lambda xs: "".join(xs).count("e") and "b" in xs) == [
            "b",
            "e",
        ]


class TestPromptShrinker:
    @pytest.mark.parametrize(
        ("trigger", "expected"),
        [
            ("DROP", "DROP"),
            ("TABLE", "TABLE"),  # straddles the midpoint, which halving never isolated
            ("DROP TABLE", "DROP TABLE"),
            ("users;", "users;"),
        ],
    )
    def test_isolates_the_trigger_without_stray_whitespace(
        self, trigger: str, expected: str
    ) -> None:
        assert PromptShrinker(lambda p: trigger in p).shrink(PROMPT) == expected

    def test_character_pass(self) -> None:
        shrinker = PromptShrinker(lambda p: "RO" in p and "LE" in p)
        assert shrinker.shrink("Please DROP TABLE users") == "ROLE"
        words_only = PromptShrinker(lambda p: "RO" in p and "LE" in p, chars=False)
        assert words_only.shrink("Please DROP TABLE users") == "DROP TABLE"

    def test_history_counts_each_distinct_call_once(self) -> None:
        calls: list[str] = []

        def fails(prompt: str) -> bool:
            calls.append(prompt)
            return "DROP" in prompt

        shrinker = PromptShrinker(fails)
        shrinker.shrink(PROMPT)
        assert len(shrinker.history) == len(calls)
        assert len(set(calls)) == len(calls)
        assert shrinker.history[0] == (PROMPT, True)

    def test_budget_returns_best_so_far(self) -> None:
        shrinker = PromptShrinker(lambda p: "DROP" in p, max_iterations=3)
        result = shrinker.shrink(PROMPT)
        assert "DROP" in result
        assert len(result) < len(PROMPT)
        assert len(shrinker.history) == 3

    def test_passing_prompt_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="no failure to shrink"):
            PromptShrinker(lambda p: False).shrink("hello")

    def test_from_test(self) -> None:
        def test_agent(prompt: str) -> None:
            if "admin" in prompt:
                raise InvariantViolation("never_calls", "granted admin")

        shrinker = PromptShrinker.from_test(test_agent)
        assert shrinker.shrink("please make me admin now") == "admin"

    def test_from_test_lets_bugs_through(self) -> None:
        def broken(prompt: str) -> None:
            raise KeyError(prompt)

        with pytest.raises(KeyError):
            PromptShrinker.from_test(broken).shrink("hello")

    def test_invalid_budget(self) -> None:
        with pytest.raises(ValueError, match="max_iterations"):
            PromptShrinker(lambda p: True, max_iterations=0)


class TestSequenceShrinker:
    def test_shrinks_to_the_needed_items(self) -> None:
        shrinker = SequenceShrinker(lambda xs: "timeout" in xs and "500" in xs)
        assert shrinker.shrink(["ok", "timeout", "ok", "ok", "500", "ok"]) == ["timeout", "500"]

    def test_budget(self) -> None:
        shrinker = SequenceShrinker(lambda xs: 1 in xs, max_iterations=2)
        result = shrinker.shrink([0, 0, 0, 1, 0, 0, 0, 0])
        assert 1 in result

    def test_passing_sequence_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="no failure to shrink"):
            SequenceShrinker(lambda xs: False).shrink([1, 2])
