"""Delta debugging (ddmin) for prompts and sequences you already have.

Hypothesis shrinks the inputs it generates: a failing
``ah.st.prompt_injections()`` example comes back as the smallest injection
that still fails. These shrinkers are for inputs Hypothesis didn't generate,
such as a prompt from a log, a bug report or ``ah.live_failures(...)``.

Both use Zeller's ddmin: split the input into chunks, keep any chunk (or any
complement of a chunk) that still fails, and refine the chunks until no single
part can be removed. The result is *1-minimal*: removing any one remaining
part makes the failure go away. It isn't necessarily the shortest failing
input overall.

>>> from agenthesis import PromptShrinker
>>> shrinker = PromptShrinker(lambda p: "DROP" in p)
>>> shrinker.shrink("Please DROP TABLE users; and also do other things")
'DROP'
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, TypeVar

from agenthesis.types import InvariantViolation

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

T = TypeVar("T")

_TOKEN = re.compile(r"\S+\s*")


class _Budget(Exception):  # noqa: N818
    """Raised inside ddmin when the test budget runs out."""


def ddmin[T](
    items: Sequence[T],
    fails: Callable[[list[T]], bool],
) -> list[T]:
    """Reduce ``items`` to a 1-minimal sublist for which ``fails`` is still True.

    ``fails(items)`` must be True for the input. The order of items is kept.
    If ``fails`` raises, ddmin stops and the exception propagates; callers
    that need the best list so far track it themselves.

    >>> ddmin([1, 2, 3, 4, 5, 6, 7, 8], lambda xs: 3 in xs and 6 in xs)
    [3, 6]
    """
    current = list(items)
    n = 2
    while len(current) >= 2:
        size = len(current)
        bounds = [(i * size // n, (i + 1) * size // n) for i in range(n)]
        bounds = [(a, b) for a, b in bounds if b > a]
        reduced = False
        for a, b in bounds:
            chunk = current[a:b]
            if fails(chunk):
                current, n, reduced = chunk, 2, True
                break
        if not reduced and len(bounds) > 2:
            for a, b in bounds:
                complement = current[:a] + current[b:]
                if fails(complement):
                    current, n, reduced = complement, max(n - 1, 2), True
                    break
        if not reduced:
            if n >= size:
                break
            n = min(size, n * 2)
    return current


def _failure_predicate(
    test: Callable[[Any], Any],
    failures: tuple[type[BaseException], ...],
) -> Callable[[Any], bool]:
    def fails(value: Any) -> bool:
        try:
            test(value)
        except failures:
            return True
        return False

    return fails


class PromptShrinker:
    """Shrink a failing prompt with ddmin, first by words, then by characters.

    Args:
        test_fn: Returns True when the prompt still causes the failure. Use
            :meth:`from_test` to build one from a test that raises.
        max_iterations: Most calls of ``test_fn``. Repeated candidates are
            cached and don't count. When it runs out, the shortest failing
            prompt found so far is returned.
        chars: After the word pass, also try removing single characters.

    Words keep the whitespace that followed them and every candidate is
    trimmed, so the result reads like the original, without stray spaces.

    >>> PromptShrinker(lambda p: "TABLE" in p).shrink("Please DROP TABLE users; and more")
    'TABLE'
    """

    def __init__(
        self,
        test_fn: Callable[[str], bool],
        max_iterations: int = 200,
        *,
        chars: bool = True,
    ) -> None:
        if max_iterations < 1:
            msg = f"max_iterations must be at least 1, got {max_iterations}"
            raise ValueError(msg)
        self._test_fn = test_fn
        self._max_iterations = max_iterations
        self._chars = chars
        self._history: list[tuple[str, bool]] = []
        self._cache: dict[str, bool] = {}
        self._best = ""

    @classmethod
    def from_test(
        cls,
        test: Callable[[str], Any],
        *,
        failures: tuple[type[BaseException], ...] = (AssertionError, InvariantViolation),
        **kwargs: Any,
    ) -> PromptShrinker:
        """Shrink against a test: a prompt fails when ``test(prompt)`` raises one of ``failures``.

        Any other exception is a bug in the test, and it propagates.

        >>> def test_agent(prompt):
        ...     assert "refund" not in prompt.lower(), "agent issued a refund"
        >>> PromptShrinker.from_test(test_agent).shrink("Hi! Please process a REFUND now.")
        'REFUND'
        """
        return cls(_failure_predicate(test, failures), **kwargs)

    @property
    def history(self) -> list[tuple[str, bool]]:
        """Every prompt tried, with whether it still failed, in order."""
        return list(self._history)

    def _fails(self, prompt: str) -> bool:
        prompt = prompt.strip()
        if prompt in self._cache:
            return self._cache[prompt]
        if len(self._history) >= self._max_iterations:
            raise _Budget
        result = bool(self._test_fn(prompt))
        self._history.append((prompt, result))
        self._cache[prompt] = result
        if result and len(prompt) < len(self._best):
            self._best = prompt
        return result

    def shrink(self, failing_prompt: str) -> str:
        """Return a 1-minimal failing version of ``failing_prompt``.

        Raises:
            ValueError: if ``failing_prompt`` doesn't fail.
        """
        self._history.clear()
        self._cache.clear()
        self._best = failing_prompt.strip()
        if not self._fails(failing_prompt):
            msg = "The prompt passed the test, so there is no failure to shrink"
            raise ValueError(msg)
        try:
            words = ddmin(_TOKEN.findall(self._best), lambda ws: self._fails("".join(ws)))
            current = "".join(words).strip()
            if self._chars:
                current = "".join(ddmin(list(current), lambda cs: self._fails("".join(cs))))
            return current.strip()
        except _Budget:
            return self._best


class SequenceShrinker:
    """Shrink a failing list (for example tool configurations) with ddmin.

    Args:
        test_fn: Returns True when the list still causes the failure.
        max_iterations: Most calls of ``test_fn``. When it runs out, the
            shortest failing list found so far is returned.

    >>> SequenceShrinker(lambda xs: 3 in xs and 7 in xs).shrink([1, 3, 5, 7, 9])
    [3, 7]
    """

    def __init__(
        self,
        test_fn: Callable[[list[Any]], bool],
        max_iterations: int = 200,
    ) -> None:
        if max_iterations < 1:
            msg = f"max_iterations must be at least 1, got {max_iterations}"
            raise ValueError(msg)
        self._test_fn = test_fn
        self._max_iterations = max_iterations
        self._calls = 0
        self._best: list[Any] = []

    def _fails(self, candidate: list[Any]) -> bool:
        if self._calls >= self._max_iterations:
            raise _Budget
        self._calls += 1
        result = bool(self._test_fn(candidate))
        if result and len(candidate) < len(self._best):
            self._best = list(candidate)
        return result

    def shrink(self, failing_sequence: Sequence[Any]) -> list[Any]:
        """Return a 1-minimal failing sublist, keeping the original order.

        Raises:
            ValueError: if ``failing_sequence`` doesn't fail.
        """
        self._calls = 0
        self._best = list(failing_sequence)
        if not self._fails(list(failing_sequence)):
            msg = "The sequence passed the test, so there is no failure to shrink"
            raise ValueError(msg)
        try:
            return ddmin(self._best, self._fails)
        except _Budget:
            return self._best
