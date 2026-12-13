"""Weighted choices that Hypothesis can draw and shrink reliably.

Hypothesis doesn't draw floats uniformly (it favours edge values such as 0.0
and 1.0), so a ``floats() < p`` roll doesn't give probability ``p``. Wide
integer ranges are skewed towards small values too. Small ranges (0-99) are
drawn close to uniformly, so these helpers roll two of them as the digits of a
number from 0 to 9,999. Frequencies are close to the weights but not exact
(Hypothesis also replays edge cases), and failing examples shrink towards the
first option.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from hypothesis import strategies as st

if TYPE_CHECKING:
    from collections.abc import Sequence

# Resolution for weights: 1 part in 10,000, rolled as two digits 0-99.
_DIGIT = 100
_RESOLUTION = _DIGIT * _DIGIT


def _roll() -> st.SearchStrategy[int]:
    """A near-uniform integer in [0, 10,000) that shrinks towards 0."""
    digit = st.integers(min_value=0, max_value=_DIGIT - 1)
    return st.tuples(digit, digit).map(lambda d: d[0] * _DIGIT + d[1])


def integer_weights(weights: Sequence[float], *, name: str = "weights") -> list[int]:
    """Scale non-negative weights to integers that keep every non-zero weight."""
    if not weights:
        msg = f"{name} must not be empty"
        raise ValueError(msg)
    if any(w < 0 for w in weights):
        msg = f"{name} must not be negative, got {list(weights)}"
        raise ValueError(msg)
    total = float(sum(weights))
    if total <= 0:
        msg = f"{name} must add up to more than 0, got {list(weights)}"
        raise ValueError(msg)
    return [0 if w == 0 else max(1, round(w / total * _RESOLUTION)) for w in weights]


def weighted_choice[T](options: Sequence[T], weights: Sequence[float]) -> st.SearchStrategy[T]:
    """Pick one of ``options`` with (approximately) the given relative weights."""
    if len(options) != len(weights):
        msg = "options and weights must have the same length"
        raise ValueError(msg)
    scaled = integer_weights(weights)
    total = sum(scaled)
    choices = list(options)

    def pick(roll: int) -> T:
        position = roll * total // _RESOLUTION  # in [0, total)
        for option, weight in zip(choices, scaled, strict=True):
            if position < weight:
                return option
            position -= weight
        raise AssertionError("unreachable: position is below the total weight")

    return _roll().map(pick)


def chance(probability: float, *, name: str = "probability") -> st.SearchStrategy[bool]:
    """True with (approximately) ``probability``; exactly never at 0 and always at 1.

    Shrinks towards False.
    """
    if not 0.0 <= probability <= 1.0:
        msg = f"{name} must be between 0.0 and 1.0, got {probability!r}"
        raise ValueError(msg)
    hits = round(probability * _RESOLUTION)
    if hits == 0 and probability > 0:
        hits = 1
    if hits == _RESOLUTION:
        return st.just(True)
    if hits == 0:
        return st.just(False)
    return _roll().map(lambda roll: roll >= _RESOLUTION - hits)
