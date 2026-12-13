"""Use Agenthesis invariants as a DSPy metric.

DSPy calls a metric as ``metric(example, prediction, trace=None)`` to score
what the program it is optimizing produced. :class:`InvariantMetric` scores
that *prediction*: it checks the prediction's output against output
invariants (``ac.output_matches_schema``, ``ac.output_matches_grammar``) or a
check function of your own. Works with duck-typed objects, so DSPy itself
isn't required.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from agenthesis._context import InvariantSession
from agenthesis.properties import Invariant
from agenthesis.types import AgenthesisError, InvariantViolation

if TYPE_CHECKING:
    from collections.abc import Callable

_MISSING = object()


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, _MISSING)
    value = getattr(obj, name, _MISSING)
    if value is _MISSING and hasattr(obj, "get"):
        try:
            return obj.get(name, _MISSING)
        except TypeError:
            return _MISSING
    return value


def prediction_output(prediction: Any, field: str | None = None) -> Any:
    """The value a metric should check from a DSPy prediction.

    With ``field``, that field of the prediction. Otherwise: a string as is,
    the only field of a ``dspy.Prediction`` (or mapping) with exactly one,
    or its ``output`` field.
    """
    if field is not None:
        value = _field(prediction, field)
        if value is _MISSING:
            msg = f"The prediction has no field {field!r}"
            raise AgenthesisError(msg)
        return value
    if isinstance(prediction, str):
        return prediction
    to_dict = getattr(prediction, "toDict", None)
    fields = to_dict() if callable(to_dict) else prediction
    if isinstance(fields, Mapping):
        if len(fields) == 1:
            return next(iter(fields.values()))
        if "output" in fields:
            return fields["output"]
        msg = (
            f"The prediction has fields {sorted(fields)}; pass field=... to say which one "
            "InvariantMetric should check"
        )
        raise AgenthesisError(msg)
    output = getattr(prediction, "output", _MISSING)
    return prediction if output is _MISSING else output


class InvariantMetric:
    """Score a DSPy prediction against invariants: 1.0 when they hold, else 0.0.

    Args:
        *checks: Output invariants such as ``ac.output_matches_schema(...)``,
            or functions that take the prediction's output and raise
            ``AssertionError`` or ``InvariantViolation`` when it's wrong.
        field: Which field of the prediction to check (see
            :func:`prediction_output` for the default).

    Example::

        metric = InvariantMetric(ac.output_matches_schema(SCHEMA), field="answer")
        optimizer = dspy.BootstrapFewShot(metric=metric)

    The score is 0.0 only for ``InvariantViolation`` and ``AssertionError``.
    Anything else (a bug in a check, or an invariant that needs an
    ``Intercept`` trace, like ``max_steps``) is raised, so it can't pass
    silently as a low score.
    """

    def __init__(
        self,
        *checks: Invariant | Callable[[Any], Any],
        field: str | None = None,
    ) -> None:
        if not checks:
            msg = "InvariantMetric needs at least one invariant or check function"
            raise ValueError(msg)
        self._invariants = [c for c in checks if isinstance(c, Invariant)]
        self._functions = [c for c in checks if not isinstance(c, Invariant)]
        for check in self._functions:
            if not callable(check):
                msg = f"Expected an invariant or a function, got {type(check).__name__}"
                raise TypeError(msg)
        self._field = field

    def violations(self, prediction: Any) -> list[str]:
        """Why the prediction fails, one message per failed check (empty when it passes)."""
        output = prediction_output(prediction, self._field)
        found: list[str] = []
        for invariant in self._invariants:
            with InvariantSession([invariant]) as session:
                try:
                    session.finish(output)
                except InvariantViolation as violation:
                    found.append(str(violation))
        for check in self._functions:
            try:
                check(output)
            except (InvariantViolation, AssertionError) as failure:
                first_line = str(failure).strip().splitlines()[0] if str(failure).strip() else ""
                name = getattr(check, "__name__", "check")
                found.append(f"{name}: {first_line}" if first_line else name)
        return found

    def __call__(self, example: Any, prediction: Any, trace: Any = None) -> float:
        return 0.0 if self.violations(prediction) else 1.0
