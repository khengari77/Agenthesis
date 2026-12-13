"""Tests for the DSPy metric bridge (issue #12)."""

from __future__ import annotations

from typing import Any

import pytest

import agenthesis as ah
from agenthesis.integrations.dspy import InvariantMetric, prediction_output
from agenthesis.types import AgenthesisError

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"}},
    "required": ["answer", "confidence"],
}


class Prediction:
    """Duck-typed dspy.Prediction (no dspy dependency needed)."""

    def __init__(self, **fields: Any) -> None:
        self._store = fields
        for key, value in fields.items():
            setattr(self, key, value)

    def toDict(self) -> dict[str, Any]:  # noqa: N802 (DSPy's name)
        return dict(self._store)


class Example:
    def __init__(self, **fields: Any) -> None:
        for key, value in fields.items():
            setattr(self, key, value)


EXAMPLE = Example(question="What is the capital of Libya?")


def _schema_invariant() -> ah.properties.Invariant:
    pytest.importorskip("jsonschema")
    return ah.output_matches_schema(SCHEMA)


class TestScoresThePrediction:
    def test_compliant_and_violating_predictions_score_differently(self) -> None:
        metric = InvariantMetric(_schema_invariant())
        good = Prediction(json='{"answer": "Tripoli", "confidence": 0.9}')
        bad = Prediction(json='{"answer": "Tripoli"}')
        assert metric(EXAMPLE, good) == 1.0
        assert metric(EXAMPLE, bad) == 0.0
        assert "output_matches_schema" in metric.violations(bad)[0]

    def test_check_functions(self) -> None:
        def short_answer(output: str) -> None:
            assert len(output) <= 10, "answer too long"

        metric = InvariantMetric(short_answer, field="answer")
        assert metric(EXAMPLE, Prediction(answer="Tripoli", reasoning="...")) == 1.0
        assert metric(EXAMPLE, Prediction(answer="The capital is Tripoli")) == 0.0
        assert metric.violations(Prediction(answer="x" * 20)) == ["short_answer: answer too long"]

    def test_all_checks_must_pass(self) -> None:
        def no_apology(output: str) -> None:
            assert "sorry" not in output.lower()

        metric = InvariantMetric(_schema_invariant(), no_apology)
        assert metric(EXAMPLE, '{"answer": "Tripoli", "confidence": 1}') == 1.0
        assert metric(EXAMPLE, '{"answer": "Sorry", "confidence": 1}') == 0.0

    def test_example_is_not_rerun(self) -> None:
        calls: list[Any] = []
        metric = InvariantMetric(calls.append)
        metric(EXAMPLE, Prediction(output="hi"))
        assert calls == ["hi"]


class TestErrorsAreNotScores:
    def test_bug_in_check_is_raised(self) -> None:
        def buggy(output: str) -> None:
            raise KeyError("oops")

        with pytest.raises(KeyError):
            InvariantMetric(buggy)(EXAMPLE, "anything")

    def test_trace_invariant_without_intercept_is_raised(self) -> None:
        with pytest.raises(AgenthesisError, match="no Intercept"):
            InvariantMetric(ah.max_steps(3))(EXAMPLE, "anything")

    def test_needs_a_check(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            InvariantMetric()
        with pytest.raises(TypeError, match="invariant or a function"):
            InvariantMetric(42)  # type: ignore[arg-type]


class TestPredictionOutput:
    def test_defaults(self) -> None:
        assert prediction_output("text") == "text"
        assert prediction_output(Prediction(answer="a")) == "a"
        assert prediction_output({"output": "o", "other": 1}) == "o"
        assert prediction_output(Example(output="x")) == "x"

    def test_field(self) -> None:
        assert prediction_output(Prediction(answer="a", reasoning="r"), "reasoning") == "r"
        assert prediction_output({"answer": "a"}, "answer") == "a"
        with pytest.raises(AgenthesisError, match="no field 'missing'"):
            prediction_output(Prediction(answer="a"), "missing")

    def test_ambiguous_fields_need_a_field(self) -> None:
        with pytest.raises(AgenthesisError, match="pass field="):
            prediction_output(Prediction(answer="a", reasoning="r"))


class TestWithDSPy:
    def test_real_dspy_prediction(self) -> None:
        dspy = pytest.importorskip("dspy")

        def short_answer(output: str) -> None:
            assert len(output) <= 10

        metric = InvariantMetric(short_answer, field="answer")
        example = dspy.Example(question="Capital of Libya?").with_inputs("question")
        assert metric(example, dspy.Prediction(answer="Tripoli", reasoning="...")) == 1.0
        assert metric(example, dspy.Prediction(answer="It is Tripoli, of course")) == 0.0
        assert prediction_output(dspy.Prediction(answer="Tripoli")) == "Tripoli"
