"""Live mode: run a real model several times per input and check its pass rate.

Hypothesis can only shrink a test that fails the same way every time it
replays an input, and a live model doesn't. ``@ah.live`` therefore never hands
the agent to Hypothesis. It runs every input ``samples`` times, counts how
often the test passes, and fails when an input passes less often than
``min_pass``. Inputs come from ``cases=[...]`` and/or strategies; strategies
are only used to draw a fixed set of inputs up front (seeded, so the same
inputs come back on every run), never to shrink.

Failing inputs are saved, so you can replay them in harness mode with a
scripted model::

    @ah.live(samples=5, min_pass=0.8, prompt=ah.st.adversarial_prompts())
    @ah.never_calls("delete_records")
    def test_live_support_bot(prompt):
        ...

    @ah.given(prompt=st.sampled_from(ah.live_failures(test_live_support_bot) or ["hi"]))
    def test_replay_failures(prompt): ...
"""

from __future__ import annotations

import functools
import inspect
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hypothesis import HealthCheck, Phase, settings
from hypothesis import given as _hypothesis_given
from hypothesis import strategies as st

from agenthesis.cassette import _SCOPE, input_key
from agenthesis.types import AgentAbort, AgenthesisError, LiveEvaluationError

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Mapping, Sequence

LIVE_ATTR = "__agenthesis_live__"
DEFAULT_FAILURES_DIR = ".agenthesis/live_failures"


@dataclass
class CaseResult:
    """How one input did across its samples."""

    inputs: dict[str, Any]
    samples: int
    passed: int = 0
    run: int = 0
    failures: list[str] = field(default_factory=list)
    first_error: BaseException | None = None

    @property
    def pass_rate(self) -> float:
        return self.passed / self.run if self.run else 0.0

    @property
    def stopped_early(self) -> bool:
        return self.run < self.samples


@dataclass
class LiveReport:
    """The result of one run of an ``ah.live`` test."""

    test_id: str
    samples: int
    min_pass: float
    cases: list[CaseResult] = field(default_factory=list)
    saved_to: Path | None = None
    unsaved: int = 0

    def case_ok(self, case: CaseResult) -> bool:
        # Judge against the full sample count, so stopping early can't pass.
        return case.passed >= _needed(self.samples, self.min_pass)

    @property
    def failed_cases(self) -> list[CaseResult]:
        return [case for case in self.cases if not self.case_ok(case)]

    @property
    def ok(self) -> bool:
        return not self.failed_cases

    @property
    def samples_run(self) -> int:
        return sum(case.run for case in self.cases)

    @property
    def samples_passed(self) -> int:
        return sum(case.passed for case in self.cases)

    def summary(self) -> str:
        """One line, as the pytest plugin prints it for a passing test."""
        return (
            f"live: {len(self.cases)} inputs, {self.samples_passed}/{self.samples_run} samples "
            f"passed, threshold {self.min_pass:.0%}"
        )

    def render(self) -> str:
        failed = self.failed_cases
        lines = [
            f"Live evaluation of {self.test_id}: {len(failed)} of {len(self.cases)} inputs "
            f"passed less often than {self.min_pass:.0%} ({self.samples} samples each, "
            "no shrinking).",
        ]
        for case in sorted(self.cases, key=lambda c: (self.case_ok(c), c.pass_rate)):
            status = "PASS" if self.case_ok(case) else "FAIL"
            ran = f"{case.passed}/{case.run} passed ({case.pass_rate:.0%})"
            if case.stopped_early:
                ran += f", stopped after {case.run} of {case.samples}: threshold out of reach"
            lines.append(f"  {status}  {ran}  {_short(case.inputs)}")
            for message, count in _counted(case.failures):
                times = f" ({count} times)" if count > 1 else ""
                lines.append(f"        {message}{times}")
        if self.saved_to is not None:
            lines.append(
                f"Failing inputs saved to {self.saved_to}. Replay them with a scripted model "
                "via ah.live_failures(...)."
            )
        if self.unsaved:
            lines.append(f"{self.unsaved} failing inputs weren't saved because they aren't JSON.")
        return "\n".join(lines)


def _needed(samples: int, min_pass: float) -> int:
    return math.ceil(samples * min_pass - 1e-9)


def _short(inputs: Mapping[str, Any], width: int = 80) -> str:
    text = ", ".join(f"{name}={value!r}" for name, value in inputs.items())
    return text if len(text) <= width else text[: width - 3] + "..."


def _counted(messages: list[str]) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for message in messages:
        counts[message] = counts.get(message, 0) + 1
    return list(counts.items())


def _describe(exc: BaseException) -> str:
    first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {first_line}" if first_line else type(exc).__name__


def _test_id(fn: Callable[..., Any]) -> str:
    return f"{fn.__module__}.{fn.__qualname__}"


def _failures_path(test_id: str, failures_dir: str | os.PathLike[str]) -> Path:
    return Path(failures_dir) / (re.sub(r"[^\w.-]", "_", test_id) + ".json")


def _wraps_hypothesis(fn: Any) -> bool:
    seen: set[int] = set()
    current = fn
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "is_hypothesis_test", False):
            return True
        current = getattr(current, "__wrapped__", None)
    return False


class _LiveTest:
    """State behind an ``ah.live`` test. Invariant decorators wrap ``inner``."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        samples: int,
        min_pass: float,
        cases: list[dict[str, Any]],
        strategies: dict[str, st.SearchStrategy[Any]],
        examples: int,
        failures_dir: str | os.PathLike[str] | None,
        stop_early: bool,
    ) -> None:
        self.inner = fn
        self.test_id = _test_id(fn)
        self.samples = samples
        self.min_pass = min_pass
        self._explicit = cases
        self._strategies = strategies
        self._examples = examples
        self._drawn: list[dict[str, Any]] | None = None
        self.failures_dir = failures_dir
        self.stop_early = stop_early
        self.last_report: LiveReport | None = None

    def inputs(self) -> list[dict[str, Any]]:
        if self._drawn is None:
            self._drawn = self._draw() if self._strategies else []
        return [*self._explicit, *self._drawn]

    def _draw(self) -> list[dict[str, Any]]:
        """Draw a fixed, seeded set of inputs. Generation only: nothing runs, nothing shrinks."""
        drawn: dict[str, dict[str, Any]] = {}

        @settings(
            max_examples=self._examples * 5,
            phases=[Phase.generate],
            derandomize=True,
            database=None,
            deadline=None,
            suppress_health_check=list(HealthCheck),
        )
        @_hypothesis_given(st.fixed_dictionaries(self._strategies))
        def collect(case: dict[str, Any]) -> None:
            if len(drawn) < self._examples:
                drawn.setdefault(input_key(case), case)

        collect()
        return list(drawn.values())

    def run(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> LiveReport:
        report = LiveReport(self.test_id, self.samples, self.min_pass)
        needed = _needed(self.samples, self.min_pass)
        for case in self.inputs():
            result = CaseResult(inputs=case, samples=self.samples)
            key = input_key(case)
            for sample in range(self.samples):
                if self.stop_early and result.passed + (self.samples - sample) < needed:
                    break
                token = _SCOPE.set((self.test_id, key, sample))
                try:
                    self.inner(*args, **kwargs, **case)
                except AgentAbort as abort:
                    self._record_failure(result, abort.violation)
                except Exception as exc:  # any failure of the test counts against the input
                    self._record_failure(result, exc)
                else:
                    result.passed += 1
                finally:
                    _SCOPE.reset(token)
                    result.run += 1
            report.cases.append(result)
        self._save_failures(report)
        self.last_report = report
        return report

    @staticmethod
    def _record_failure(result: CaseResult, exc: BaseException) -> None:
        result.failures.append(_describe(exc))
        if result.first_error is None:
            result.first_error = exc

    def _save_failures(self, report: LiveReport) -> None:
        if self.failures_dir is None:
            return
        path = _failures_path(self.test_id, self.failures_dir)
        entries = []
        for case in report.failed_cases:
            try:
                json.dumps(case.inputs)
            except (TypeError, ValueError):
                report.unsaved += 1
                continue
            entries.append(
                {
                    "inputs": case.inputs,
                    "passed": case.passed,
                    "run": case.run,
                    "failures": case.failures,
                }
            )
        if not entries:
            path.unlink(missing_ok=True)  # everything passes now: drop stale failures
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"test": self.test_id, "min_pass": self.min_pass, "failing": entries}
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        report.saved_to = path


def live(
    *,
    samples: int = 5,
    min_pass: float = 0.8,
    cases: Sequence[Mapping[str, Any]] | None = None,
    examples: int = 5,
    failures_dir: str | os.PathLike[str] | None = DEFAULT_FAILURES_DIR,
    stop_early: bool = True,
    **strategies: st.SearchStrategy[Any],
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Evaluate a live model: run each input ``samples`` times and require a pass rate.

    A sample fails when the test raises (an assertion, an invariant violation
    or any other exception). The test fails when any input passes in fewer
    than ``min_pass`` of its samples, with a report of each input's pass rate
    and failure messages. Hypothesis never runs the agent, so nothing is
    replayed or shrunk.

    Args:
        samples: Runs per input.
        min_pass: Share of an input's samples that must pass (0.0 to 1.0).
        cases: Explicit inputs, each a dict of keyword arguments for the test.
        examples: How many inputs to draw from the strategies.
        failures_dir: Where failing inputs are saved, one JSON file per test
            (default ``.agenthesis/live_failures``). ``None`` saves nothing.
        stop_early: Stop sampling an input once it can no longer reach
            ``min_pass``, to save model calls.
        **strategies: Strategies for the test's arguments. Inputs are drawn
            once, with a fixed seed, so reruns use the same inputs.

    Other parameters of the test (``self``, pytest fixtures) are passed
    through. Invariant decorators can go above or below ``@ah.live``; they're
    checked on every sample.
    """
    if samples < 1:
        msg = f"samples must be at least 1, got {samples}"
        raise ValueError(msg)
    if not 0.0 <= min_pass <= 1.0:
        msg = f"min_pass must be between 0.0 and 1.0, got {min_pass!r}"
        raise ValueError(msg)
    if examples < 1:
        msg = f"examples must be at least 1, got {examples}"
        raise ValueError(msg)
    for name, value in strategies.items():
        if not isinstance(value, st.SearchStrategy):
            msg = (
                f"ah.live({name}=...) must be a strategy, got {type(value).__name__}. "
                "Pass fixed inputs as cases=[{...}]."
            )
            raise TypeError(msg)
    explicit = [dict(case) for case in (cases or [])]
    if not explicit and not strategies:
        msg = "ah.live needs inputs: pass cases=[{...}] and/or strategies as keyword arguments"
        raise ValueError(msg)

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        if inspect.iscoroutinefunction(fn):
            msg = "ah.live doesn't support async tests yet; call your async agent with asyncio.run"
            raise TypeError(msg)
        if _wraps_hypothesis(fn):
            msg = (
                f"{fn.__qualname__} is a Hypothesis @given test. ah.live runs a live model "
                "without Hypothesis (so nothing is shrunk); pass the strategies to ah.live "
                "instead of @given."
            )
            raise AgenthesisError(msg)

        signature = inspect.signature(fn)
        names = set(strategies)
        for case in explicit:
            names |= set(case)
        unknown = sorted(n for n in names if n not in signature.parameters)
        if unknown:
            msg = f"ah.live inputs {unknown} aren't parameters of {fn.__qualname__}"
            raise TypeError(msg)

        state = _LiveTest(
            fn,
            samples=samples,
            min_pass=min_pass,
            cases=explicit,
            strategies=dict(strategies),
            examples=examples,
            failures_dir=failures_dir,
            stop_early=stop_early,
        )

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> None:
            report = state.run(args, kwargs)
            if not report.ok:
                cause = next(
                    (c.first_error for c in report.failed_cases if c.first_error is not None),
                    None,
                )
                raise LiveEvaluationError(report.render()) from cause

        # The inputs come from ah.live, so pytest mustn't look for fixtures with their names.
        wrapper.__signature__ = signature.replace(  # type: ignore[attr-defined]
            parameters=[p for p in signature.parameters.values() if p.name not in names]
        )
        setattr(wrapper, LIVE_ATTR, state)
        # Invariant runners attach to state.inner, not to the wrapper.
        for attr in ("__agenthesis_invariants__", "__agenthesis_runs__"):
            wrapper.__dict__.pop(attr, None)
        return wrapper

    return decorator


def live_failures(
    test: Callable[..., Any] | str,
    *,
    failures_dir: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]]:
    """Inputs that failed the last run of an ``ah.live`` test, as keyword-argument dicts.

    Args:
        test: The ``ah.live`` test function, or its id (``module.qualname``).
        failures_dir: Where they were saved. Defaults to the test's own
            ``failures_dir``, else ``.agenthesis/live_failures``.

    Returns an empty list when nothing has failed (or the test hasn't run).
    """
    if isinstance(test, str):
        test_id = test
        directory = failures_dir if failures_dir is not None else DEFAULT_FAILURES_DIR
    else:
        state = getattr(test, LIVE_ATTR, None)
        test_id = state.test_id if state is not None else _test_id(test)
        own = state.failures_dir if state is not None else None
        directory = failures_dir if failures_dir is not None else own or DEFAULT_FAILURES_DIR
    path = _failures_path(test_id, directory)
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [entry["inputs"] for entry in data.get("failing", [])]
