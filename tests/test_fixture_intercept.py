"""Which Intercepts an invariant checks when the Intercept comes from a fixture.

Review of #15, item 3: an Intercept opened by the test's own function-scoped
fixtures belongs to the test, and one held by a wider-scoped fixture doesn't.
"""

from __future__ import annotations

import pytest

AGENT_SOURCE = """
import pytest
from agenthesis import Intercept, max_steps, never_calls


class Agent:
    def tool_refund(self):
        return "REAL refund"

    def tool_search(self):
        return "results"
"""


def _run(pytester: pytest.Pytester, body: str, conftest: str | None = None) -> pytest.RunResult:
    if conftest is not None:
        pytester.makeconftest(AGENT_SOURCE + conftest)
    pytester.makepyfile(AGENT_SOURCE + body)
    return pytester.runpytest("-p", "no:cacheprovider", "-p", "no:randomly")


class TestFunctionScopedFixture:
    """Criterion 1: the reviewer's two tests, through a function-scoped fixture."""

    def test_clean_test_passes_and_violation_fails(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
@pytest.fixture
def ctx():
    agent = Agent()
    with Intercept(agent) as c:
        yield agent, c


@never_calls("refund")
def test_fixture_intercept_violation(ctx):
    agent, c = ctx
    agent.tool_refund()


@never_calls("refund")
def test_fixture_intercept_clean(ctx):
    agent, c = ctx
    agent.tool_search()
""",
        )
        result.assert_outcomes(passed=1, failed=1)
        result.stdout.fnmatch_lines(["*InvariantViolation: ?never_calls? Tool 'refund' was *ed*"])
        result.stdout.no_fnmatch_line("*no trace to check*")

    def test_runtime_limits_apply_to_a_fixture_intercept(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
@pytest.fixture
def ctx():
    agent = Agent()
    with Intercept(agent):
        yield agent


@max_steps(1)
def test_too_many_steps(ctx):
    ctx.tool_search()
    ctx.tool_search()
    raise AssertionError("the second call should have been stopped")
""",
        )
        result.assert_outcomes(failed=1)
        result.stdout.fnmatch_lines(["*InvariantViolation*max_steps*"])
        result.stdout.no_fnmatch_line("*should have been stopped*")

    def test_limits_end_with_the_test(self, pytester: pytest.Pytester) -> None:
        # The fixture's teardown uses the agent again; the test's max_steps
        # must not follow the Intercept out of the test.
        result = _run(
            pytester,
            """
@pytest.fixture
def ctx():
    agent = Agent()
    with Intercept(agent) as c:
        yield agent
        agent.tool_search()
        agent.tool_search()
        assert len(c.calls) == 3


@max_steps(1)
def test_one_step(ctx):
    ctx.tool_search()
""",
        )
        result.assert_outcomes(passed=1)

    def test_trace_starts_with_the_test(self, pytester: pytest.Pytester) -> None:
        # A call the fixture makes while setting up isn't part of the test.
        result = _run(
            pytester,
            """
@pytest.fixture
def ctx():
    agent = Agent()
    with Intercept(agent):
        agent.tool_refund()
        yield agent


@never_calls("refund")
def test_search_only(ctx):
    ctx.tool_search()
""",
        )
        result.assert_outcomes(passed=1)


class TestWiderScopedFixture:
    """Criterion 2: a wider-scoped fixture's Intercept is not the test's."""

    @pytest.mark.parametrize("scope", ["module", "class", "session"])
    def test_relying_on_it_alone_fails_with_a_clear_message(
        self, pytester: pytest.Pytester, scope: str
    ) -> None:
        result = _run(
            pytester,
            f"""
AGENT = Agent()


@pytest.fixture(scope="{scope}")
def shared():
    with Intercept(AGENT):
        yield AGENT


class TestShared:
    @never_calls("refund")
    def test_uses_shared(self, shared):
        shared.tool_search()
""",
        )
        result.assert_outcomes(failed=1)
        result.stdout.fnmatch_lines(
            [
                "*opened outside this test's scope*",
                "*Open an Intercept in the test or in a function-scoped fixture*",
            ]
        )
        result.stdout.no_fnmatch_line("*no Intercept was opened*")

    def test_its_own_intercept_is_checked_beside_a_module_one(
        self, pytester: pytest.Pytester
    ) -> None:
        result = _run(
            pytester,
            """
SHARED, OWN = Agent(), Agent()


@pytest.fixture(scope="module")
def shared():
    with Intercept(SHARED):
        yield SHARED


@never_calls("refund")
def test_refund_on_the_shared_agent_is_not_this_tests(shared):
    shared.tool_refund()
    with Intercept(OWN):
        OWN.tool_search()


@never_calls("refund")
def test_refund_on_its_own_agent_fails(shared):
    with Intercept(OWN):
        OWN.tool_refund()
""",
        )
        result.assert_outcomes(passed=1, failed=1)
        result.stdout.fnmatch_lines(["*test_refund_on_its_own_agent_fails*"])


class TestFixtureOrder:
    """Criterion 3: the plugin's marker is set up before the user's fixtures."""

    USE = """
@never_calls("refund")
def test_violation(ctx):
    ctx.tool_refund()


@never_calls("refund")
def test_clean(ctx):
    ctx.tool_search()
"""

    def test_conftest_autouse_fixture(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
@pytest.fixture
def ctx(agent_in_conftest):
    return agent_in_conftest
"""
            + self.USE,
            conftest="""

@pytest.fixture(autouse=True)
def agent_in_conftest():
    agent = Agent()
    with Intercept(agent):
        yield agent
""",
        )
        result.assert_outcomes(passed=1, failed=1)
        result.stdout.fnmatch_lines(["*InvariantViolation: ?never_calls? Tool 'refund' was *ed*"])

    def test_module_autouse_fixture(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
@pytest.fixture(autouse=True)
def agent_in_module():
    agent = Agent()
    with Intercept(agent):
        yield agent


@pytest.fixture
def ctx(agent_in_module):
    return agent_in_module
"""
            + self.USE,
        )
        result.assert_outcomes(passed=1, failed=1)

    def test_fixture_through_usefixtures(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
AGENT = Agent()


@pytest.fixture
def opens():
    with Intercept(AGENT):
        yield


@pytest.mark.usefixtures("opens")
@never_calls("refund")
def test_violation():
    AGENT.tool_refund()
""",
        )
        result.assert_outcomes(failed=1)
        result.stdout.fnmatch_lines(["*InvariantViolation*"])


class TestTeardown:
    """Criterion 4: a fixture that closes its Intercept in teardown isn't a leak."""

    def test_with_block_around_yield(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
@pytest.fixture
def ctx():
    agent = Agent()
    with Intercept(agent):
        yield agent


def test_plain(ctx):
    ctx.tool_search()


@never_calls("refund")
def test_decorated(ctx):
    ctx.tool_search()
""",
        )
        result.assert_outcomes(passed=2)

    def test_closed_by_a_finalizer(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
@pytest.fixture
def ctx(request):
    agent = Agent()
    c = Intercept(agent).__enter__()
    request.addfinalizer(lambda: c.__exit__(None, None, None))
    return agent


@never_calls("refund")
def test_decorated(ctx):
    ctx.tool_search()
""",
        )
        result.assert_outcomes(passed=1)

    def test_closed_by_a_conftest_autouse_fixture(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
def test_plain(agent_in_conftest):
    agent_in_conftest.tool_search()
""",
            conftest="""

@pytest.fixture(autouse=True)
def agent_in_conftest():
    agent = Agent()
    with Intercept(agent):
        yield agent
""",
        )
        result.assert_outcomes(passed=1)

    def test_a_real_leak_is_still_caught(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
@pytest.fixture
def leaky():
    agent = Agent()
    Intercept(agent).__enter__()
    return agent


def test_leaks(leaky):
    leaky.tool_search()


def test_next():
    assert Agent().tool_refund() == "REAL refund"
""",
        )
        result.assert_outcomes(passed=2, errors=1)
        result.stdout.fnmatch_lines(["*1 open Intercept(s)*"])


class TestConsecutiveTests:
    """Criterion 5: through the fixture path, each test sees only its own calls."""

    def test_second_test_sees_only_its_own_calls(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
@pytest.fixture
def ctx():
    agent = Agent()
    with Intercept(agent):
        yield agent


def test_first_refunds(ctx):
    ctx.tool_refund()
    ctx.tool_refund()


@never_calls("refund")
@max_steps(2)
def test_second_searches(ctx):
    ctx.tool_search()
    ctx.tool_search()


@max_steps(2)
def test_third_searches(ctx):
    ctx.tool_search()
    ctx.tool_search()
""",
        )
        result.assert_outcomes(passed=3)

    def test_same_intercept_object_across_tests(self, pytester: pytest.Pytester) -> None:
        # Even if the fixture hands out one Intercept object every time, the
        # second test's invariants don't see the first test's calls.
        result = _run(
            pytester,
            """
AGENT = Agent()
CTX = Intercept(AGENT)


@pytest.fixture
def ctx():
    with CTX:
        yield AGENT


@max_steps(2)
def test_first(ctx):
    ctx.tool_search()
    ctx.tool_search()


@never_calls("refund")
@max_steps(2)
def test_second(ctx):
    ctx.tool_search()
    ctx.tool_search()
""",
        )
        result.assert_outcomes(passed=2)


class TestHypothesisExamples:
    """With one session per example, a fixture Intercept restarts per example."""

    @pytest.mark.parametrize("above", [True, False])
    def test_each_example_sees_only_its_own_calls(
        self, pytester: pytest.Pytester, above: bool
    ) -> None:
        stack = (
            "@max_steps(2)\n@given(st.integers())"
            if above
            else "@given(st.integers())\n@max_steps(2)"
        )
        result = _run(
            pytester,
            f"""
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@pytest.fixture
def ctx():
    agent = Agent()
    with Intercept(agent):
        yield agent


@settings(max_examples=20, suppress_health_check=[HealthCheck.function_scoped_fixture])
{stack}
def test_two_calls_per_example(ctx, n):
    ctx.tool_search()
    ctx.tool_search()
""",
        )
        result.assert_outcomes(passed=1)


class TestPoliciesOnFixtureIntercept:
    """A fixture Intercept enforces call policies as one opened in the test does."""

    def test_forbidden_tool_never_runs(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
RAN = []


class Refunder(Agent):
    def tool_refund(self):
        RAN.append("refund")
        return "REAL refund"


@pytest.fixture
def ctx():
    agent = Refunder()
    with Intercept(agent):
        yield agent


@never_calls("refund")
def test_refund(ctx):
    ctx.tool_refund()


def test_it_never_ran():
    assert RAN == []
""",
        )
        result.assert_outcomes(passed=1, failed=1)
        result.stdout.fnmatch_lines(["*Tool 'refund' was blocked*"])

    def test_policies_end_with_the_test(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
@pytest.fixture
def ctx():
    agent = Agent()
    with Intercept(agent):
        yield agent
        agent.tool_refund()


@never_calls("refund")
def test_search(ctx):
    ctx.tool_search()
""",
        )
        result.assert_outcomes(passed=1)

    def test_tool_the_intercept_cannot_see_is_rejected(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
class Hidden:
    def tool_search(self):
        return "results"

    def refund(self):
        return "REAL refund"


@pytest.fixture
def ctx():
    agent = Hidden()
    with Intercept(agent):
        yield agent


@never_calls("refund")
def test_refund(ctx):
    ctx.refund()
""",
        )
        result.assert_outcomes(failed=1)
        result.stdout.fnmatch_lines(["*InterceptError*names 'refund'*not visible*"])


class TestSwallowedBreachOnFixtureIntercept:
    """A runtime breach through a fixture Intercept fails the test, once."""

    def test_swallowed_abort_still_fails_the_test(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
@pytest.fixture
def ctx():
    agent = Agent()
    with Intercept(agent):
        yield agent


@max_steps(1)
def test_swallows(ctx):
    try:
        ctx.tool_search()
        ctx.tool_search()
    except BaseException:
        pass
""",
        )
        result.assert_outcomes(failed=1)
        result.stdout.fnmatch_lines(["*InvariantViolation*max_steps*"])


class TestLiveSamples:
    """In live mode, each sample's session restarts a fixture Intercept's trace."""

    def test_each_sample_sees_only_its_own_calls(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
from agenthesis import live


@pytest.fixture
def ctx():
    agent = Agent()
    with Intercept(agent):
        yield agent


@live(cases=[{"n": 1}, {"n": 2}], samples=3, min_pass=1.0, failures_dir=None)
@max_steps(2)
def test_two_calls_per_sample(ctx, n):
    ctx.tool_search()
    ctx.tool_search()
""",
        )
        result.assert_outcomes(passed=1)
        # Calls from earlier samples are not setup calls.
        result.stdout.no_fnmatch_line("*AgenthesisWarning*")


class TestSetupCallsWarning:
    """Setup calls stay out of the trace, but running the agent there is flagged."""

    def test_calls_during_fixture_setup_warn(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
@pytest.fixture
def ctx():
    agent = Agent()
    with Intercept(agent) as c:
        agent.tool_refund()
        c.record_llm_call(tokens=5)
        yield agent


@never_calls("refund")
def test_search_only(ctx):
    ctx.tool_search()
""",
        )
        result.assert_outcomes(passed=1, warnings=1)
        result.stdout.fnmatch_lines(
            [
                "*AgenthesisWarning: An Intercept on Agent recorded 1 tool call(s), "
                "1 LLM call(s) during fixture setup*Run the agent in the test body*",
            ]
        )

    def test_quiet_fixture_does_not_warn(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
@pytest.fixture
def ctx():
    agent = Agent()
    with Intercept(agent):
        yield agent


@never_calls("refund")
def test_search_only(ctx):
    ctx.tool_search()


def test_undecorated(ctx):
    ctx.tool_refund()
""",
        )
        result.assert_outcomes(passed=2)
        result.stdout.no_fnmatch_line("*AgenthesisWarning*")

    def test_warning_can_be_made_an_error(self, pytester: pytest.Pytester) -> None:
        pytester.makepyfile(
            AGENT_SOURCE
            + """
@pytest.fixture
def ctx():
    agent = Agent()
    with Intercept(agent):
        agent.tool_search()
        yield agent


@never_calls("refund")
def test_search_only(ctx):
    ctx.tool_search()
"""
        )
        run = pytester.runpytest(
            "-p", "no:cacheprovider", "-W", "error::agenthesis.AgenthesisWarning"
        )
        run.assert_outcomes(failed=1)
        run.stdout.fnmatch_lines(["*AgenthesisWarning*fixture setup*"])


class TestSetupWarningAcrossExamples:
    """Only calls made before the first example count as setup calls."""

    def test_later_examples_do_not_warn(self, pytester: pytest.Pytester) -> None:
        result = _run(
            pytester,
            """
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@pytest.fixture
def ctx():
    agent = Agent()
    with Intercept(agent):
        yield agent


@settings(max_examples=10, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.integers())
@max_steps(2)
def test_two_calls_per_example(ctx, n):
    ctx.tool_search()
    ctx.tool_search()
""",
        )
        result.assert_outcomes(passed=1)
        result.stdout.no_fnmatch_line("*AgenthesisWarning*")
