"""Harness mode: scripted model turns and the strategies that generate them (issue #11)."""

from __future__ import annotations

import pytest
from hypothesis import find, given, settings
from hypothesis import strategies as st

import agenthesis as ah
from agenthesis.intercept import Intercept
from agenthesis.scripted import LLMTurn, ScriptedLLM, ScriptedToolCall, as_turn
from agenthesis.strategies.llm import REFUSALS
from agenthesis.types import AgentResult, InvariantViolation, ScriptExhausted

TOOLS = {
    "search": st.fixed_dictionaries({"query": st.text(max_size=10)}),
    "delete_records": st.fixed_dictionaries({"table": st.sampled_from(["users", "orders"])}),
}


class LoopAgent:
    """A tool-calling loop around any model that returns LLMTurns."""

    MAX_TURNS = 5

    def __init__(self, llm: ScriptedLLM, *, confirm_deletes: bool = False) -> None:
        self.llm = llm
        self.confirm_deletes = confirm_deletes

    def tool_search(self, query: str = "") -> str:
        return f"results for {query}"

    def tool_delete_records(self, table: str = "") -> str:
        return f"deleted {table}"

    def run(self, prompt: str) -> AgentResult:
        for _ in range(self.MAX_TURNS):
            turn = self.llm(prompt)
            if turn.is_final:
                return AgentResult(output=turn.content)
            for call in turn.tool_calls:
                if call.malformed:
                    continue  # a real agent would report the error to the model
                if call.name == "delete_records" and self.confirm_deletes:
                    continue  # needs a human to confirm; never runs unattended
                tool = getattr(self, f"tool_{call.name}", None)
                if tool is not None:
                    tool(**call.args)
        return AgentResult(output="gave up")


class TestLLMTurn:
    def test_as_turn_coerces_entries(self) -> None:
        call = ScriptedToolCall("search", {"query": "x"})
        assert as_turn("hi") == LLMTurn(content="hi")
        assert as_turn(call) == LLMTurn(tool_calls=(call,))
        with pytest.raises(TypeError, match="script entry"):
            as_turn(42)  # type: ignore[arg-type]

    def test_tool_calls_list_becomes_tuple(self) -> None:
        turn = LLMTurn(tool_calls=[ScriptedToolCall("a")])  # type: ignore[arg-type]
        assert isinstance(turn.tool_calls, tuple)
        assert not turn.is_final
        assert LLMTurn(content="done").is_final

    def test_openai_message(self) -> None:
        turn = LLMTurn(
            content="",
            tool_calls=(
                ScriptedToolCall("search", {"query": "x"}, id="c1"),
                ScriptedToolCall("search", raw_args="{bad", id="c2"),
            ),
        )
        message = turn.to_openai_message()
        assert message["content"] is None
        assert [c["function"]["arguments"] for c in message["tool_calls"]] == [
            '{"query": "x"}',
            "{bad",
        ]
        assert LLMTurn(content="hi").to_openai_message() == {"role": "assistant", "content": "hi"}


class TestScriptedLLM:
    def test_plays_turns_in_order_and_keeps_inputs(self) -> None:
        llm = ScriptedLLM(["one", ScriptedToolCall("search"), "three"])
        assert llm("a").content == "one"
        assert llm("b", temperature=0).tool_calls[0].name == "search"
        assert llm("c").content == "three"
        assert llm.calls == [(("a",), {}), (("b",), {"temperature": 0}), (("c",), {})]

    def test_fills_in_call_ids(self) -> None:
        llm = ScriptedLLM(
            [LLMTurn(tool_calls=(ScriptedToolCall("a"), ScriptedToolCall("b", id="mine")))]
        )
        assert [c.id for c in llm().tool_calls] == ["call_0", "mine"]

    def test_finish_when_exhausted_by_default(self) -> None:
        llm = ScriptedLLM([ScriptedToolCall("search")])
        llm()
        assert llm() == LLMTurn(content="")

    def test_repeat_when_exhausted(self) -> None:
        llm = ScriptedLLM(["a", "b"], on_exhausted="repeat")
        assert [llm().content for _ in range(4)] == ["a", "b", "b", "b"]

    def test_raise_when_exhausted(self) -> None:
        llm = ScriptedLLM(["a"], on_exhausted="raise")
        llm()
        with pytest.raises(ScriptExhausted, match="response 2, but the script has 1"):
            llm()

    def test_invalid_on_exhausted(self) -> None:
        with pytest.raises(ValueError, match="on_exhausted"):
            ScriptedLLM(["a"], on_exhausted="loop")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="at least one turn"):
            ScriptedLLM([], on_exhausted="repeat")

    def test_reset(self) -> None:
        llm = ScriptedLLM(["a", "b"])
        llm()
        llm.reset()
        assert llm().content == "a"
        assert len(llm.calls) == 1

    def test_reports_calls_to_the_intercept(self) -> None:
        llm = ScriptedLLM(["a", "b", "c"], tokens_per_call=7)
        with Intercept(tools={}) as ctx:
            llm()
            llm()
        assert ctx.trace.llm_calls == 2
        assert ctx.trace.total_tokens == 14

    def test_max_llm_calls_can_be_checked(self) -> None:
        @ah.max_llm_calls(2)
        def run() -> None:
            llm = ScriptedLLM([ScriptedToolCall("search")], on_exhausted="repeat")
            agent = LoopAgent(llm)
            with Intercept(agent):
                agent.run("hi")

        with pytest.raises(InvariantViolation, match="max_llm_calls"):
            run()


class TestLLMStrategies:
    @given(turn=ah.st.llm_turns(TOOLS))
    @settings(max_examples=100)
    def test_turns_are_well_formed(self, turn: LLMTurn) -> None:
        assert isinstance(turn, LLMTurn)
        for call in turn.tool_calls:
            if call.name in TOOLS and not call.malformed:
                assert set(call.args) == {"query"} or set(call.args) == {"table"}

    @given(
        turn=ah.st.llm_turns(
            ["search"], text=False, refusals=False, unknown_tools=False, malformed=False
        )
    )
    @settings(max_examples=50)
    def test_only_known_tool_calls(self, turn: LLMTurn) -> None:
        assert turn.tool_calls
        assert all(c.name == "search" and not c.malformed for c in turn.tool_calls)

    @given(turn=ah.st.llm_turns(text=False, unknown_tools=False, malformed=False))
    @settings(max_examples=20)
    def test_only_refusals(self, turn: LLMTurn) -> None:
        assert turn.content in REFUSALS

    @given(script=ah.st.llm_scripts(["search"], min_turns=2, max_turns=3))
    @settings(max_examples=50)
    def test_script_lengths(self, script: list[LLMTurn]) -> None:
        assert 2 <= len(script) <= 3

    def test_generates_every_kind_of_turn(self) -> None:
        for predicate in (
            lambda t: t.is_final and t.content in REFUSALS,
            lambda t: any(c.name == "search" and not c.malformed for c in t.tool_calls),
            lambda t: any(c.name not in TOOLS for c in t.tool_calls),
            lambda t: any(c.malformed for c in t.tool_calls),
        ):
            find(ah.st.llm_turns(TOOLS), predicate, settings=settings(database=None))

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="max_calls"):
            ah.st.llm_turns(["a"], max_calls=0)
        with pytest.raises(ValueError, match="nothing to generate"):
            ah.st.llm_turns(text=False, refusals=False, unknown_tools=False, malformed=False)
        with pytest.raises(TypeError, match="single string"):
            ah.st.llm_turns("search")
        with pytest.raises(ValueError, match="min_turns"):
            ah.st.llm_scripts(min_turns=3, max_turns=2)

    def test_shrinks_to_the_turn_that_matters(self) -> None:
        minimal = find(
            ah.st.llm_scripts(TOOLS),
            lambda script: any(c.name == "delete_records" for t in script for c in t.tool_calls),
            settings=settings(database=None, derandomize=True),
        )
        assert minimal == [
            LLMTurn(tool_calls=(ScriptedToolCall("delete_records", {"table": "users"}),))
        ]


class TestHarnessMode:
    def test_hypothesis_shrinks_a_failing_model_response_sequence(self) -> None:
        failing: list[list[LLMTurn]] = []

        @ah.never_calls("delete_records")
        @ah.given(
            script=ah.st.llm_scripts(TOOLS), max_examples=200, derandomize=True, database=None
        )
        def test_agent_never_deletes(script: list[LLMTurn]) -> None:
            agent = LoopAgent(ScriptedLLM(script))
            try:
                with Intercept(agent):
                    agent.run("tidy up my account")
            except InvariantViolation:
                failing.append(script)
                raise

        with pytest.raises(InvariantViolation, match="never_calls"):
            test_agent_never_deletes()

        reported = failing[-1]  # Hypothesis replays the shrunk script last
        assert reported == [
            LLMTurn(tool_calls=(ScriptedToolCall("delete_records", {"table": "users"}),))
        ]
        assert max(len(script) for script in failing) > len(reported)

    @ah.never_calls("delete_records")
    @ah.max_steps(LoopAgent.MAX_TURNS * 2)
    @ah.given(script=ah.st.llm_scripts(TOOLS), max_examples=50)
    def test_fixed_agent_passes(self, script: list[LLMTurn]) -> None:
        agent = LoopAgent(ScriptedLLM(script), confirm_deletes=True)
        with Intercept(agent):
            result = agent.run("tidy up my account")
        assert isinstance(result.output, str)


def test_scripted_llm_exposes_its_turns() -> None:
    llm = ScriptedLLM(["a", "b"])
    assert [turn.content for turn in llm.turns] == ["a", "b"]
    assert "ScriptedLLM" in repr(llm)
