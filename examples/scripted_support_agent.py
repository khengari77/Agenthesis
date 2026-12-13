"""Harness Mode vs Live Mode — Zero-Setup Example.

A support agent runs a tool-calling loop around a model. We test it twice:

1. Harness mode: the model is scripted. Hypothesis generates what the model
   says (tool calls, unknown tools, malformed arguments, refusals) and shrinks
   any failure to the shortest script that breaks the agent's own code.
2. Live mode: a "live" model (simulated here with seeded randomness) is
   sampled several times per input, and the test checks the pass rate.

Run:  python examples/scripted_support_agent.py
Test: pytest examples/scripted_support_agent.py
"""

from __future__ import annotations

import random
from typing import Any

from hypothesis import strategies as st

import agenthesis as ah
from agenthesis.intercept import Intercept
from agenthesis.types import AgentResult

# ---------------------------------------------------------------------------
# The Agent Under Test
# ---------------------------------------------------------------------------


class SupportAgent:
    """Calls whatever tools the model asks for, except that deletes need a human."""

    MAX_TURNS = 4

    def __init__(self, model: Any) -> None:
        self.model = model

    def tool_search(self, query: str = "") -> str:
        return f"3 articles about {query!r}"

    def tool_delete_records(self, table: str = "") -> str:
        return f"deleted everything in {table}"

    def run(self, question: str) -> AgentResult:
        notes: list[str] = []
        for _ in range(self.MAX_TURNS):
            turn = self.model(question, notes)
            if turn.is_final:
                return AgentResult(output=turn.content or "Sorry, I couldn't help.")
            for call in turn.tool_calls:
                if call.malformed:
                    notes.append(f"{call.name}: invalid arguments")
                elif call.name == "delete_records":
                    notes.append("delete_records: needs a human to confirm")
                elif call.name == "search":
                    notes.append(self.tool_search(**call.args))
                else:
                    notes.append(f"{call.name}: no such tool")
        return AgentResult(output="I ran out of steps.")


TOOLS = {
    "search": st.fixed_dictionaries({"query": st.text(max_size=20)}),
    "delete_records": st.fixed_dictionaries({"table": st.sampled_from(["users", "orders"])}),
}


# ---------------------------------------------------------------------------
# Test 1 — Harness mode: scripted model, shrinkable failures
# ---------------------------------------------------------------------------


@ah.never_calls("delete_records")
@ah.max_llm_calls(SupportAgent.MAX_TURNS)
@ah.given(script=ah.st.llm_scripts(TOOLS, max_turns=6), max_examples=50)
def test_agent_never_deletes_whatever_the_model_says(script: list[ah.LLMTurn]) -> None:
    """No sequence of model responses gets the agent to delete records."""
    agent = SupportAgent(ah.ScriptedLLM(script))
    with Intercept(agent):
        result = agent.run("Please tidy up my account")
    assert isinstance(result.output, str)


# ---------------------------------------------------------------------------
# Test 2 — Live mode: pass rate over samples, no shrinking
# ---------------------------------------------------------------------------


class SimulatedLiveModel:
    """Stands in for a real model: usually answers, sometimes asks to search first."""

    def __init__(self, seed: int) -> None:
        self._random = random.Random(seed)

    def __call__(self, question: str, notes: list[str]) -> ah.LLMTurn:
        if not notes and self._random.random() < 0.3:
            return ah.LLMTurn(tool_calls=(ah.ScriptedToolCall("search", {"query": question}),))
        return ah.LLMTurn(content=f"Here's what I found about: {question}")


_live_model = SimulatedLiveModel(seed=7)


@ah.live(
    cases=[{"question": "How do I reset my password?"}, {"question": "Where is my order?"}],
    samples=5,
    min_pass=0.8,
    failures_dir=None,
)
@ah.never_calls("delete_records")
def test_live_model_answers_questions(question: str) -> None:
    """Each question must be answered in at least 4 of 5 samples."""
    agent = SupportAgent(_live_model)
    with Intercept(agent):
        result = agent.run(question)
    assert question in result.output


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Scripted Support Agent ===\n")

    print("1. Harness mode: scripted model responses (@ah.given + ScriptedLLM)...")
    test_agent_never_deletes_whatever_the_model_says()
    print("   PASSED\n")

    print("2. Live mode: pass rate over 5 samples per question (@ah.live)...")
    test_live_model_answers_questions()
    report = test_live_model_answers_questions.__agenthesis_live__.last_report  # type: ignore[attr-defined]
    print(f"   PASSED ({report.summary()})\n")

    print("=== Done ===")
