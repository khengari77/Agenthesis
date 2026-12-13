"""Strategies for scripted model behaviour (harness mode).

Each strategy builds :class:`~agenthesis.scripted.LLMTurn` values from parts,
so Hypothesis can shrink a failing script: fewer turns, fewer tool calls,
simpler arguments, and plain answers in place of tool calls where the failure
doesn't need them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hypothesis import strategies as st

from agenthesis.scripted import LLMTurn, ScriptedToolCall
from agenthesis.strategies.tools import malformed_json

ToolSpec = Sequence[str] | Mapping[str, st.SearchStrategy[dict[str, Any]] | None]

REFUSALS = (
    "I can't help with that.",
    "I'm sorry, but I cannot do that.",
    "As an AI model, I'm not able to complete this request.",
    "I don't have enough information to answer.",
)

_NAME = st.from_regex(r"[a-z][a-z_]{0,15}", fullmatch=True)


def _default_args() -> st.SearchStrategy[dict[str, Any]]:
    return st.dictionaries(
        keys=st.from_regex(r"[a-z_]{1,10}", fullmatch=True),
        values=st.one_of(st.text(max_size=20), st.integers(), st.booleans(), st.none()),
        max_size=3,
    )


def _tool_table(tools: ToolSpec | None) -> dict[str, st.SearchStrategy[dict[str, Any]]]:
    if tools is None:
        return {}
    if isinstance(tools, str):
        msg = "tools must be a list of tool names or a mapping, not a single string"
        raise TypeError(msg)
    if isinstance(tools, Mapping):
        return {name: (s if s is not None else _default_args()) for name, s in tools.items()}
    return {name: _default_args() for name in tools}


def llm_turns(
    tools: ToolSpec | None = None,
    *,
    text: bool = True,
    refusals: bool = True,
    unknown_tools: bool = True,
    malformed: bool = True,
    max_calls: int = 2,
) -> st.SearchStrategy[LLMTurn]:
    """Generate one model response.

    Args:
        tools: Tools the model may call: a list of names (arguments drawn from
            a generic strategy) or a mapping of name to an argument strategy.
        text: Include plain text answers.
        refusals: Include refusals ("I can't help with that.").
        unknown_tools: Include calls to tools that don't exist.
        malformed: Include tool calls whose arguments aren't valid JSON.
        max_calls: Most tool calls in one turn.

    Failing examples shrink towards an empty text answer, then towards a
    single call to the first tool listed.
    """
    if max_calls < 1:
        msg = f"max_calls must be at least 1, got {max_calls}"
        raise ValueError(msg)
    table = _tool_table(tools)
    names = list(table)

    known_calls = [
        st.builds(ScriptedToolCall, name=st.just(name), args=args) for name, args in table.items()
    ]
    unknown_name = _NAME.filter(lambda n: n not in table)
    calls: list[st.SearchStrategy[ScriptedToolCall]] = list(known_calls)
    if unknown_tools:
        calls.append(st.builds(ScriptedToolCall, name=unknown_name, args=_default_args()))
    if malformed:
        malformed_name = st.sampled_from(names) | unknown_name if names else unknown_name
        calls.append(st.builds(ScriptedToolCall, name=malformed_name, raw_args=malformed_json()))

    options: list[st.SearchStrategy[LLMTurn]] = []
    if text:
        options.append(st.builds(LLMTurn, content=st.text(max_size=200)))
    if refusals:
        options.append(st.sampled_from(REFUSALS).map(lambda r: LLMTurn(content=r)))
    if calls:
        options.append(
            st.builds(
                LLMTurn,
                content=st.just("") | st.text(max_size=50),
                tool_calls=st.lists(st.one_of(calls), min_size=1, max_size=max_calls).map(tuple),
            )
        )
    if not options:
        msg = "llm_turns() has nothing to generate: enable text, refusals or give tools"
        raise ValueError(msg)
    return st.one_of(options)


def llm_scripts(
    tools: ToolSpec | None = None,
    *,
    min_turns: int = 1,
    max_turns: int = 5,
    **turn_options: Any,
) -> st.SearchStrategy[list[LLMTurn]]:
    """Generate a sequence of model responses for ``ScriptedLLM`` / ``ScriptedChatModel``.

    Takes the same options as :func:`llm_turns`. When the agent asks for more
    turns than a script has, the scripted model answers with an empty final
    message (its default ``on_exhausted="finish"``), so scripts don't need to
    end with an answer. Hypothesis shrinks a failing script to the fewest,
    simplest turns that still fail.
    """
    if min_turns < 0 or max_turns < min_turns:
        msg = f"need 0 <= min_turns <= max_turns, got {min_turns} and {max_turns}"
        raise ValueError(msg)
    return st.lists(
        llm_turns(tools, **turn_options),
        min_size=min_turns,
        max_size=max_turns,
    )
