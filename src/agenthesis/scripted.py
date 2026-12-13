"""Scripted model responses for testing an agent's own code deterministically.

Hypothesis needs a test that gives the same result every time it replays an
input: that is how it confirms a failure and shrinks it. A live model doesn't
(sampling isn't seeded by Hypothesis), so a property test that calls one can't
be shrunk. Harness mode swaps the model for a script:

- :class:`LLMTurn` is one model response: text and/or tool calls.
- :class:`ScriptedLLM` plays a list of turns back, one per call, and reports
  each call to the active ``Intercept`` like ``ah.track_llm`` does.
- ``ah.st.llm_scripts()`` generates scripts (tool calls, malformed tool calls,
  unknown tools, refusals, plain answers) that Hypothesis can shrink to the
  shortest sequence of model responses that breaks the agent.

For LangChain, ``agenthesis.integrations.langchain.ScriptedChatModel`` plays
the same turns as a chat model.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from agenthesis._context import get_active_intercept
from agenthesis.types import ScriptExhausted

if TYPE_CHECKING:
    from collections.abc import Iterable

OnExhausted = Literal["finish", "repeat", "raise"]


@dataclass(frozen=True)
class ScriptedToolCall:
    """One tool call in a scripted model response.

    Args:
        name: The tool the model asks for (it need not exist).
        args: Parsed arguments.
        raw_args: Set for a malformed call: the argument text the model sent,
            which doesn't parse. ``args`` is then ignored.
        id: Call id; scripted models fill one in (``call_0``, ``call_1``, ...)
            when it's empty.
    """

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    raw_args: str | None = None
    id: str = ""

    @property
    def malformed(self) -> bool:
        return self.raw_args is not None

    def arguments_json(self) -> str:
        """Arguments as the JSON text a provider would send."""
        if self.raw_args is not None:
            return self.raw_args
        return json.dumps(self.args, default=str)


@dataclass(frozen=True)
class LLMTurn:
    """One scripted model response: text, tool calls, or both."""

    content: str = ""
    tool_calls: tuple[ScriptedToolCall, ...] = ()

    def __post_init__(self) -> None:
        # Accept a list for convenience while keeping the turn hashable.
        object.__setattr__(self, "tool_calls", tuple(self.tool_calls))

    @property
    def is_final(self) -> bool:
        """True when the turn asks for no tool, which ends a typical agent loop."""
        return not self.tool_calls

    def to_openai_message(self) -> dict[str, Any]:
        """The turn as an OpenAI-style assistant message dict."""
        message: dict[str, Any] = {"role": "assistant", "content": self.content or None}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments_json()},
                }
                for call in self.tool_calls
            ]
        return message


def as_turn(value: LLMTurn | ScriptedToolCall | str) -> LLMTurn:
    """Coerce a script entry: a string is a text answer, a tool call a one-call turn."""
    if isinstance(value, LLMTurn):
        return value
    if isinstance(value, ScriptedToolCall):
        return LLMTurn(tool_calls=(value,))
    if isinstance(value, str):
        return LLMTurn(content=value)
    msg = f"A script entry must be an LLMTurn, ScriptedToolCall or str, got {type(value).__name__}"
    raise TypeError(msg)


class Script:
    """A thread-safe cursor over scripted turns, shared by the scripted models."""

    def __init__(
        self,
        turns: Iterable[LLMTurn | ScriptedToolCall | str],
        *,
        on_exhausted: OnExhausted = "finish",
    ) -> None:
        if on_exhausted not in ("finish", "repeat", "raise"):
            msg = f"on_exhausted must be 'finish', 'repeat' or 'raise', got {on_exhausted!r}"
            raise ValueError(msg)
        self.turns: tuple[LLMTurn, ...] = tuple(as_turn(t) for t in turns)
        if on_exhausted == "repeat" and not self.turns:
            msg = "on_exhausted='repeat' needs at least one turn"
            raise ValueError(msg)
        self.on_exhausted = on_exhausted
        self._index = 0
        self._call_ids = 0
        self._lock = threading.Lock()

    @property
    def position(self) -> int:
        """How many turns have been played."""
        return self._index

    def next_turn(self) -> LLMTurn:
        with self._lock:
            if self._index < len(self.turns):
                turn = self.turns[self._index]
            elif self.on_exhausted == "finish":
                turn = LLMTurn(content="")
            elif self.on_exhausted == "repeat":
                turn = self.turns[-1]
            else:
                msg = (
                    f"The agent asked the model for response {self._index + 1}, but the "
                    f"script has {len(self.turns)}. Use on_exhausted='finish' to answer "
                    "with an empty final message instead."
                )
                raise ScriptExhausted(msg)
            self._index += 1
            return self._with_ids(turn)

    def _with_ids(self, turn: LLMTurn) -> LLMTurn:
        if all(call.id for call in turn.tool_calls):
            return turn
        calls = []
        for call in turn.tool_calls:
            if call.id:
                calls.append(call)
            else:
                calls.append(
                    ScriptedToolCall(call.name, call.args, call.raw_args, f"call_{self._call_ids}")
                )
                self._call_ids += 1
        return LLMTurn(content=turn.content, tool_calls=tuple(calls))

    def reset(self) -> None:
        with self._lock:
            self._index = 0
            self._call_ids = 0


class ScriptedLLM:
    """A stand-in model that returns scripted turns in order.

    Call it with whatever your agent passes its model; the arguments are kept
    in :attr:`calls` and the next :class:`LLMTurn` comes back. Each call is
    reported to the active ``Intercept``, so ``max_llm_calls`` and
    ``max_token_cost`` work.

    Example::

        @ah.max_steps(5)
        @ah.given(script=ah.st.llm_scripts(tools=["search", "delete_records"]))
        def test_agent_loop(script):
            llm = ah.ScriptedLLM(script)
            agent = MyAgent(model=llm)
            with Intercept(agent):
                agent.run("hi")

    Args:
        turns: The responses, in order. A string is a text answer and a
            :class:`ScriptedToolCall` a turn with that one call.
        on_exhausted: What happens when the agent asks for more turns than the
            script has: ``"finish"`` (default) returns an empty final answer,
            ``"repeat"`` repeats the last turn, ``"raise"`` raises
            :class:`~agenthesis.types.ScriptExhausted`.
        tokens_per_call: Tokens to report for each call (default 0).
    """

    def __init__(
        self,
        turns: Iterable[LLMTurn | ScriptedToolCall | str],
        *,
        on_exhausted: OnExhausted = "finish",
        tokens_per_call: int = 0,
    ) -> None:
        self.script = Script(turns, on_exhausted=on_exhausted)
        self.tokens_per_call = tokens_per_call
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    @property
    def turns(self) -> tuple[LLMTurn, ...]:
        return self.script.turns

    def __call__(self, *args: Any, **kwargs: Any) -> LLMTurn:
        self.calls.append((args, kwargs))
        ctx = get_active_intercept()
        if ctx is not None:
            ctx.record_llm_call(tokens=self.tokens_per_call)
        return self.script.next_turn()

    def reset(self) -> None:
        """Start the script again from its first turn."""
        self.script.reset()
        self.calls.clear()

    def __repr__(self) -> str:
        return f"ScriptedLLM({list(self.turns)!r})"
