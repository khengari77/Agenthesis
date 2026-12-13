"""Agenthesis: Property-based testing for AI agents."""

__version__ = "0.1.0"

from agenthesis import strategies as st
from agenthesis._given import given
from agenthesis.cassette import Cassette
from agenthesis.intercept import DefaultResolver, Intercept
from agenthesis.live import live, live_failures
from agenthesis.llm import extract_token_usage, track_llm
from agenthesis.properties import (
    lark_grammar,
    max_llm_calls,
    max_steps,
    max_token_cost,
    never_calls,
    output_matches_grammar,
    output_matches_schema,
    requires_before,
)
from agenthesis.scripted import LLMTurn, ScriptedLLM, ScriptedToolCall
from agenthesis.shrink import PromptShrinker, SequenceShrinker
from agenthesis.types import (
    AgentAbort,
    AgenthesisError,
    AgenthesisWarning,
    AgentProtocol,
    AgentResult,
    AgentTrace,
    CassetteMiss,
    InterceptError,
    InvariantViolation,
    LiveEvaluationError,
    NondeterministicAgentError,
    ScriptExhausted,
    ToolCall,
    ToolKit,
    ToolResolver,
)

__all__ = [
    "AgentAbort",
    "AgenthesisError",
    "AgenthesisWarning",
    "AgentProtocol",
    "DefaultResolver",
    "AgentResult",
    "AgentTrace",
    "Cassette",
    "CassetteMiss",
    "Intercept",
    "InterceptError",
    "InvariantViolation",
    "LLMTurn",
    "LiveEvaluationError",
    "NondeterministicAgentError",
    "ScriptExhausted",
    "ScriptedLLM",
    "ScriptedToolCall",
    "ToolCall",
    "ToolKit",
    "ToolResolver",
    "extract_token_usage",
    "given",
    "lark_grammar",
    "live",
    "live_failures",
    "PromptShrinker",
    "SequenceShrinker",
    "max_llm_calls",
    "max_steps",
    "max_token_cost",
    "never_calls",
    "output_matches_grammar",
    "output_matches_schema",
    "requires_before",
    "st",
    "track_llm",
]
