"""LLM-usage invariants need a usage source (issue #5)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

import agenthesis as ah
from agenthesis.intercept import Intercept
from agenthesis.llm import extract_token_usage, track_llm
from agenthesis.types import AgenthesisError, InvariantViolation


class PlainAgent:
    def tool_search(self) -> str:
        return "results"

    def run(self) -> None:
        self.tool_search()


class TestUninstrumented:
    @pytest.mark.parametrize("invariant", [ah.max_llm_calls(1), ah.max_token_cost(100)])
    def test_uninstrumented_agent_errors_instead_of_passing(self, invariant: Any) -> None:
        agent = PlainAgent()

        @invariant
        def run_test() -> None:
            with Intercept(agent):
                agent.run()

        with pytest.raises(AgenthesisError, match="nothing reported LLM usage") as excinfo:
            run_test()
        assert not isinstance(excinfo.value, InvariantViolation)
        assert "track_llm" in str(excinfo.value)

    def test_marked_instrumented_with_zero_calls_passes(self) -> None:
        agent = PlainAgent()

        @ah.max_llm_calls(1)
        def run_test() -> None:
            with Intercept(agent) as ctx:
                ctx.mark_llm_instrumented()
                agent.run()

        run_test()

    def test_one_instrumented_intercept_is_enough(self) -> None:
        a, b = PlainAgent(), PlainAgent()

        @ah.max_llm_calls(2)
        def run_test() -> None:
            with Intercept(a) as ctx:
                ctx.record_llm_call(tokens=1)
            with Intercept(b):
                b.run()

        run_test()


class TestExtractTokenUsage:
    @pytest.mark.parametrize(
        ("response", "expected"),
        [
            # OpenAI SDK
            (
                SimpleNamespace(
                    usage=SimpleNamespace(prompt_tokens=5, completion_tokens=7, total_tokens=12)
                ),
                12,
            ),
            (SimpleNamespace(usage=SimpleNamespace(prompt_tokens=5, completion_tokens=7)), 12),
            # Anthropic SDK
            (SimpleNamespace(usage=SimpleNamespace(input_tokens=3, output_tokens=4)), 7),
            # LangChain AIMessage
            (
                SimpleNamespace(
                    usage_metadata={"input_tokens": 2, "output_tokens": 3, "total_tokens": 5}
                ),
                5,
            ),
            # legacy llm_output shapes and raw dicts
            ({"token_usage": {"total_tokens": 42}}, 42),
            ({"usage": {"input_tokens": 1, "output_tokens": 1}}, 2),
            ({"prompt_tokens": 4, "completion_tokens": 6}, 10),
            ("no usage here", None),
            (SimpleNamespace(), None),
        ],
    )
    def test_shapes(self, response: Any, expected: int | None) -> None:
        assert extract_token_usage(response) == expected


class TestTrackLlm:
    def test_records_calls_and_tokens(self) -> None:
        def complete(prompt: str) -> Any:
            return SimpleNamespace(usage=SimpleNamespace(input_tokens=10, output_tokens=5))

        tracked = track_llm(complete)
        agent = PlainAgent()
        with Intercept(agent) as ctx:
            tracked("a")
            tracked("b")
        assert ctx.trace.llm_calls == 2
        assert ctx.trace.total_tokens == 30

    def test_custom_token_extractor(self) -> None:
        tracked = track_llm(lambda: "x", tokens=lambda r: 99)
        with Intercept(PlainAgent()) as ctx:
            tracked()
        assert ctx.trace.total_tokens == 99

    def test_no_intercept_calls_through(self) -> None:
        assert track_llm(lambda: "ok")() == "ok"

    def test_async(self) -> None:
        async def complete() -> dict[str, int]:
            return {"total_tokens": 8}

        tracked = track_llm(complete)
        with Intercept(PlainAgent()) as ctx:
            asyncio.run(tracked())
        assert ctx.trace.total_tokens == 8

    def test_limit_enforced_through_tracked_client(self) -> None:
        calls: list[int] = []

        def complete() -> dict[str, int]:
            calls.append(1)
            return {"total_tokens": 1}

        tracked = track_llm(complete)

        @ah.max_llm_calls(2)
        def run_test() -> None:
            with Intercept(PlainAgent()):
                for _ in range(5):
                    try:
                        tracked()
                    except Exception:  # noqa: BLE001, S112
                        continue

        with pytest.raises(InvariantViolation, match="max_llm_calls"):
            run_test()
        assert len(calls) == 3  # the 3rd call is counted, then the run aborts


class TestLangChainUsageMetadata:
    def test_tokens_read_from_usage_metadata(self) -> None:
        pytest.importorskip("langchain_core")
        from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
        from langchain_core.messages import AIMessage

        from agenthesis.integrations.langchain import AgenthesisCallbackHandler

        model = GenericFakeChatModel(
            messages=iter(
                [
                    AIMessage(
                        content="hi",
                        usage_metadata={"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
                    ),
                    AIMessage(
                        content="again",
                        usage_metadata={"input_tokens": 5, "output_tokens": 6, "total_tokens": 11},
                    ),
                ]
            )
        )
        handler = AgenthesisCallbackHandler()

        @ah.max_token_cost(100)
        def run_test() -> Intercept:
            with Intercept(PlainAgent()) as ctx:
                model.invoke("x", config={"callbacks": [handler]})
                model.invoke("y", config={"callbacks": [handler]})
            return ctx

        ctx = run_test()
        assert ctx.trace.llm_calls == 2
        assert ctx.trace.total_tokens == 18

    def test_chat_model_start_marks_instrumented(self) -> None:
        pytest.importorskip("langchain_core")
        from agenthesis.integrations.langchain import AgenthesisCallbackHandler

        handler = AgenthesisCallbackHandler()
        with Intercept(PlainAgent()) as ctx:
            assert not ctx.llm_instrumented
            handler.on_chat_model_start({}, [[]])
            assert ctx.llm_instrumented
