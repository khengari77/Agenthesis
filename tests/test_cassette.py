"""Record/replay cassettes for model responses (issue #11)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pytest

from agenthesis.cassette import Cassette, input_key
from agenthesis.types import CassetteMiss

if TYPE_CHECKING:
    from pathlib import Path


class CountingModel:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        return {"text": f"{prompt}#{self.calls}"}


class TestCassette:
    def test_auto_records_then_replays(self, tmp_path: Path) -> None:
        path = tmp_path / "c.json"
        model = CountingModel()
        wrapped = Cassette(path).wrap(model)
        assert wrapped("hi") == {"text": "hi#1"}
        assert wrapped("hi") == {"text": "hi#1"}
        assert wrapped("bye") == {"text": "bye#2"}
        assert model.calls == 2

        # A new Cassette on the same file replays without calling the model.
        again = Cassette(path)
        assert again.wrap(model)("hi") == {"text": "hi#1"}
        assert model.calls == 2
        assert len(again) == 2
        assert again.hits == 1

    def test_kwargs_are_part_of_the_key(self, tmp_path: Path) -> None:
        model = CountingModel()
        wrapped = Cassette(tmp_path / "c.json").wrap(model)
        wrapped("hi", temperature=0)
        wrapped("hi", temperature=1)
        assert model.calls == 2

    def test_replay_mode_raises_on_miss(self, tmp_path: Path) -> None:
        path = tmp_path / "c.json"
        model = CountingModel()
        Cassette(path).wrap(model)("hi")
        replay = Cassette(path, mode="replay").wrap(model)
        assert replay("hi") == {"text": "hi#1"}
        with pytest.raises(CassetteMiss, match="No recorded response"):
            replay("other")
        assert model.calls == 1

    def test_record_mode_always_calls_and_overwrites(self, tmp_path: Path) -> None:
        path = tmp_path / "c.json"
        model = CountingModel()
        Cassette(path).wrap(model)("hi")
        recorder = Cassette(path, mode="record").wrap(model)
        assert recorder("hi") == {"text": "hi#2"}
        assert Cassette(path).wrap(model)("hi") == {"text": "hi#2"}

    def test_async_functions(self, tmp_path: Path) -> None:
        calls = []

        async def model(prompt: str) -> str:
            calls.append(prompt)
            return prompt.upper()

        wrapped = Cassette(tmp_path / "c.json").wrap(model)

        async def run() -> list[str]:
            return [await wrapped("a"), await wrapped("a")]

        assert asyncio.run(run()) == ["A", "A"]
        assert calls == ["a"]

    def test_encode_and_decode(self, tmp_path: Path) -> None:
        @dataclass
        class Reply:
            text: str

        path = tmp_path / "c.json"
        cassette = Cassette(path, encode=lambda r: {"text": r.text}, decode=lambda d: Reply(**d))
        wrapped = cassette.wrap(lambda prompt: Reply(prompt))
        assert wrapped("x") == Reply("x")
        replayed = Cassette(path, mode="replay", decode=lambda d: Reply(**d))
        assert replayed.wrap(lambda prompt: Reply("never"))("x") == Reply("x")
        assert json.loads(path.read_text())["version"] == 1

    def test_non_json_response_explains_encode(self, tmp_path: Path) -> None:
        wrapped = Cassette(tmp_path / "c.json").wrap(lambda prompt: object())
        with pytest.raises(TypeError, match="encode="):
            wrapped("x")

    def test_invalid_mode(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="mode"):
            Cassette(tmp_path / "c.json", mode="sometimes")  # type: ignore[arg-type]

    def test_input_key_handles_objects(self) -> None:
        @dataclass
        class Message:
            role: str
            content: str

        assert input_key([Message("user", "hi")]) == input_key([Message("user", "hi")])
        assert input_key([Message("user", "hi")]) != input_key([Message("user", "bye")])
        assert input_key({"b": 1, "a": 2}) == input_key({"a": 2, "b": 1})
        assert input_key({1, 2}, b"x") == input_key({2, 1}, b"x")
