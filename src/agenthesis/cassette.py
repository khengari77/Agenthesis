"""Record model responses once and replay them, keyed by a hash of the input.

A :class:`Cassette` wraps any function that calls a model. The first time it
sees an input it calls through and saves the response to a JSON file; after
that it returns the saved response without calling the model. This makes a
test that once needed a live model repeatable and free to rerun.

Inside an ``ah.live`` test each sample is recorded separately (the key also
includes the test, the input and the sample number), so a rerun replays the
same samples rather than one response for all of them.
"""

from __future__ import annotations

import contextvars
import functools
import hashlib
import inspect
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from agenthesis.types import CassetteMiss

if TYPE_CHECKING:
    from collections.abc import Callable

Mode = Literal["auto", "replay", "record"]

# Set by ah.live around each sample: (test id, input key, sample number).
_SCOPE: contextvars.ContextVar[tuple[str, str, int] | None] = contextvars.ContextVar(
    "_agenthesis_cassette_scope", default=None
)


def _identity(value: Any) -> Any:
    return value


def _key_default(value: Any) -> Any:
    """Turn common non-JSON values (pydantic models, dataclasses, sets) into JSON."""
    for method in ("model_dump", "dict", "to_dict"):
        dump = getattr(value, method, None)
        if callable(dump):
            try:
                return dump()
            except TypeError:
                continue
    if hasattr(value, "__dataclass_fields__"):
        return {name: getattr(value, name) for name in value.__dataclass_fields__}
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    if isinstance(value, bytes):
        return value.hex()
    return repr(value)


def input_key(*parts: Any) -> str:
    """A stable hash of JSON-able input; other values are converted or repr'd."""
    text = json.dumps(parts, sort_keys=True, default=_key_default, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


class Cassette:
    """Responses saved to a JSON file, keyed by a hash of each call's input.

    Example::

        cassette = ah.Cassette("tests/cassettes/support_bot.json")
        model = cassette.wrap(call_model)

    Args:
        path: The JSON file. Created when the first response is recorded.
        mode: ``"auto"`` (default) replays saved responses and records new
            ones; ``"replay"`` never calls the model and raises
            :class:`~agenthesis.types.CassetteMiss` for an unknown input;
            ``"record"`` always calls the model and overwrites what was saved.
        encode: Turns a response into JSON-able data before saving (for
            example ``lambda r: r.model_dump()`` for an SDK object).
        decode: Turns saved data back into a response (for example
            ``ChatCompletion.model_validate``).
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        mode: Mode = "auto",
        encode: Callable[[Any], Any] = _identity,
        decode: Callable[[Any], Any] = _identity,
    ) -> None:
        if mode not in ("auto", "replay", "record"):
            msg = f"mode must be 'auto', 'replay' or 'record', got {mode!r}"
            raise ValueError(msg)
        self.path = Path(path)
        self.mode = mode
        self._encode = encode
        self._decode = decode
        self._lock = threading.Lock()
        self._entries: dict[str, Any] = self._load()
        self.hits = 0
        self.misses = 0

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text(encoding="utf-8") or "{}")
        entries = data.get("entries", {}) if isinstance(data, dict) else {}
        return dict(entries)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": 1, "entries": self._entries}, indent=2, sort_keys=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=f".{self.path.name}.")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload + "\n")
            Path(tmp).replace(self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def __len__(self) -> int:
        return len(self._entries)

    def key_for(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
        """The key a call with these arguments is saved under (in the current scope)."""
        return input_key(_SCOPE.get(), args, kwargs)

    def _lookup(self, key: str) -> tuple[bool, Any]:
        with self._lock:
            if self.mode != "record" and key in self._entries:
                self.hits += 1
                return True, self._decode(self._entries[key])
            if self.mode == "replay":
                self.misses += 1
                msg = (
                    f"No recorded response in {self.path} for this input (key {key[:12]}). "
                    "Record it first with mode='auto' or mode='record'."
                )
                raise CassetteMiss(msg)
            self.misses += 1
            return False, None

    def _store(self, key: str, response: Any) -> None:
        data = self._encode(response)
        try:
            json.dumps(data)
        except (TypeError, ValueError) as exc:
            msg = (
                f"Can't save a {type(response).__name__} response to {self.path}: it isn't "
                "JSON. Pass encode= and decode= to convert it (for example "
                "encode=lambda r: r.model_dump())."
            )
            raise TypeError(msg) from exc
        with self._lock:
            self._entries[key] = data
            self._save()

    def wrap[**P, R](self, fn: Callable[P, R]) -> Callable[P, R]:
        """Wrap a model-calling function (sync or async) with this cassette."""
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                key = self.key_for(args, kwargs)
                found, response = self._lookup(key)
                if found:
                    return response
                response = await fn(*args, **kwargs)  # type: ignore[misc]
                self._store(key, response)
                return response

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            key = self.key_for(args, kwargs)
            found, response = self._lookup(key)
            if found:
                return response  # type: ignore[no-any-return]
            response = fn(*args, **kwargs)
            self._store(key, response)
            return response

        return wrapper

    def __repr__(self) -> str:
        return f"Cassette({str(self.path)!r}, mode={self.mode!r}, entries={len(self)})"
