"""LangChain-specific tool resolver."""

from __future__ import annotations

import functools
import inspect
import typing
from contextvars import ContextVar
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from agenthesis.types import InterceptError

_MISSING = object()

# Arguments LangChain injects into ``_run`` / ``_arun`` (the callback run manager
# and the RunnableConfig) for the call currently going through an adapter. They
# are kept out of what stubs see and what is recorded, and handed back to the
# original tool on passthrough.
_INJECTED: ContextVar[dict[str, Any] | None] = ContextVar("agenthesis_lc_injected", default=None)

# Tools (by id) whose call the async adapter is already recording in this
# context. A tool's ``_arun`` may run its ``_run`` (LangChain's default does, in
# an executor that copies the context); that inner call is not a second call.
_IN_ASYNC_CALL: ContextVar[frozenset[int]] = ContextVar(
    "agenthesis_lc_in_async_call", default=frozenset()
)


def _injected_params(fn: Any) -> tuple[str, ...]:
    """Names of the LangChain-injected parameters ``fn`` accepts."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return ()
    names: list[str] = []
    if "run_manager" in params:
        names.append("run_manager")
    try:
        hints = typing.get_type_hints(fn)
    except Exception:  # noqa: BLE001 — unresolvable hints: LangChain finds no config param either
        hints = {}
    names.extend(name for name, hint in hints.items() if hint is RunnableConfig)
    return tuple(names)


def _overrides_arun(tool: BaseTool) -> bool:
    """The check LangChain uses to decide whether ``arun`` goes through ``_arun``."""
    return type(tool)._arun is not BaseTool._arun


class LangChainResolver:
    """ToolResolver implementation for LangChain BaseTool instances.

    Wraps each tool's ``_run`` and, when the tool class defines its own, its
    ``_arun``. The wrappers keep the original signatures, so LangChain still
    passes ``config`` / ``run_manager``; those are held back from stubs and the
    recorded arguments, and given back to the real tool on passthrough.
    """

    def __init__(self, lc_tools: list[BaseTool] | None = None) -> None:
        self._lc_tools = lc_tools
        self._tool_map: dict[str, BaseTool] = {}
        self._saved: dict[tuple[str, str], Any] = {}

    # -- discovery ------------------------------------------------------------

    def _tools(self, agent: Any) -> list[Any]:
        if self._lc_tools is not None:
            return list(self._lc_tools)
        if hasattr(agent, "tools"):
            return list(agent.tools)
        return []

    def resolve(self, agent: Any, explicit_tools: dict[str, Any] | None) -> dict[str, Any]:
        if explicit_tools is not None:
            return dict(explicit_tools)

        result: dict[str, Any] = {}
        self._tool_map = {}
        for tool in self._tools(agent):
            if isinstance(tool, BaseTool):
                self._tool_map[tool.name] = tool
                result[tool.name] = _make_call(tool._run)
        return result

    def resolve_async(self, agent: Any, explicit_tools: dict[str, Any] | None) -> dict[str, Any]:
        """Async entry points: ``_arun`` of tools whose class defines its own."""
        if explicit_tools is not None:
            return {}
        return {
            name: _make_async_call(tool._arun)
            for name, tool in self._tool_map.items()
            if _overrides_arun(tool)
        }

    # -- install / restore ----------------------------------------------------

    def _tool(self, name: str) -> BaseTool:
        tool = self._tool_map.get(name)
        if tool is None:
            msg = (
                f"Cannot install wrapper for unknown tool: {name}. "
                "Ensure resolve() is called before install()."
            )
            raise InterceptError(msg)
        return tool

    def _set(self, tool: BaseTool, name: str, attr: str, value: Any) -> None:
        self._saved.setdefault((name, attr), tool.__dict__.get(attr, _MISSING))
        object.__setattr__(tool, attr, value)

    def _unset(self, tool: BaseTool, name: str, attr: str) -> None:
        saved = self._saved.pop((name, attr), _MISSING)
        if saved is _MISSING:
            tool.__dict__.pop(attr, None)
        else:
            object.__setattr__(tool, attr, saved)

    def install(
        self, agent: Any, explicit_tools: dict[str, Any] | None, name: str, wrapper: Any
    ) -> None:
        if explicit_tools is not None:
            explicit_tools[name] = wrapper
            return

        tool = self._tool(name)
        original = tool._run
        injected = _injected_params(original)
        key = id(tool)

        @functools.wraps(original)
        def run_adapter(*args: Any, **kwargs: Any) -> Any:
            if key in _IN_ASYNC_CALL.get():
                return original(*args, **kwargs)
            token = _INJECTED.set({k: kwargs.pop(k) for k in injected if k in kwargs})
            try:
                return wrapper(*args, **kwargs)
            finally:
                _INJECTED.reset(token)

        self._set(tool, name, "_run", run_adapter)

    def install_async(
        self, agent: Any, explicit_tools: dict[str, Any] | None, name: str, wrapper: Any
    ) -> None:
        tool = self._tool(name)
        original = tool._arun
        injected = _injected_params(original)
        key = id(tool)

        @functools.wraps(original)
        async def arun_adapter(*args: Any, **kwargs: Any) -> Any:
            if key in _IN_ASYNC_CALL.get():
                return await original(*args, **kwargs)
            token = _INJECTED.set({k: kwargs.pop(k) for k in injected if k in kwargs})
            active = _IN_ASYNC_CALL.set(_IN_ASYNC_CALL.get() | {key})
            try:
                return await wrapper(*args, **kwargs)
            finally:
                _IN_ASYNC_CALL.reset(active)
                _INJECTED.reset(token)

        self._set(tool, name, "_arun", arun_adapter)

    def restore(
        self, agent: Any, explicit_tools: dict[str, Any] | None, name: str, original: Any
    ) -> None:
        if explicit_tools is not None:
            explicit_tools[name] = original
            return
        tool = self._tool_map.get(name)
        if tool is not None:
            self._unset(tool, name, "_run")

    def restore_async(
        self, agent: Any, explicit_tools: dict[str, Any] | None, name: str, original: Any
    ) -> None:
        tool = self._tool_map.get(name)
        if tool is not None:
            self._unset(tool, name, "_arun")


def _make_call(original: Any) -> Any:
    """What Intercept treats as the original sync tool.

    Called with the user-visible arguments only; re-adds the LangChain-injected
    ones held by the adapter for this call.
    """

    def call(*args: Any, **kwargs: Any) -> Any:
        return original(*args, **kwargs, **(_INJECTED.get() or {}))

    return call


def _make_async_call(original: Any) -> Any:
    """Async counterpart of :func:`_make_call`."""

    async def acall(*args: Any, **kwargs: Any) -> Any:
        return await original(*args, **kwargs, **(_INJECTED.get() or {}))

    return acall
