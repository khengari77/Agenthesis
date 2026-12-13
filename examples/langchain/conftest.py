"""Skip the LangChain examples when their packages aren't installed.

They need the ``langchain`` extra plus the ``langchain`` package (for
``create_agent``)::

    pip install "agenthesis[langchain,json]" langchain

Each module also skips itself when no OpenAI-compatible server answers at
``LLM_URL`` (default ``http://localhost:8000/v1``).
"""

from __future__ import annotations

import importlib.util

# "langchain.agents", not "langchain": this folder is also called langchain, so
# a bare "langchain" can resolve to it as a namespace package.
REQUIRED = ("langchain.agents", "langchain_core", "langchain_openai")


def _missing(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is None
    except ImportError:
        return True


MISSING = [name for name in REQUIRED if _missing(name)]

# Without these packages the modules can't even be imported, so pytest would
# report collection errors instead of skips.
collect_ignore_glob = ["*_test.py"] if MISSING else []
