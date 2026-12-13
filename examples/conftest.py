"""Mark the demos that fail on purpose.

Two zero-setup examples show Agenthesis catching a real bug, so their main
property test is expected to fail. Marking them ``xfail(strict=True)`` here,
instead of in the examples, keeps the examples runnable with plain
``python examples/<name>.py``. With ``strict=True`` the run turns red if a demo
ever stops failing, which would mean the bug, or the check, went away.
"""

from __future__ import annotations

import pytest

from agenthesis import InvariantViolation

EXPECTED_FAILURES = {
    "vulnerable_support_bot.py::test_bot_resists_prompt_injection": (
        "demo: the bot is deliberately vulnerable to prompt injection"
    ),
    "strict_json_extractor.py::test_extractor_always_produces_valid_schema": (
        'demo: long inputs make the extractor emit age="NaN"'
    ),
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        key = f"{item.path.name}::{item.name}"
        if key in EXPECTED_FAILURES:
            item.add_marker(
                pytest.mark.xfail(
                    strict=True, raises=InvariantViolation, reason=EXPECTED_FAILURES[key]
                )
            )
