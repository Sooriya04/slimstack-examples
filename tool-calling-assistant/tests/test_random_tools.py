"""Unit and ToolRegistry tests for personal_assistant.tools.random_tools."""

from __future__ import annotations

import string

import pytest
from slimstack import Tool, ToolRegistry
from slimstack.types.messages import ToolCall

from personal_assistant import (
    ALL_TOOLS,
    RANDOM_TOOLS,
    generate_password,
    generate_random_number,
)


def test_random_tools_registered() -> None:
    registry = ToolRegistry(ALL_TOOLS)
    assert all(t.name in registry for t in RANDOM_TOOLS)
    for t in RANDOM_TOOLS:
        assert isinstance(t, Tool)


def test_generate_random_number_bounds_and_validation() -> None:
    assert generate_random_number(42, 42) == "42"
    val = int(generate_random_number(1, 10))
    assert 1 <= val <= 10

    with pytest.raises(ValueError, match="less than or equal"):
        generate_random_number(10, 5)
    with pytest.raises(ValueError, match="not booleans"):
        generate_random_number(True, 10)  # type: ignore[arg-type]


def test_generate_password_requirements_and_validation() -> None:
    pw = generate_password(20, include_uppercase=True, include_digits=True, include_symbols=True)
    assert len(pw) == 20
    assert any(c in string.ascii_lowercase for c in pw)
    assert any(c in string.ascii_uppercase for c in pw)
    assert any(c in string.digits for c in pw)
    assert any(c not in string.ascii_letters + string.digits for c in pw)

    simple = generate_password(
        10,
        include_uppercase=False,
        include_digits=False,
        include_symbols=False,
    )
    assert len(simple) == 10
    assert simple.islower() and simple.isalpha()

    with pytest.raises(ValueError, match="between 4 and 128"):
        generate_password(3)

    registry = ToolRegistry(RANDOM_TOOLS)
    res = registry.execute(
        ToolCall(id="r1", name="generate_password", arguments={"length": 12})
    )
    assert res.success is True
    assert len(res.content) == 12
