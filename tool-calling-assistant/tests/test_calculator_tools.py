"""Unit and ToolRegistry tests for personal_assistant.tools.calculator_tools."""

from __future__ import annotations

import pytest
from slimstack import Tool, ToolRegistry
from slimstack.types.messages import ToolCall

from personal_assistant import ALL_TOOLS, CALCULATOR_TOOLS, calculate


def test_calculator_tool_registered() -> None:
    registry = ToolRegistry(ALL_TOOLS)
    assert all(t.name in registry for t in CALCULATOR_TOOLS)
    assert isinstance(calculate, Tool)


def test_arithmetic_constants_and_functions() -> None:
    assert calculate("(2 + 3) * 4") == "(2 + 3) * 4 = 20"
    assert calculate("-5 + 2 ** 3") == "-5 + 2 ** 3 = 3"
    assert calculate("10 // 3") == "10 // 3 = 3"
    assert calculate("10 % 3") == "10 % 3 = 1"
    assert calculate("sqrt(144)") == "sqrt(144) = 12"
    assert calculate("round(pi, 2)") == "round(pi, 2) = 3.14"
    assert calculate("max(1, 5, 3) + abs(-2)") == "max(1, 5, 3) + abs(-2) = 7"


def test_calculator_rejects_unsafe_and_invalid_expressions() -> None:
    with pytest.raises(ValueError, match="Division by zero"):
        calculate("1 / 0")
    with pytest.raises(ValueError, match="safe limit"):
        calculate("2 ** 100000")
    with pytest.raises(ValueError, match="Only simple calls"):
        calculate("__import__('os').system('echo hi')")
    with pytest.raises(ValueError, match="Unsupported function"):
        calculate("eval('1 + 1')")
    with pytest.raises(ValueError, match="Unknown name"):
        calculate("x + 1")
    with pytest.raises(ValueError, match="must not be empty"):
        calculate("   ")
    with pytest.raises(ValueError, match="Invalid math expression"):
        calculate("2 + * 3")


def test_calculator_registry_error_containment() -> None:
    registry = ToolRegistry(CALCULATOR_TOOLS)
    ok = registry.execute(
        ToolCall(id="c1", name="calculate", arguments={"expression": "6 * 7"})
    )
    assert ok.success is True
    assert ok.content == "6 * 7 = 42"

    bad = registry.execute(
        ToolCall(id="c2", name="calculate", arguments={"expression": "10 / 0"})
    )
    assert bad.success is False
    assert "Division by zero" in (bad.error or "")
