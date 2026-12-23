"""Unit and ToolRegistry tests for personal_assistant.tools.unit_tools."""

from __future__ import annotations

import pytest
from slimstack import Tool, ToolRegistry
from slimstack.types.messages import ToolCall

from personal_assistant import ALL_TOOLS, UNIT_TOOLS, convert_unit, list_supported_units


def test_unit_tools_registered_and_schemas_valid() -> None:
    registry = ToolRegistry(ALL_TOOLS)
    assert all(t.name in registry for t in UNIT_TOOLS)
    for t in UNIT_TOOLS:
        assert isinstance(t, Tool)

    assert "length:" in list_supported_units()
    assert "temperature: c, f, k" in list_supported_units()


def test_linear_conversions_and_aliases() -> None:
    assert convert_unit(1, "km", "m") == "1 km = 1000 m"
    assert convert_unit(12, "inches", "feet") == "12 in = 1 ft"
    assert convert_unit(1, "kg", "g") == "1 kg = 1000 g"
    assert convert_unit(1, "gb", "mb") == "1 gb = 1024 mb"
    assert convert_unit(2, "hours", "minutes") == "2 h = 120 min"
    assert convert_unit(36, "km/h", "m/s") == "36 kmh = 10 mps"
    assert convert_unit(1, "liters", "ml") == "1 l = 1000 ml"
    assert convert_unit(5, "m", "m") == "5 m = 5 m"


def test_temperature_conversions_and_absolute_zero_guard() -> None:
    assert convert_unit(0, "celsius", "fahrenheit") == "0 c = 32 f"
    assert convert_unit(100, "°C", "kelvin") == "100 c = 373.15 k"
    assert convert_unit(212, "f", "c") == "212 f = 100 c"
    assert convert_unit(0, "k", "c") == "0 k = -273.15 c"

    with pytest.raises(ValueError, match="absolute zero"):
        convert_unit(-1, "k", "c")


def test_invalid_units_and_registry_error_containment() -> None:
    with pytest.raises(ValueError, match="Unsupported unit"):
        convert_unit(10, "parsec", "m")

    with pytest.raises(ValueError, match="incompatible units"):
        convert_unit(10, "km", "kg")

    with pytest.raises(ValueError, match="finite number"):
        convert_unit(float("nan"), "m", "km")

    registry = ToolRegistry(UNIT_TOOLS)
    ok = registry.execute(
        ToolCall(
            id="u1",
            name="convert_unit",
            arguments={"value": 5, "from_unit": "km", "to_unit": "m"},
        )
    )
    assert ok.success is True
    assert ok.content == "5 km = 5000 m"

    bad = registry.execute(
        ToolCall(
            id="u2",
            name="convert_unit",
            arguments={"value": 5, "from_unit": "km", "to_unit": "lb"},
        )
    )
    assert bad.success is False
    assert "incompatible units" in (bad.error or "")
