"""Unit and ToolRegistry tests for personal_assistant.tools.time_tools."""

from __future__ import annotations

import re

import pytest
from slimstack import Tool, ToolRegistry
from slimstack.types.messages import ToolCall

from personal_assistant import (
    TIME_TOOLS,
    get_current_date,
    get_current_datetime,
    get_current_day,
    get_current_time,
    get_timezone_info,
)

WEEKDAYS = {
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
}


def test_time_tools_are_slimstack_tools_with_valid_schemas() -> None:
    registry = ToolRegistry(TIME_TOOLS)
    assert len(registry) == 5
    schemas = registry.get_schemas()
    names = {s["function"]["name"] for s in schemas}
    assert names == {
        "get_current_time",
        "get_current_date",
        "get_current_datetime",
        "get_current_day",
        "get_timezone_info",
    }
    for t in TIME_TOOLS:
        assert isinstance(t, Tool)
        params = t.schema["function"]["parameters"]
        assert "timezone" in params["properties"]


def test_direct_tool_outputs_utc() -> None:
    assert re.match(r"^\d{2}:\d{2}:\d{2} UTC$", get_current_time("UTC"))
    assert re.match(r"^\d{4}-\d{2}-\d{2}$", get_current_date("UTC"))
    assert re.match(
        r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \([A-Za-z]+, UTC\+00:00\)$",
        get_current_datetime("UTC"),
    )
    assert get_current_day("UTC") in WEEKDAYS
    assert get_timezone_info("UTC") == "UTC (UTC+00:00)"


def test_local_and_named_timezone_offset() -> None:
    assert re.match(r"^\d{2}:\d{2}:\d{2} .+$", get_current_time())
    assert "UTC+05:30" in get_timezone_info("Asia/Kolkata")
    assert "UTC+05:30" in get_current_datetime("Asia/Kolkata")


def test_invalid_timezone_raises_and_registry_contains_error() -> None:
    with pytest.raises(ValueError, match="Unknown timezone"):
        get_current_time("Mars/Olympus_Mons")

    registry = ToolRegistry(TIME_TOOLS)
    ok = registry.execute(
        ToolCall(id="call-1", name="get_current_day", arguments={"timezone": "UTC"})
    )
    assert ok.success is True
    assert ok.content in WEEKDAYS

    bad = registry.execute(
        ToolCall(id="call-2", name="get_current_time", arguments={"timezone": "Invalid/Zone"})
    )
    assert bad.success is False
    assert "Unknown timezone" in (bad.error or "")
