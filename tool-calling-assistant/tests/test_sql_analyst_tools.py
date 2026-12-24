"""Unit and ToolRegistry tests for personal_assistant.tools.sql_analyst_tools."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from slimstack import Tool, ToolRegistry
from slimstack.types.messages import ToolCall

from personal_assistant import (
    ALL_TOOLS,
    SQL_ANALYST_TOOLS,
    add_item,
    describe_table,
    list_tables,
    run_query,
)


def test_sql_analyst_tools_registered() -> None:
    registry = ToolRegistry(ALL_TOOLS)
    assert all(t.name in registry for t in SQL_ANALYST_TOOLS)
    for t in SQL_ANALYST_TOOLS:
        assert isinstance(t, Tool)


def test_list_tables_describe_and_select_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASSISTANT_DB_PATH", str(tmp_path / "analyst.db"))
    add_item("Delete old logs", category="task", amount=0.0)
    add_item("Coffee", category="expense", amount=5.5)

    tables = json.loads(list_tables())
    assert tables == ["items"]

    schema = json.loads(describe_table("items"))
    col_names = [c["name"] for c in schema["columns"]]
    assert "id" in col_names and "title" in col_names and "amount" in col_names

    # Keywords inside single-quoted string literals are allowed
    res = json.loads(run_query("SELECT id, title FROM items WHERE title = 'Delete old logs'"))
    assert res["row_count"] == 1
    assert res["truncated"] is False
    assert res["rows"][0]["title"] == "Delete old logs"


def test_run_query_truncation_guards_and_error_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASSISTANT_DB_PATH", str(tmp_path / "analyst.db"))
    for i in range(55):
        add_item(f"Item {i}", category="bulk")

    capped = json.loads(run_query("SELECT id FROM items ORDER BY id"))
    assert capped["row_count"] == 50
    assert capped["truncated"] is True

    with pytest.raises(ValueError, match="does not exist"):
        describe_table("nonexistent_table")
    with pytest.raises(ValueError, match="Only read-only"):
        run_query("DROP TABLE items")
    with pytest.raises(ValueError, match="Only read-only"):
        run_query("DELETE FROM items WHERE id = 1")
    with pytest.raises(ValueError, match="single read-only"):
        run_query("SELECT 1; DROP TABLE items")
    with pytest.raises(ValueError, match="Blocked non-read-only"):
        run_query("WITH x AS (SELECT 1) DELETE FROM items")
    with pytest.raises(ValueError, match="SQL error:"):
        run_query("SELECT no_such_col FROM items")

    registry = ToolRegistry(SQL_ANALYST_TOOLS)
    bad = registry.execute(
        ToolCall(id="sa1", name="run_query", arguments={"sql": "SELECT missing_col FROM items"})
    )
    assert bad.success is False
    assert "SQL error:" in (bad.error or "")
