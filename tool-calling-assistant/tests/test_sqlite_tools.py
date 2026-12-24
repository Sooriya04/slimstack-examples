"""Unit and ToolRegistry tests for personal_assistant.tools.sqlite_tools."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from slimstack import Tool, ToolRegistry
from slimstack.types.messages import ToolCall

from personal_assistant import (
    ALL_TOOLS,
    SQLITE_CRUD_TOOLS,
    add_item,
    delete_item,
    get_summary,
    list_items,
    update_item,
)


def test_sqlite_crud_tools_registered() -> None:
    registry = ToolRegistry(ALL_TOOLS)
    assert all(t.name in registry for t in SQLITE_CRUD_TOOLS)
    for t in SQLITE_CRUD_TOOLS:
        assert isinstance(t, Tool)


def test_crud_lifecycle_filters_partial_update_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASSISTANT_DB_PATH", str(tmp_path / "items.db"))

    t1 = json.loads(add_item("Buy milk", category="expense", amount=4.5, notes="2L"))
    t2 = json.loads(add_item("Pay rent", category="task", due_date="2020-01-01"))
    t3 = json.loads(add_item("Read docs", category="task", due_date="2020-01-02", status="done"))
    assert t1["id"] == 1
    assert t2["status"] == "open"
    assert t3["status"] == "done"

    # Filtered list
    tasks = json.loads(list_items(category="task"))
    assert [row["id"] for row in tasks] == [2, 3]
    open_tasks = json.loads(list_items(status="open", category="task"))
    assert [row["id"] for row in open_tasks] == [2]

    # Partial update preserves untouched fields
    updated = json.loads(update_item(1, amount=6.0))
    assert updated["amount"] == 6.0
    assert updated["title"] == "Buy milk"
    assert updated["notes"] == "2L"

    # Summary reports totals and overdue items (done item excluded)
    summary = json.loads(get_summary())
    assert summary["total_items"] == 3
    assert summary["total_amount"] == 6.0
    assert summary["by_status"] == {"done": 1, "open": 2}
    assert summary["by_category"] == {"expense": 1, "task": 2}
    assert [r["id"] for r in summary["overdue_items"]] == [2]

    # Delete by ID
    deleted = json.loads(delete_item(2))
    assert deleted == {"deleted": True, "id": 2}
    assert len(json.loads(list_items())) == 2


def test_crud_validation_and_registry_error_containment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASSISTANT_DB_PATH", str(tmp_path / "items.db"))

    with pytest.raises(ValueError, match="must not be empty"):
        add_item("   ")
    with pytest.raises(ValueError, match="at least one field"):
        update_item(1)
    with pytest.raises(ValueError, match="not found"):
        update_item(999, status="done")
    with pytest.raises(ValueError, match="not found"):
        delete_item(999)
    with pytest.raises(ValueError, match="finite number"):
        add_item("bad", amount=float("nan"))

    registry = ToolRegistry(SQLITE_CRUD_TOOLS)
    bad = registry.execute(ToolCall(id="sq1", name="delete_item", arguments={"id": 999}))
    assert bad.success is False
    assert "not found" in (bad.error or "")
