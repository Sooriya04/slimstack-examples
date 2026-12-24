"""Local SQLite structured CRUD and summary tools (stdlib sqlite3)."""

from __future__ import annotations

import json
import math
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from slimstack import Tool, tool

DEFAULT_DB_PATH = "./assistant.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    status TEXT NOT NULL DEFAULT 'open',
    amount REAL,
    due_date TEXT,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""


def _get_db_path() -> Path:
    raw = os.environ.get("ASSISTANT_DB_PATH", DEFAULT_DB_PATH).strip()
    return Path(raw or DEFAULT_DB_PATH).expanduser()


def _connect() -> sqlite3.Connection:
    db_path = _get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(_SCHEMA_SQL)
    return conn


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row)


def _validate_amount(amount: float | None) -> float | None:
    if amount is None:
        return None
    if isinstance(amount, bool) or not math.isfinite(amount):
        raise ValueError(f"amount must be a finite number, got {amount!r}.")
    return float(amount)


@tool
def add_item(
    title: str,
    category: str = "general",
    amount: float | None = None,
    due_date: str | None = None,
    status: str = "open",
    notes: str = "",
) -> str:
    """Insert a structured record (task, note, or expense) into the local SQLite database.

    Args:
        title: Short title or description of the item.
        category: Category label (e.g., 'task', 'note', 'expense', 'general').
        amount: Optional numeric amount (useful for expenses).
        due_date: Optional due date in YYYY-MM-DD format.
        status: Initial status (default 'open').
        notes: Optional extra details.
    """
    cleaned_title = title.strip()
    if not cleaned_title:
        raise ValueError("title must not be empty.")
    cleaned_category = category.strip() or "general"
    cleaned_status = status.strip() or "open"
    cleaned_due = due_date.strip() if due_date and due_date.strip() else None
    valid_amount = _validate_amount(amount)
    now = _utc_now_iso()

    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO items (title, category, status, amount, due_date, notes, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cleaned_title,
                cleaned_category,
                cleaned_status,
                valid_amount,
                cleaned_due,
                notes.strip(),
                now,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM items WHERE id = ?", (cur.lastrowid,)).fetchone()
    return json.dumps(_row_to_dict(row))


@tool
def list_items(status: str | None = None, category: str | None = None) -> str:
    """List items from the SQLite database with optional status and category filters.

    Args:
        status: Optional exact status filter (e.g., 'open', 'done').
        category: Optional exact category filter (e.g., 'task', 'expense').
    """
    clauses: list[str] = []
    params: list[Any] = []
    if status is not None and status.strip():
        clauses.append("status = ?")
        params.append(status.strip())
    if category is not None and category.strip():
        clauses.append("category = ?")
        params.append(category.strip())

    sql = "SELECT * FROM items"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id ASC"

    with _connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return json.dumps([_row_to_dict(r) for r in rows])


@tool
def update_item(
    id: int,
    title: str | None = None,
    category: str | None = None,
    status: str | None = None,
    amount: float | None = None,
    due_date: str | None = None,
    notes: str | None = None,
) -> str:
    """Partially update an existing item by ID (only supplied fields are changed).

    Args:
        id: Integer ID of the item to update.
        title: Optional new title.
        category: Optional new category.
        status: Optional new status (e.g., 'open', 'done').
        amount: Optional new numeric amount.
        due_date: Optional new due date (YYYY-MM-DD).
        notes: Optional new notes text.
    """
    if isinstance(id, bool) or id <= 0:
        raise ValueError("id must be a positive integer.")

    updates: list[str] = []
    params: list[Any] = []

    if title is not None:
        cleaned = title.strip()
        if not cleaned:
            raise ValueError("title must not be empty.")
        updates.append("title = ?")
        params.append(cleaned)
    if category is not None:
        cleaned = category.strip()
        if not cleaned:
            raise ValueError("category must not be empty.")
        updates.append("category = ?")
        params.append(cleaned)
    if status is not None:
        cleaned = status.strip()
        if not cleaned:
            raise ValueError("status must not be empty.")
        updates.append("status = ?")
        params.append(cleaned)
    if amount is not None:
        updates.append("amount = ?")
        params.append(_validate_amount(amount))
    if due_date is not None:
        updates.append("due_date = ?")
        params.append(due_date.strip() or None)
    if notes is not None:
        updates.append("notes = ?")
        params.append(notes.strip())

    if not updates:
        raise ValueError("Provide at least one field to update.")

    updates.append("updated_at = ?")
    params.append(_utc_now_iso())
    params.append(id)

    with _connect() as conn:
        cur = conn.execute(f"UPDATE items SET {', '.join(updates)} WHERE id = ?", params)
        if cur.rowcount == 0:
            raise ValueError(f"Item with id={id} not found.")
        row = conn.execute("SELECT * FROM items WHERE id = ?", (id,)).fetchone()
    return json.dumps(_row_to_dict(row))


@tool(requires_approval=True)
def delete_item(id: int) -> str:
    """Delete an item from the SQLite database by its integer ID.

    Args:
        id: Integer ID of the item to delete.
    """
    if isinstance(id, bool) or id <= 0:
        raise ValueError("id must be a positive integer.")

    with _connect() as conn:
        cur = conn.execute("DELETE FROM items WHERE id = ?", (id,))
        if cur.rowcount == 0:
            raise ValueError(f"Item with id={id} not found.")
    return json.dumps({"deleted": True, "id": id})


@tool
def get_summary() -> str:
    """Return summary counts, total amount, and overdue items from the SQLite database."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with _connect() as conn:
        total_items = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
        total_amount = conn.execute("SELECT COALESCE(SUM(amount), 0.0) FROM items").fetchone()[0]
        status_rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM items GROUP BY status ORDER BY status"
        ).fetchall()
        category_rows = conn.execute(
            "SELECT category, COUNT(*) AS cnt FROM items GROUP BY category ORDER BY category"
        ).fetchall()
        overdue_rows = conn.execute(
            """
            SELECT id, title, category, status, due_date
            FROM items
            WHERE due_date IS NOT NULL AND due_date < ? AND lower(status) != 'done'
            ORDER BY due_date ASC, id ASC
            """,
            (today,),
        ).fetchall()

    return json.dumps(
        {
            "total_items": int(total_items),
            "total_amount": round(float(total_amount), 2),
            "by_status": {row["status"]: int(row["cnt"]) for row in status_rows},
            "by_category": {row["category"]: int(row["cnt"]) for row in category_rows},
            "overdue_items": [_row_to_dict(r) for r in overdue_rows],
        }
    )


SQLITE_CRUD_TOOLS: list[Tool] = [
    add_item,
    list_items,
    update_item,
    delete_item,
    get_summary,
]
