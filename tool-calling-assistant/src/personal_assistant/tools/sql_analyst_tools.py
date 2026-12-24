"""Read-only SQLite schema inspection and SQL query tools."""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from slimstack import Tool, tool

from personal_assistant.tools.sqlite_tools import _connect, _get_db_path

_MAX_QUERY_ROWS = 50
_ALLOWED_FIRST_KEYWORDS = frozenset({"SELECT", "WITH", "EXPLAIN"})
_FORBIDDEN_KEYWORDS = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "REPLACE",
        "TRUNCATE",
        "ATTACH",
        "DETACH",
        "VACUUM",
        "REINDEX",
        "PRAGMA",
    }
)


def _open_readonly() -> sqlite3.Connection:
    # Ensure database and base schema exist before opening in strict read-only URI mode.
    with _connect():
        pass
    db_path = _get_db_path().resolve()
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _validate_readonly_sql(sql: str) -> str:
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("SQL query must not be empty.")
    if ";" in cleaned:
        raise ValueError("Only a single read-only SQL statement is allowed.")

    tokens = cleaned.replace("(", " ").replace(")", " ").split()
    first = tokens[0].upper()
    if first not in _ALLOWED_FIRST_KEYWORDS:
        raise ValueError(
            f"Only read-only SELECT/WITH/EXPLAIN queries are allowed (got {first!r})."
        )
    # Ignore single-quoted string literals when scanning for forbidden keywords.
    unquoted = re.sub(r"'(?:''|[^'])*'", "''", cleaned)
    upper_tokens = {t.upper() for t in unquoted.replace("(", " ").replace(")", " ").split()}
    blocked = sorted(upper_tokens & _FORBIDDEN_KEYWORDS)
    if blocked:
        raise ValueError(f"Blocked non-read-only SQL keyword(s): {', '.join(blocked)}.")
    return cleaned


@tool
def list_tables() -> str:
    """List user tables in the local SQLite database."""
    with _open_readonly() as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    return json.dumps([row["name"] for row in rows])


@tool
def describe_table(table: str) -> str:
    """Inspect column names, types, nullability, defaults, and primary keys for a table.

    Args:
        table: Exact table name to inspect (call list_tables first if unsure).
    """
    cleaned = table.strip()
    if not cleaned:
        raise ValueError("table must not be empty.")

    with _open_readonly() as conn:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (cleaned,),
        ).fetchone()
        if exists is None:
            raise ValueError(f"Table {cleaned!r} does not exist. Use list_tables() to inspect available tables.")
        # Safe to interpolate after confirming exact match in sqlite_master.
        quoted = cleaned.replace('"', '""')
        cols = conn.execute(f'PRAGMA table_info("{quoted}")').fetchall()

    return json.dumps(
        {
            "table": cleaned,
            "columns": [
                {
                    "name": col["name"],
                    "type": col["type"],
                    "notnull": bool(col["notnull"]),
                    "default": col["dflt_value"],
                    "primary_key": bool(col["pk"]),
                }
                for col in cols
            ],
        }
    )


@tool
def run_query(sql: str) -> str:
    """Execute a read-only SQL SELECT query and return capped JSON rows (max 50).

    Blocks write/DDL statements (INSERT, UPDATE, DELETE, DROP, etc.) and opens
    the database in read-only mode. Returns clear SQL errors for self-correction.

    Args:
        sql: Single read-only SQL SELECT query.
    """
    statement = _validate_readonly_sql(sql)
    try:
        with _open_readonly() as conn:
            cur = conn.execute(statement)
            columns = [desc[0] for desc in (cur.description or [])]
            fetched = cur.fetchmany(_MAX_QUERY_ROWS + 1)
    except sqlite3.Error as exc:
        raise ValueError(f"SQL error: {exc}") from exc

    truncated = len(fetched) > _MAX_QUERY_ROWS
    rows: list[dict[str, Any]] = [dict(r) for r in fetched[:_MAX_QUERY_ROWS]]
    return json.dumps(
        {
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
        }
    )


SQL_ANALYST_TOOLS: list[Tool] = [
    list_tables,
    describe_table,
    run_query,
]
