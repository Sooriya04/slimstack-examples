"""Unit and ToolRegistry tests for personal_assistant.tools.file_tools."""

from __future__ import annotations

from pathlib import Path

import pytest
from slimstack import Tool, ToolRegistry
from slimstack.types.messages import ToolCall

from personal_assistant import (
    ALL_TOOLS,
    FILE_TOOLS,
    append_to_file,
    create_file,
    delete_file,
    edit_file,
    read_file,
    search_in_file,
)
from personal_assistant.tools.file_tools import _MAX_READ_BYTES


def test_file_tools_registered() -> None:
    registry = ToolRegistry(ALL_TOOLS)
    assert all(t.name in registry for t in FILE_TOOLS)
    for t in FILE_TOOLS:
        assert isinstance(t, Tool)


def test_read_file_and_errors(tmp_path: Path) -> None:
    sample = tmp_path / "notes.txt"
    sample.write_text("Hello SlimStack\nLine 2\n", encoding="utf-8")
    assert read_file(str(sample)) == "Hello SlimStack\nLine 2\n"

    with pytest.raises(ValueError, match="must not be empty"):
        read_file("   ")
    with pytest.raises(FileNotFoundError, match="File not found"):
        read_file(str(tmp_path / "missing.txt"))
    with pytest.raises(IsADirectoryError, match="Expected a file"):
        read_file(str(tmp_path))

    binary = tmp_path / "data.bin"
    binary.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(ValueError, match="not valid UTF-8"):
        read_file(str(binary))

    huge = tmp_path / "huge.txt"
    huge.write_text("a" * (_MAX_READ_BYTES + 1), encoding="utf-8")
    with pytest.raises(ValueError, match="too large"):
        read_file(str(huge))


def test_create_append_edit_search_delete_lifecycle(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "todo.txt"

    create_file(str(target), "line one\nline two\n")
    assert read_file(str(target)) == "line one\nline two\n"

    with pytest.raises(FileExistsError, match="already exists"):
        create_file(str(target), "overwrite me")

    create_file(str(target), "alpha\nbeta\n", overwrite=True)
    append_to_file(str(target), "gamma\n")
    assert read_file(str(target)) == "alpha\nbeta\ngamma\n"

    edit_file(str(target), "beta", "BETA")
    assert read_file(str(target)) == "alpha\nBETA\ngamma\n"

    # Delete substring via new_text=""
    edit_file(str(target), "BETA\n", "")
    assert read_file(str(target)) == "alpha\ngamma\n"

    # Fail loudly on 0 matches and multiple matches
    with pytest.raises(ValueError, match="not found"):
        edit_file(str(target), "missing", "x")

    dup = tmp_path / "dup.txt"
    dup.write_text("foo foo", encoding="utf-8")
    with pytest.raises(ValueError, match="matched 2 times"):
        edit_file(str(dup), "foo", "bar")

    # Search
    assert search_in_file(str(target), "GAMMA") == "L2: gamma"
    assert "No matches" in search_in_file(str(target), "zzz")

    # Delete file rejects directories
    with pytest.raises(IsADirectoryError, match="Expected a file"):
        delete_file(str(tmp_path))

    delete_file(str(target))
    assert not target.exists()

    registry = ToolRegistry(FILE_TOOLS)
    bad = registry.execute(
        ToolCall(id="f1", name="read_file", arguments={"path": str(target)})
    )
    assert bad.success is False
    assert "File not found" in (bad.error or "")
