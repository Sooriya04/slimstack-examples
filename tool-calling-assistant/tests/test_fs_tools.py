"""Unit and ToolRegistry tests for personal_assistant.tools.fs_tools."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from slimstack import Tool, ToolRegistry
from slimstack.types.messages import ToolCall

from personal_assistant import (
    ALL_TOOLS,
    FS_TOOLS,
    copy_file,
    create_dir,
    file_info,
    find_files,
    list_dir,
    move_file,
)


def test_fs_tools_registered() -> None:
    registry = ToolRegistry(ALL_TOOLS)
    assert all(t.name in registry for t in FS_TOOLS)
    for t in FS_TOOLS:
        assert isinstance(t, Tool)


def test_dir_creation_listing_and_file_info(tmp_path: Path) -> None:
    sub = tmp_path / "sub" / "deep"
    create_dir(str(sub))
    assert sub.is_dir()
    assert "Directory is empty" in list_dir(str(sub))

    note = tmp_path / "note.txt"
    note.write_text("hello", encoding="utf-8")

    listing = list_dir(str(tmp_path))
    assert listing.splitlines() == ["sub/", "note.txt"]

    missing_info = json.loads(file_info(str(tmp_path / "nope.txt")))
    assert missing_info["exists"] is False

    dir_info = json.loads(file_info(str(sub)))
    assert dir_info["exists"] is True
    assert dir_info["type"] == "directory"
    assert dir_info["size_bytes"] is None

    f_info = json.loads(file_info(str(note)))
    assert f_info["exists"] is True
    assert f_info["type"] == "file"
    assert f_info["size_bytes"] == 5


def test_copy_move_and_find_files(tmp_path: Path) -> None:
    src = tmp_path / "a.txt"
    src.write_text("payload", encoding="utf-8")

    copied = tmp_path / "nested" / "b.txt"
    copy_file(str(src), str(copied))
    assert src.exists() and copied.read_text(encoding="utf-8") == "payload"

    moved = tmp_path / "nested" / "c.txt"
    move_file(str(src), str(moved))
    assert not src.exists() and moved.read_text(encoding="utf-8") == "payload"

    (tmp_path / "ignore.md").write_text("# md", encoding="utf-8")
    found = find_files("*.txt", str(tmp_path))
    assert found.splitlines() == ["nested/b.txt", "nested/c.txt"]
    assert "No files matching" in find_files("*.pdf", str(tmp_path))

    with pytest.raises(IsADirectoryError):
        copy_file(str(tmp_path / "nested"), str(tmp_path / "x"))

    with pytest.raises(IsADirectoryError):
        move_file(str(moved), str(tmp_path / "nested"))

    registry = ToolRegistry(FS_TOOLS)
    res = registry.execute(
        ToolCall(id="fs1", name="file_info", arguments={"path": str(tmp_path / "absent")})
    )
    assert res.success is True
    assert json.loads(res.content)["exists"] is False
