"""Unit and ToolRegistry tests for personal_assistant.tools.file_tools."""

from __future__ import annotations

from pathlib import Path

import pytest
from slimstack import Tool, ToolRegistry
from slimstack.types.messages import ToolCall

from personal_assistant import ALL_TOOLS, FILE_TOOLS, read_file
from personal_assistant.tools.file_tools import _MAX_READ_BYTES


def test_file_tool_registered() -> None:
    registry = ToolRegistry(ALL_TOOLS)
    assert all(t.name in registry for t in FILE_TOOLS)
    assert isinstance(read_file, Tool)


def test_read_file_reads_utf8_text(tmp_path: Path) -> None:
    sample = tmp_path / "notes.txt"
    sample.write_text("Hello SlimStack\nLine 2\n", encoding="utf-8")

    assert read_file(str(sample)) == "Hello SlimStack\nLine 2\n"


def test_read_file_errors_and_registry_containment(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        read_file("   ")

    missing = tmp_path / "missing.txt"
    with pytest.raises(FileNotFoundError, match="File not found"):
        read_file(str(missing))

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

    registry = ToolRegistry(FILE_TOOLS)
    bad = registry.execute(
        ToolCall(id="f1", name="read_file", arguments={"path": str(missing)})
    )
    assert bad.success is False
    assert "File not found" in (bad.error or "")
