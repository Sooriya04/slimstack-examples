"""Local file reading tool using SlimStack's @tool decorator."""

from __future__ import annotations

from pathlib import Path

from slimstack import Tool, tool

_MAX_READ_BYTES = 100_000


@tool
def read_file(path: str) -> str:
    """Read and return the UTF-8 text contents of a local file.

    Args:
        path: Path to the text file to read.
    """
    cleaned = path.strip()
    if not cleaned:
        raise ValueError("path must not be empty.")

    target = Path(cleaned).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"File not found: {cleaned}")
    if target.is_dir():
        raise IsADirectoryError(f"Expected a file, got a directory: {cleaned}")
    if not target.is_file():
        raise ValueError(f"Path is not a regular file: {cleaned}")

    size = target.stat().st_size
    if size > _MAX_READ_BYTES:
        raise ValueError(
            f"File {cleaned!r} is too large ({size} bytes; limit is {_MAX_READ_BYTES} bytes)."
        )

    try:
        return target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"File {cleaned!r} is not valid UTF-8 text.") from exc


FILE_TOOLS: list[Tool] = [read_file]
