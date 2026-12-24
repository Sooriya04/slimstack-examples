"""Directory, metadata, copy/move, and file discovery tools."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from slimstack import Tool, tool

from personal_assistant.tools.file_tools import _require_existing_file, _require_path


def _require_existing_dir(path: str, label: str = "path") -> Path:
    target = _require_path(path, label)
    if not target.exists():
        raise FileNotFoundError(f"Directory not found: {path.strip()}")
    if not target.is_dir():
        raise NotADirectoryError(f"Expected a directory, got a file: {path.strip()}")
    return target


@tool
def list_dir(path: str = ".") -> str:
    """List files and subdirectories inside a directory.

    Args:
        path: Directory path to list (defaults to current directory '.').
    """
    target = _require_existing_dir(path)
    entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    if not entries:
        return f"Directory is empty: {path.strip()}"
    lines = [
        f"{entry.name}/" if entry.is_dir() else entry.name
        for entry in entries
    ]
    return "\n".join(lines)


@tool
def create_dir(path: str) -> str:
    """Create a directory (including any missing parent directories).

    Args:
        path: Directory path to create.
    """
    target = _require_path(path)
    if target.exists() and not target.is_dir():
        raise FileExistsError(f"A file already exists at path: {path.strip()}")
    target.mkdir(parents=True, exist_ok=True)
    return f"Directory ready: {path.strip()}"


@tool
def file_info(path: str) -> str:
    """Inspect whether a path exists, whether it is a file or folder, and its size in bytes.

    Args:
        path: Path to inspect.
    """
    target = _require_path(path)
    if not target.exists():
        return json.dumps({"exists": False, "path": path.strip()})

    if target.is_dir():
        kind = "directory"
        size_bytes: int | None = None
    elif target.is_file():
        kind = "file"
        size_bytes = target.stat().st_size
    else:
        kind = "other"
        size_bytes = None

    return json.dumps(
        {
            "exists": True,
            "path": path.strip(),
            "type": kind,
            "size_bytes": size_bytes,
        }
    )


@tool(requires_approval=True)
def move_file(src: str, dst: str) -> str:
    """Move or rename a file (rejects directories; creates destination parent dirs).

    Args:
        src: Source file path.
        dst: Destination file path.
    """
    source = _require_existing_file(src, label="src")
    dest = _require_path(dst, label="dst")
    if dest.exists() and dest.is_dir():
        raise IsADirectoryError(f"Destination must be a file path, got directory: {dst.strip()}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(dest))
    return f"Moved {src.strip()} -> {dst.strip()}"


@tool
def copy_file(src: str, dst: str) -> str:
    """Copy a file to a new destination (rejects directories; creates parent dirs).

    Args:
        src: Source file path.
        dst: Destination file path.
    """
    source = _require_existing_file(src, label="src")
    dest = _require_path(dst, label="dst")
    if dest.exists() and dest.is_dir():
        raise IsADirectoryError(f"Destination must be a file path, got directory: {dst.strip()}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(source), str(dest))
    return f"Copied {src.strip()} -> {dst.strip()}"


@tool
def find_files(pattern: str, path: str = ".") -> str:
    """Recursively find files matching a glob pattern (e.g., '*.txt', '*.py').

    Args:
        pattern: Glob filename pattern (e.g., '*.txt').
        path: Root directory to search (defaults to '.').
    """
    cleaned_pattern = pattern.strip()
    if not cleaned_pattern:
        raise ValueError("pattern must not be empty.")
    root = _require_existing_dir(path)
    matches = sorted(
        (p.relative_to(root).as_posix() for p in root.rglob(cleaned_pattern) if p.is_file())
    )
    if not matches:
        return f"No files matching {cleaned_pattern!r} in {path.strip()}"
    return "\n".join(matches)


FS_TOOLS: list[Tool] = [
    list_dir,
    create_dir,
    file_info,
    move_file,
    copy_file,
    find_files,
]
