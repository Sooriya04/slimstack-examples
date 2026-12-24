"""Local file reading, writing, editing, deletion, and search tools."""

from __future__ import annotations

from pathlib import Path

from slimstack import Tool, tool

_MAX_READ_BYTES = 100_000


def _require_path(path: str, label: str = "path") -> Path:
    cleaned = path.strip()
    if not cleaned:
        raise ValueError(f"{label} must not be empty.")
    return Path(cleaned).expanduser()


def _require_existing_file(path: str, label: str = "path") -> Path:
    target = _require_path(path, label)
    if not target.exists():
        raise FileNotFoundError(f"File not found: {path.strip()}")
    if target.is_dir():
        raise IsADirectoryError(f"Expected a file, got a directory: {path.strip()}")
    if not target.is_file():
        raise ValueError(f"Path is not a regular file: {path.strip()}")
    return target


def _read_utf8_guarded(target: Path, raw_path: str) -> str:
    size = target.stat().st_size
    if size > _MAX_READ_BYTES:
        raise ValueError(
            f"File {raw_path!r} is too large ({size} bytes; limit is {_MAX_READ_BYTES} bytes)."
        )
    try:
        return target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"File {raw_path!r} is not valid UTF-8 text.") from exc


@tool
def read_file(path: str) -> str:
    """Read and return the UTF-8 text contents of a local file.

    Args:
        path: Path to the text file to read.
    """
    target = _require_existing_file(path)
    return _read_utf8_guarded(target, path.strip())


@tool
def create_file(path: str, content: str, overwrite: bool = False) -> str:
    """Create a new UTF-8 text file (creates parent directories if needed).

    Args:
        path: Destination file path.
        content: Text content to write.
        overwrite: Overwrite if the file already exists (default False).
    """
    target = _require_path(path)
    if target.exists():
        if target.is_dir():
            raise IsADirectoryError(f"Cannot overwrite directory with a file: {path.strip()}")
        if not overwrite:
            raise FileExistsError(
                f"File already exists: {path.strip()}. Pass overwrite=True to replace it."
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Created file: {path.strip()} ({len(content.encode('utf-8'))} bytes)"


@tool
def append_to_file(path: str, content: str) -> str:
    """Append UTF-8 text to the end of a file without overwriting existing content.

    Creates the file (and parent directories) if it does not exist yet.

    Args:
        path: File path to append to.
        content: Text content to append.
    """
    target = _require_path(path)
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"Expected a file, got a directory: {path.strip()}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(content)
    return f"Appended {len(content.encode('utf-8'))} bytes to {path.strip()}"


@tool(requires_approval=True)
def edit_file(path: str, old_text: str, new_text: str) -> str:
    """Replace an exact unique substring inside a UTF-8 file (use new_text='' to delete).

    Fails loudly if old_text is empty, not found (0 matches), or matches more than once.

    Args:
        path: File path to edit.
        old_text: Exact existing text to find (must match exactly once).
        new_text: Replacement text (empty string deletes old_text).
    """
    if not old_text:
        raise ValueError("old_text must not be empty.")
    target = _require_existing_file(path)
    original = _read_utf8_guarded(target, path.strip())
    matches = original.count(old_text)
    if matches == 0:
        raise ValueError(f"old_text not found in {path.strip()!r}.")
    if matches > 1:
        raise ValueError(
            f"old_text matched {matches} times in {path.strip()!r}; provide more context for a unique match."
        )
    updated = original.replace(old_text, new_text, 1)
    target.write_text(updated, encoding="utf-8")
    action = "Deleted" if new_text == "" else "Replaced"
    return f"{action} 1 match in {path.strip()}"


@tool(requires_approval=True)
def delete_file(path: str) -> str:
    """Delete a single local file (rejects directories).

    Args:
        path: Path to the file to remove.
    """
    target = _require_existing_file(path)
    target.unlink()
    return f"Deleted file: {path.strip()}"


@tool
def search_in_file(path: str, keyword: str) -> str:
    """Search for a keyword inside a UTF-8 text file (case-insensitive).

    Args:
        path: File path to search.
        keyword: Text substring to search for.
    """
    if not keyword:
        raise ValueError("keyword must not be empty.")
    target = _require_existing_file(path)
    text = _read_utf8_guarded(target, path.strip())
    needle = keyword.lower()
    hits = [
        f"L{line_no}: {line}"
        for line_no, line in enumerate(text.splitlines(), start=1)
        if needle in line.lower()
    ]
    if not hits:
        return f"No matches for {keyword!r} in {path.strip()}"
    return "\n".join(hits)


FILE_TOOLS: list[Tool] = [
    read_file,
    create_file,
    append_to_file,
    edit_file,
    delete_file,
    search_in_file,
]
