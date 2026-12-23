"""Text utility tools (word count, character count, statistics) using SlimStack's @tool."""

from __future__ import annotations

import re

from slimstack import Tool, tool

_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
_READING_WPM = 200


@tool
def count_words(text: str) -> str:
    """Count the number of whitespace-separated words in the given text.

    Args:
        text: Input text to inspect.
    """
    count = len(text.split())
    return f"{count} word" if count == 1 else f"{count} words"


@tool
def count_characters(text: str, include_spaces: bool = True) -> str:
    """Count characters in the given text, optionally excluding whitespace.

    Args:
        text: Input text to inspect.
        include_spaces: Include spaces, tabs, and newlines when True.
    """
    if include_spaces:
        count = len(text)
        label = "character (including spaces)" if count == 1 else "characters (including spaces)"
    else:
        count = sum(1 for ch in text if not ch.isspace())
        label = "character (excluding spaces)" if count == 1 else "characters (excluding spaces)"
    return f"{count} {label}"


@tool
def get_text_stats(text: str) -> str:
    """Compute summary statistics for the given text.

    Args:
        text: Input text to analyze.
    """
    words = text.split()
    word_count = len(words)
    char_with_spaces = len(text)
    char_without_spaces = sum(1 for ch in text if not ch.isspace())
    line_count = len(text.splitlines()) if text else 0
    paragraph_count = len([p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]) if text.strip() else 0
    sentence_count = (
        len([s for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()])
        if text.strip()
        else 0
    )
    avg_word_len = (sum(len(w) for w in words) / word_count) if word_count else 0.0
    reading_seconds = round((word_count / _READING_WPM) * 60)

    return "\n".join(
        [
            f"Words: {word_count}",
            f"Characters (with spaces): {char_with_spaces}",
            f"Characters (without spaces): {char_without_spaces}",
            f"Lines: {line_count}",
            f"Paragraphs: {paragraph_count}",
            f"Sentences: {sentence_count}",
            f"Average word length: {avg_word_len:.2f}",
            f"Estimated reading time: ~{reading_seconds}s (at {_READING_WPM} wpm)",
        ]
    )


TEXT_TOOLS: list[Tool] = [
    count_words,
    count_characters,
    get_text_stats,
]
