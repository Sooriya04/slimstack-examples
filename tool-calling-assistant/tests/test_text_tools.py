"""Unit and ToolRegistry tests for personal_assistant.tools.text_tools."""

from __future__ import annotations

from slimstack import Tool, ToolRegistry
from slimstack.types.messages import ToolCall

from personal_assistant import (
    ALL_TOOLS,
    TEXT_TOOLS,
    count_characters,
    count_words,
    get_text_stats,
)


def test_text_tools_registered_and_schemas_valid() -> None:
    registry = ToolRegistry(ALL_TOOLS)
    assert all(t.name in registry for t in TEXT_TOOLS)
    for t in TEXT_TOOLS:
        assert isinstance(t, Tool)


def test_count_words_and_characters() -> None:
    assert count_words("") == "0 words"
    assert count_words("hello") == "1 word"
    assert count_words("Hello   slimstack\nworld") == "3 words"

    assert count_characters("a b\nc") == "5 characters (including spaces)"
    assert count_characters("a b\nc", include_spaces=False) == "3 characters (excluding spaces)"
    assert count_characters("x") == "1 character (including spaces)"


def test_get_text_stats_and_registry_execution() -> None:
    sample = "Hello world. How are you?\n\nFine thanks!"
    stats = get_text_stats(sample)
    assert "Words: 7" in stats
    assert "Paragraphs: 2" in stats
    assert "Sentences: 3" in stats
    assert "Lines: 3" in stats

    empty_stats = get_text_stats("")
    assert "Words: 0" in empty_stats
    assert "Sentences: 0" in empty_stats
    assert "Paragraphs: 0" in empty_stats
    assert "Average word length: 0.00" in empty_stats

    registry = ToolRegistry(TEXT_TOOLS)
    res = registry.execute(
        ToolCall(
            id="t1",
            name="count_words",
            arguments={"text": "one two three four"},
        )
    )
    assert res.success is True
    assert res.content == "4 words"
