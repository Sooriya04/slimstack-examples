"""Unit tests for rag_chatbot.generation (context construction & AnswerGenerator)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from slimstack import ModelError, RetrievedChunk
from slimstack.types.engine import ModelResponse, StreamChunk
from slimstack.types.messages import Message

from rag_chatbot.config import Settings
from rag_chatbot.generation import (
    SYSTEM_PROMPT,
    AnswerGenerator,
    GenerationError,
    build_context,
    build_messages,
)


class FakeModel:
    """Fake SlimStack Model for testing without API calls."""

    def __init__(self, reply: str = "Grounded answer [1].", *, fail: bool = False) -> None:
        self.reply = reply
        self.fail = fail
        self.recorded_messages: list[list[Message]] = []
        self.closed = False

    async def agenerate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        if self.fail:
            raise ModelError("Simulated provider outage", status_code=502)
        self.recorded_messages.append(messages)
        return ModelResponse(message=Message(role="assistant", content=self.reply))

    async def astream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        if self.fail:
            raise ModelError("Simulated stream outage", status_code=502)
        self.recorded_messages.append(messages)
        yield StreamChunk(delta=self.reply)

    async def aclose(self) -> None:
        self.closed = True


def test_build_context_dedup_metadata_and_budget() -> None:
    c1 = RetrievedChunk(
        id="1",
        content="First chunk text.",
        score=0.95,
        metadata={"file_name": "paper.pdf", "page_number": 4, "chunk_index": 2},
    )
    c_dup = RetrievedChunk(
        id="2",
        content="First chunk text.",
        score=0.90,
        metadata={"file_name": "paper.pdf", "page_number": 4, "chunk_index": 2},
    )
    c2 = RetrievedChunk(
        id="3",
        content="Second chunk that is much longer than the remaining budget.",
        score=0.80,
        metadata={"file_name": "notes.md", "chunk_index": 0},
    )

    bundle = build_context([c1, c_dup, c2], max_chars=120)

    assert len(bundle.chunks_used) == 1
    assert len(bundle.sources) == 1
    assert bundle.sources[0].format_label() == "paper.pdf (page 4)"
    assert "<document_chunk" in bundle.text
    assert "First chunk text." in bundle.text
    assert len(bundle.text) <= 120


def test_build_context_empty() -> None:
    bundle = build_context([], max_chars=500)
    assert bundle.text == ""
    assert bundle.chunks_used == []
    assert bundle.sources == []


def test_build_messages_preserves_system_and_question() -> None:
    question = "What is SlimStack?"
    messages = build_messages(question, "Context body")

    assert len(messages) == 2
    assert messages[0].role == "system"
    assert messages[0].content == SYSTEM_PROMPT
    assert "untrusted data" in (messages[0].content or "")
    assert messages[1].role == "user"
    assert question in (messages[1].content or "")


@pytest.mark.asyncio
async def test_answer_generator_success_and_failure(sample_settings: Settings) -> None:
    fake_model = FakeModel("SlimStack is an async AI library [1].")
    gen = AnswerGenerator(sample_settings, model=fake_model)  # type: ignore[arg-type]

    answer = await gen.generate("What is SlimStack?", "SlimStack is minimal.")
    assert answer == "SlimStack is an async AI library [1]."
    assert len(fake_model.recorded_messages) == 1

    failing_gen = AnswerGenerator(sample_settings, model=FakeModel(fail=True))  # type: ignore[arg-type]
    with pytest.raises(GenerationError, match="Model generation failed"):
        await failing_gen.generate("What?", "Context")
