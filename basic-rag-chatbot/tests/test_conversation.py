"""Tests for Phase 4 conversation memory, multi-turn RAG, and interactive chat CLI."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from slimstack import InMemoryVectorStore, ModelError, VectorRecord
from slimstack.types.engine import ModelResponse
from slimstack.types.messages import Message

from rag_chatbot.chatbot import RAGChatbot
from rag_chatbot.cli import main as cli_main
from rag_chatbot.cli import run_chat_loop
from rag_chatbot.config import Settings
from rag_chatbot.conversation import ConversationManager
from rag_chatbot.generation import AnswerGenerator, GenerationError
from rag_chatbot.ingestion import ingest_documents
from rag_chatbot.retrieval import RetrievalService
from tests.conftest import FakeEmbedder


class SequentialFakeModel:
    """Fake Model that can succeed or fail per turn and records message history."""

    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Message]] = []
        self.closed = False

    async def agenerate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        self.calls.append(list(messages))
        if not self._responses:
            raise AssertionError("No more fake responses configured.")
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return ModelResponse(message=Message(role="assistant", content=next_item))

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_conversation_manager_ordering_window_and_clear() -> None:
    manager = ConversationManager(window_turns=2)

    await manager.save_exchange("Q1", "A1")
    await manager.save_exchange("Q2", "A2")
    await manager.save_exchange("Q3", "A3")

    history = await manager.get_history()
    assert [(m.role, m.content) for m in history] == [
        ("user", "Q2"),
        ("assistant", "A2"),
        ("user", "Q3"),
        ("assistant", "A3"),
    ]

    with pytest.raises(ValueError):
        await manager.save_exchange("   ", "A4")

    await manager.clear()
    assert await manager.get_history() == []


@pytest.mark.asyncio
async def test_multiturn_followup_retrieval_and_failed_exchange_not_saved(
    sample_settings: Settings,
) -> None:
    embedder = FakeEmbedder()
    store = InMemoryVectorStore()
    await store.add(
        [
            VectorRecord(
                id="c1",
                vector=await embedder.embed_query("SlimStack"),
                text="SlimStack is minimal and async-first.",
                metadata={"file_name": "overview.md", "chunk_index": 0},
            ),
            VectorRecord(
                id="c2",
                vector=await embedder.embed_query("SlimStack limitations"),
                text="SlimStack does not include a built-in web UI.",
                metadata={"file_name": "limits.md", "chunk_index": 0},
            ),
        ]
    )

    retrieval = RetrievalService(sample_settings, embedder=embedder, vectorstore=store)
    model = SequentialFakeModel(
        [
            "SlimStack is minimal and async-first [1].",
            ModelError("Temporary outage", status_code=503),
            "Its main limitation is no built-in web UI [1].",
        ]
    )
    generator = AnswerGenerator(sample_settings, model=model)  # type: ignore[arg-type]

    async with RAGChatbot(sample_settings, retrieval_service=retrieval, generator=generator) as bot:
        res1 = await bot.ask("What is SlimStack?")
        assert res1.sources

        with pytest.raises(GenerationError):
            await bot.ask("Will this fail?")

        # Failed exchange must NOT be saved into memory.
        history_after_fail = await bot.get_history()
        assert len(history_after_fail) == 2

        # Follow-up should receive prior history and still run retrieval.
        res2 = await bot.ask("What are its limitations?")
        assert "no built-in web UI" in res2.answer
        assert len(await bot.get_history()) == 4

    # Caller-injected model/generator remain open; owned Model is closed on aclose().
    assert model.closed is False
    owned_gen = AnswerGenerator(sample_settings)
    assert owned_gen._model._client.is_closed is False
    await owned_gen.aclose()
    assert owned_gen._model._client.is_closed is True
    # Third model call received system + 2 history messages + current user message.
    assert len(model.calls[2]) == 4
    assert model.calls[2][1].content == "What is SlimStack?"
    assert model.calls[2][2].content == "SlimStack is minimal and async-first [1]."
    # Embedder was called for all 3 substantive questions (plus 2 setup embeddings).
    assert len(embedder.query_calls) == 5
    assert "What is SlimStack?" in embedder.query_calls[-1]


@pytest.mark.asyncio
async def test_chat_loop_commands_errors_and_eof(
    sample_settings: Settings,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (sample_settings.documents_dir / "doc.md").write_text(
        "# Guide\n\nChroma persists vectors on disk.",
        encoding="utf-8",
    )
    embedder = FakeEmbedder()
    await ingest_documents(sample_settings, embedder=embedder)

    retrieval = RetrievalService(sample_settings, embedder=embedder)
    model = SequentialFakeModel(
        [
            "Chroma persists vectors on disk [1].",
            ModelError("Transient error", status_code=500),
            "Follow-up answer [1].",
        ]
    )
    generator = AnswerGenerator(sample_settings, model=model)  # type: ignore[arg-type]

    scripted_inputs: Iterator[str] = iter(
        [
            "   ",
            "/help",
            "/sources",
            "Where are vectors stored?",
            "/sources",
            "Failing question",
            "Follow-up question",
            "/clear",
            "/exit",
        ]
    )

    async with RAGChatbot(sample_settings, retrieval_service=retrieval, generator=generator) as bot:
        code = await run_chat_loop(bot, input_fn=lambda _prompt: next(scripted_inputs))

    assert code == 0
    captured = capsys.readouterr()
    assert "SlimStack RAG Chatbot" in captured.out
    assert "Available commands:" in captured.out
    assert "No sources from the previous answer." in captured.out
    assert "1. doc.md" in captured.out
    assert "Transient error" in captured.err
    assert "Follow-up answer [1]." in captured.out
    assert "Conversation history cleared." in captured.out
    assert "Goodbye!" in captured.out
    assert model.closed is False


@pytest.mark.asyncio
async def test_chat_loop_eof_and_keyboard_interrupt(sample_settings: Settings) -> None:
    embedder = FakeEmbedder()
    store = InMemoryVectorStore()
    retrieval = RetrievalService(sample_settings, embedder=embedder, vectorstore=store)
    generator = AnswerGenerator(sample_settings, model=SequentialFakeModel([]))  # type: ignore[arg-type]

    def raise_eof(_prompt: str) -> str:
        raise EOFError

    def raise_interrupt(_prompt: str) -> str:
        raise KeyboardInterrupt

    async with RAGChatbot(sample_settings, retrieval_service=retrieval, generator=generator) as bot:
        assert await run_chat_loop(bot, input_fn=raise_eof) == 0
        assert await run_chat_loop(bot, input_fn=raise_interrupt) == 130


def test_cli_chat_missing_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    code = cli_main(
        [
            "chat",
            "--env-file",
            str(tmp_path / "missing.env"),
            "--storage-dir",
            str(tmp_path / "no-storage"),
        ]
    )
    assert code == 1
