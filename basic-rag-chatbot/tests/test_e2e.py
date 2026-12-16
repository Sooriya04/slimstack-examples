"""End-to-end integration tests exercising the full Phase 2-4 pipeline."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from slimstack import EmbeddingError
from slimstack.types.engine import ModelResponse
from slimstack.types.messages import Message

from rag_chatbot.chatbot import INSUFFICIENT_CONTEXT_MESSAGE, RAGChatbot
from rag_chatbot.cli import run_chat_loop
from rag_chatbot.config import Settings
from rag_chatbot.generation import AnswerGenerator
from rag_chatbot.ingestion import IngestionError, ingest_documents
from rag_chatbot.retrieval import RetrievalService, StorageNotFoundError
from tests.conftest import FakeEmbedder, make_minimal_pdf


class InspectingFakeModel:
    """Fake Model capturing full prompts/histories sent by RAGChatbot."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.recorded_messages: list[list[Message]] = []

    async def agenerate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        self.recorded_messages.append(list(messages))
        text = self._replies.pop(0) if self._replies else "Default grounded answer [1]."
        return ModelResponse(message=Message(role="assistant", content=text))

    async def aclose(self) -> None:
        return None


class BrokenEmbedder(FakeEmbedder):
    async def embed_documents(self, texts: Any) -> list[list[float]]:
        raise EmbeddingError("Embedding endpoint unavailable", status_code=503)


@pytest.mark.asyncio
async def test_e2e_ingest_reopen_ask_followup_and_clear_preserves_chroma(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    docs_dir = tmp_path / "documents"
    storage_dir = tmp_path / "storage"
    docs_dir.mkdir()

    (docs_dir / "guide.txt").write_text(
        "SlimStack uses httpx and pydantic for async inference.",
        encoding="utf-8",
    )
    (docs_dir / "arch.md").write_text(
        "# Architecture\n\nChromaVectorStore persists vectors locally on disk.",
        encoding="utf-8",
    )
    (docs_dir / "paper.pdf").write_bytes(
        make_minimal_pdf("SlimStack supports PDFLoader with pypdf.")
    )
    (docs_dir / "empty.txt").write_text("   \n  ", encoding="utf-8")
    (docs_dir / "ignored.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    settings = Settings(
        openai_api_key="test-key",
        documents_dir=docs_dir,
        storage_dir=storage_dir,
        chunk_size=300,
        chunk_overlap=30,
        top_k=5,
        memory_window=3,
    )

    embedder = FakeEmbedder()
    ingest_res = await ingest_documents(settings, embedder=embedder)

    assert [p.name for p in ingest_res.files_discovered] == [
        "arch.md",
        "empty.txt",
        "guide.txt",
        "paper.pdf",
    ]
    assert len(ingest_res.files_processed) == 4
    assert ingest_res.files_failed == []
    assert ingest_res.chunks_indexed == 3

    # Session 1: open persisted Chroma, ask + follow-up, then close.
    model1 = InspectingFakeModel(
        [
            "SlimStack uses httpx and pydantic [1].",
            "It persists vectors locally via ChromaVectorStore [1].",
        ]
    )
    async with RAGChatbot(
        settings,
        retrieval_service=RetrievalService(settings, embedder=embedder),
        generator=AnswerGenerator(settings, model=model1),  # type: ignore[arg-type]
    ) as bot1:
        assert bot1.indexed_count == 3
        ans1 = await bot1.ask("What dependencies does SlimStack use?")
        assert ans1.has_sufficient_context is True
        assert ans1.sources

        # Verify retrieved chunks reached the model inside <document_chunk> tags.
        user_prompt_1 = model1.recorded_messages[0][-1].content or ""
        assert "<document_chunk" in user_prompt_1

        ans2 = await bot1.ask("How does it persist vectors?")
        assert ans2.has_sufficient_context is True
        # Follow-up must include prior exchange in messages sent to model.
        assert len(model1.recorded_messages[1]) == 4

    # Session 2: reopen fresh instances from disk and verify /clear keeps Chroma intact.
    model2 = InspectingFakeModel(
        [
            "Persisted chunks survived restart [1].",
            "Chunks are still present after /clear [1].",
        ]
    )
    inputs: Iterator[str] = iter(
        [
            "Are documents still persisted?",
            "/clear",
            "Are documents still there after clear?",
            "/sources",
            "/exit",
        ]
    )
    async with RAGChatbot(
        settings,
        retrieval_service=RetrievalService(settings, embedder=embedder),
        generator=AnswerGenerator(settings, model=model2),  # type: ignore[arg-type]
    ) as bot2:
        exit_code = await run_chat_loop(bot2, input_fn=lambda _p: next(inputs))
        assert exit_code == 0
        # History only contains the post-/clear exchange (2 messages).
        history = await bot2.get_history()
        assert len(history) == 2
        assert history[0].content == "Are documents still there after clear?"

    out = capsys.readouterr().out
    assert "Persisted chunks survived restart [1]." in out
    assert "Conversation history cleared." in out
    assert "Chunks are still present after /clear [1]." in out
    assert "Sources:" in out

    # Insufficient evidence check with strict threshold.
    strict_settings = settings.model_copy(update={"score_threshold": 2.0})
    model3 = InspectingFakeModel([])
    async with RAGChatbot(
        strict_settings,
        retrieval_service=RetrievalService(strict_settings, embedder=embedder),
        generator=AnswerGenerator(strict_settings, model=model3),  # type: ignore[arg-type]
    ) as strict_bot:
        no_ctx = await strict_bot.ask("Unanswerable question")
        assert no_ctx.has_sufficient_context is False
        assert no_ctx.answer == INSUFFICIENT_CONTEXT_MESSAGE
        assert no_ctx.sources == []
        assert model3.recorded_messages == []


def test_uninitialized_storage_dir_does_not_create_sqlite(tmp_path: Path) -> None:
    docs_dir = tmp_path / "documents"
    storage_dir = tmp_path / "storage"
    docs_dir.mkdir()
    storage_dir.mkdir()
    (storage_dir / ".gitkeep").write_text("", encoding="utf-8")

    settings = Settings(
        openai_api_key="test-key",
        documents_dir=docs_dir,
        storage_dir=storage_dir,
    )
    with pytest.raises(StorageNotFoundError):
        RetrievalService(settings)

    assert not (storage_dir / "chroma.sqlite3").exists()


@pytest.mark.asyncio
async def test_ingestion_wraps_embedding_failure(sample_settings: Settings) -> None:
    (sample_settings.documents_dir / "doc.txt").write_text("Hello world", encoding="utf-8")
    with pytest.raises(IngestionError, match="Failed to embed or index chunks"):
        await ingest_documents(sample_settings, embedder=BrokenEmbedder())
