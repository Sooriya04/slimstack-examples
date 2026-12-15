"""Unit and local integration tests for rag_chatbot.chatbot and CLI ask."""

from __future__ import annotations

from pathlib import Path

import pytest
from slimstack import InMemoryVectorStore, VectorRecord

from rag_chatbot.chatbot import INSUFFICIENT_CONTEXT_MESSAGE, RAGChatbot
from rag_chatbot.cli import main as cli_main
from rag_chatbot.config import Settings
from rag_chatbot.generation import AnswerGenerator, GenerationError
from rag_chatbot.ingestion import ingest_documents
from rag_chatbot.retrieval import RetrievalService
from tests.conftest import FakeEmbedder
from tests.test_generation import FakeModel


@pytest.mark.asyncio
async def test_chatbot_ask_with_results_and_empty_results(sample_settings: Settings) -> None:
    embedder = FakeEmbedder()
    store = InMemoryVectorStore()
    await store.add(
        [
            VectorRecord(
                id="chunk-1",
                vector=await embedder.embed_query("SlimStack architecture"),
                text="SlimStack uses async-first primitives.",
                metadata={"file_name": "arch.md", "chunk_index": 0},
            )
        ]
    )

    retrieval = RetrievalService(sample_settings, embedder=embedder, vectorstore=store)
    generator = AnswerGenerator(
        sample_settings,
        model=FakeModel("SlimStack uses async-first primitives [1]."),  # type: ignore[arg-type]
    )

    async with RAGChatbot(
        sample_settings,
        retrieval_service=retrieval,
        generator=generator,
    ) as bot:
        res = await bot.ask("What does SlimStack use?")

    assert res.has_sufficient_context is True
    assert "async-first" in res.answer
    assert len(res.sources) == 1
    assert res.sources[0].format_label() == "arch.md"

    # Empty retrieval case (high threshold filters everything out)
    strict_settings = sample_settings.model_copy(update={"score_threshold": 1.5})
    strict_retrieval = RetrievalService(strict_settings, embedder=embedder, vectorstore=store)
    async with RAGChatbot(
        strict_settings,
        retrieval_service=strict_retrieval,
        generator=generator,
    ) as strict_bot:
        empty_res = await strict_bot.ask("Anything?")

    assert empty_res.has_sufficient_context is False
    assert empty_res.answer == INSUFFICIENT_CONTEXT_MESSAGE
    assert empty_res.sources == []


@pytest.mark.asyncio
async def test_chatbot_propagates_generation_error(sample_settings: Settings) -> None:
    embedder = FakeEmbedder()
    store = InMemoryVectorStore()
    await store.add(
        [
            VectorRecord(
                id="chunk-1",
                vector=await embedder.embed_query("q"),
                text="Some context.",
                metadata={"file_name": "doc.txt"},
            )
        ]
    )

    retrieval = RetrievalService(sample_settings, embedder=embedder, vectorstore=store)
    failing_gen = AnswerGenerator(sample_settings, model=FakeModel(fail=True))  # type: ignore[arg-type]
    bot = RAGChatbot(sample_settings, retrieval_service=retrieval, generator=failing_gen)

    with pytest.raises(GenerationError):
        await bot.ask("What is this?")


@pytest.mark.asyncio
async def test_local_chroma_end_to_end_smoke(sample_settings: Settings) -> None:
    (sample_settings.documents_dir / "notes.md").write_text(
        "# RAG\n\nChroma stores persistent embeddings on disk.",
        encoding="utf-8",
    )
    embedder = FakeEmbedder()
    await ingest_documents(sample_settings, embedder=embedder)

    retrieval = RetrievalService(sample_settings, embedder=embedder)
    generator = AnswerGenerator(
        sample_settings,
        model=FakeModel("Chroma stores persistent embeddings on disk [1]."),  # type: ignore[arg-type]
    )
    async with RAGChatbot(
        sample_settings,
        retrieval_service=retrieval,
        generator=generator,
    ) as bot:
        res = await bot.ask("Where does Chroma store embeddings?")

    assert res.has_sufficient_context is True
    assert res.sources[0].format_label() == "notes.md"


def test_cli_ask_missing_storage_and_empty_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    missing_env = tmp_path / "missing.env"

    assert cli_main(["ask", "   "]) == 1
    assert "Question must not be empty" in capsys.readouterr().err

    code = cli_main(
        [
            "ask",
            "What is SlimStack?",
            "--env-file",
            str(missing_env),
            "--storage-dir",
            str(tmp_path / "missing-storage"),
        ]
    )
    assert code == 1
    assert "Vector storage directory not found" in capsys.readouterr().err
