"""Unit and Chroma integration tests for rag_chatbot.retrieval."""

from __future__ import annotations

from pathlib import Path

import chromadb
import pytest
from slimstack import EmbeddingError, InMemoryVectorStore, VectorRecord

from rag_chatbot.config import Settings
from rag_chatbot.ingestion import ingest_documents
from rag_chatbot.retrieval import (
    CollectionNotFoundError,
    EmptyCollectionError,
    RetrievalService,
    RetrievalServiceError,
    StorageNotFoundError,
)
from tests.conftest import FakeEmbedder


class FailingEmbedder(FakeEmbedder):
    async def embed_query(self, text: str) -> list[float]:
        raise EmbeddingError("Simulated embedding failure", status_code=503)


@pytest.mark.asyncio
async def test_retrieval_existing_chroma_collection_and_metadata(
    sample_settings: Settings,
) -> None:
    docs_dir = sample_settings.documents_dir
    (docs_dir / "guide.md").write_text("# Setup\n\nInstall SlimStack via uv.", encoding="utf-8")

    embedder = FakeEmbedder()
    await ingest_documents(sample_settings, embedder=embedder)

    async with RetrievalService(sample_settings, embedder=embedder) as service:
        result = await service.search("How to install SlimStack?")

    assert result.query == "How to install SlimStack?"
    assert len(result.chunks) == 1
    assert result.chunks[0].metadata["file_name"] == "guide.md"
    assert len(result.sources) == 1
    assert result.sources[0].format_label() == "guide.md"


@pytest.mark.asyncio
async def test_retrieval_missing_storage_and_missing_collection(
    tmp_path: Path,
) -> None:
    missing_storage = Settings(
        openai_api_key="sk-test",
        storage_dir=tmp_path / "does-not-exist",
        documents_dir=tmp_path,
    )
    with pytest.raises(StorageNotFoundError):
        RetrievalService(missing_storage, embedder=FakeEmbedder())

    empty_storage = tmp_path / "storage"
    empty_storage.mkdir()
    chromadb.PersistentClient(path=str(empty_storage))
    missing_col = Settings(
        openai_api_key="sk-test",
        storage_dir=empty_storage,
        documents_dir=tmp_path,
        chroma_collection="missing_col",
    )
    with pytest.raises(CollectionNotFoundError):
        RetrievalService(missing_col, embedder=FakeEmbedder())


@pytest.mark.asyncio
async def test_retrieval_empty_collection_and_embedding_model_mismatch(
    tmp_path: Path,
) -> None:
    storage = tmp_path / "storage"
    client = chromadb.PersistentClient(path=str(storage))
    client.get_or_create_collection(
        name="rag_documents",
        metadata={"embedding_model": "model-a"},
    )

    settings = Settings(
        openai_api_key="sk-test",
        storage_dir=storage,
        documents_dir=tmp_path,
    )
    with pytest.raises(EmptyCollectionError):
        RetrievalService(settings, embedder=FakeEmbedder())

    col = client.get_collection("rag_documents")
    col.add(ids=["1"], embeddings=[[1.0, 0.1, 0.1, 0.5]], documents=["hello"])

    mismatch_settings = Settings(
        openai_api_key="sk-test",
        storage_dir=storage,
        documents_dir=tmp_path,
        embedding_model="model-b",
    )
    with pytest.raises(RetrievalServiceError, match="Embedding model mismatch"):
        RetrievalService(mismatch_settings, embedder=FakeEmbedder())


@pytest.mark.asyncio
async def test_retrieval_score_threshold_empty_and_error(
    sample_settings: Settings,
) -> None:
    store = InMemoryVectorStore()
    embedder = FakeEmbedder()
    await store.add(
        [
            VectorRecord(
                id="c1",
                vector=await embedder.embed_query("alpha"),
                text="Alpha text",
                metadata={"file_name": "a.txt", "chunk_index": 0},
            )
        ]
    )

    service = RetrievalService(sample_settings, embedder=embedder, vectorstore=store)
    res_high = await service.search("alpha", score_threshold=1.1)
    assert res_high.chunks == []
    assert res_high.sources == []

    failing = RetrievalService(sample_settings, embedder=FailingEmbedder(), vectorstore=store)
    with pytest.raises(RetrievalServiceError, match="Retrieval failed"):
        await failing.search("alpha")
