"""Retrieval service wrapping SlimStack Retrieval, OpenAIEmbeddings, and ChromaVectorStore."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import chromadb
from pydantic import BaseModel, ConfigDict, Field
from slimstack import (
    Embedder,
    EmbeddingError,
    OpenAIEmbeddings,
    Retrieval,
    RetrievedChunk,
    VectorStore,
    VectorStoreError,
)
from slimstack.vectorstores import ChromaVectorStore

from rag_chatbot.config import Settings

logger = logging.getLogger(__name__)


class RetrievalServiceError(Exception):
    """Base error for retrieval service failures."""


class StorageNotFoundError(RetrievalServiceError):
    """Raised when the configured persistent storage directory does not exist."""


class CollectionNotFoundError(RetrievalServiceError):
    """Raised when the expected Chroma collection does not exist."""


class EmptyCollectionError(RetrievalServiceError):
    """Raised when the Chroma collection exists but contains no indexed records."""


class SourceReference(BaseModel):
    """Structured source attribution derived from RetrievedChunk metadata."""

    model_config = ConfigDict(frozen=True)

    file_name: str | None = None
    source: str | None = None
    page_number: int | None = None
    chunk_index: int | None = None
    score: float

    def format_label(self) -> str:
        """Format a human-readable citation using only metadata actually present."""
        name = self.file_name or self.source or "unknown"
        if self.page_number is not None:
            return f"{name} (page {self.page_number})"
        return name


class RetrievalResult(BaseModel):
    """Typed result returned by RetrievalService.search()."""

    model_config = ConfigDict(frozen=True)

    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    sources: list[SourceReference] = Field(default_factory=list)


def extract_sources(chunks: Sequence[RetrievedChunk]) -> list[SourceReference]:
    """Extract deduplicated SourceReference entries from retrieved chunks."""
    seen: set[tuple[str | None, str | None, int | None]] = set()
    sources: list[SourceReference] = []

    for chunk in chunks:
        meta = chunk.metadata
        raw_file = meta.get("file_name")
        raw_source = meta.get("source")
        raw_page = meta.get("page_number")
        raw_idx = meta.get("chunk_index")

        file_name = str(raw_file) if isinstance(raw_file, str) and raw_file.strip() else None
        source = str(raw_source) if isinstance(raw_source, str) and raw_source.strip() else None
        page_number = (
            raw_page
            if isinstance(raw_page, int) and not isinstance(raw_page, bool)
            else None
        )
        chunk_index = (
            raw_idx
            if isinstance(raw_idx, int) and not isinstance(raw_idx, bool)
            else None
        )

        dedup_key = (file_name, source, page_number)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        sources.append(
            SourceReference(
                file_name=file_name,
                source=source,
                page_number=page_number,
                chunk_index=chunk_index,
                score=chunk.score,
            )
        )
    return sources


def _open_existing_chroma_store(settings: Settings) -> tuple[ChromaVectorStore, int]:
    """Open an existing persistent Chroma collection without creating a new empty one."""
    if not settings.storage_dir.exists() or not settings.storage_dir.is_dir():
        raise StorageNotFoundError(
            f"Vector storage directory not found: {settings.storage_dir}. Run 'ingest' first."
        )
    if not (settings.storage_dir / "chroma.sqlite3").is_file():
        raise StorageNotFoundError(
            f"No initialized Chroma database found in {settings.storage_dir}. Run 'ingest' first."
        )

    try:
        client = chromadb.PersistentClient(path=str(settings.storage_dir))
    except Exception as exc:
        raise RetrievalServiceError(f"Failed to open Chroma storage at {settings.storage_dir}: {exc}") from exc

    try:
        collection = client.get_collection(name=settings.chroma_collection)
    except Exception as exc:
        raise CollectionNotFoundError(
            f"Chroma collection {settings.chroma_collection!r} does not exist in {settings.storage_dir}. "
            "Run 'ingest' first."
        ) from exc

    count = collection.count()
    if count == 0:
        raise EmptyCollectionError(
            f"Chroma collection {settings.chroma_collection!r} is empty. Run 'ingest' with documents first."
        )

    col_meta: dict[str, Any] = collection.metadata or {}
    stored_embed_model = col_meta.get("embedding_model")
    if stored_embed_model and stored_embed_model != settings.embedding_model:
        raise RetrievalServiceError(
            f"Embedding model mismatch: collection was indexed with {stored_embed_model!r}, "
            f"but current configuration uses {settings.embedding_model!r}."
        )

    return (
        ChromaVectorStore(
            collection_name=settings.chroma_collection,
            client=client,
        ),
        count,
    )


class RetrievalService:
    """Async retrieval service backed by SlimStack Retrieval."""

    def __init__(
        self,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        vectorstore: VectorStore | None = None,
    ) -> None:
        self._settings = settings
        # Open/validate existing Chroma storage before constructing an owned HTTP embedder client.
        if vectorstore is not None:
            self._vectorstore: VectorStore = vectorstore
            self._indexed_count: int | None = None
        else:
            store, count = _open_existing_chroma_store(settings)
            self._vectorstore = store
            self._indexed_count = count

        self._owns_embedder = embedder is None
        self._embedder: Embedder = embedder or OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
            base_url=settings.base_url,
            batch_size=settings.embedding_batch_size,
        )
        self._retrieval = Retrieval(embedder=self._embedder, vectorstore=self._vectorstore)

    @property
    def indexed_count(self) -> int | None:
        """Number of indexed chunks in the opened collection, if known."""
        return self._indexed_count

    async def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> RetrievalResult:
        """Embed query and retrieve matching chunks with source metadata."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Question must be a non-empty string.")

        k = top_k if top_k is not None else self._settings.top_k
        threshold = score_threshold if score_threshold is not None else self._settings.score_threshold

        try:
            chunks = await self._retrieval.search(
                query,
                k=k,
                score_threshold=threshold,
            )
        except (EmbeddingError, VectorStoreError, ValueError) as exc:
            raise RetrievalServiceError(f"Retrieval failed: {exc}") from exc

        return RetrievalResult(
            query=query,
            chunks=chunks,
            sources=extract_sources(chunks),
        )

    async def aclose(self) -> None:
        """Close owned async resources."""
        if self._owns_embedder and hasattr(self._embedder, "aclose"):
            await self._embedder.aclose()
        if hasattr(self._vectorstore, "aclose"):
            await self._vectorstore.aclose()

    async def __aenter__(self) -> RetrievalService:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.aclose()
