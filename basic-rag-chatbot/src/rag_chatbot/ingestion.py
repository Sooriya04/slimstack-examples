"""Document discovery, loading, chunking, embedding, and Chroma persistence."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from slimstack import (
    Chunk,
    Document,
    Embedder,
    EmbeddingError,
    MarkdownChunker,
    MarkdownLoader,
    OpenAIEmbeddings,
    PDFLoader,
    RecursiveTextChunker,
    Retrieval,
    TextLoader,
    VectorStore,
    VectorStoreError,
)
from slimstack.vectorstores import ChromaVectorStore

from rag_chatbot.config import Settings

logger = logging.getLogger(__name__)


class IngestionError(Exception):
    """Raised when the ingestion pipeline fails at a fatal stage."""


class IngestionResult(BaseModel):
    """Structured summary of an ingestion run."""

    model_config = ConfigDict(frozen=True)

    files_discovered: list[Path] = Field(default_factory=list)
    files_processed: list[Path] = Field(default_factory=list)
    files_failed: list[Path] = Field(default_factory=list)
    documents_loaded: int = 0
    chunks_generated: int = 0
    chunks_indexed: int = 0
    errors: dict[Path, str] = Field(default_factory=dict)


_FOLDER_README_MARKER = "<!-- slimstack-examples:folder-readme -->"


def _is_folder_readme(path: Path, documents_dir: Path) -> bool:
    """Return True only for the repository's own documents/README.md guide."""
    if path != documents_dir / "README.md":
        return False
    try:
        with path.open("r", encoding="utf-8") as handle:
            return handle.readline().strip() == _FOLDER_README_MARKER
    except OSError:
        return False


def discover_documents(
    documents_dir: Path,
    supported_extensions: Sequence[str] = (".pdf", ".txt", ".md"),
) -> list[Path]:
    """Scan documents_dir and return sorted paths matching supported_extensions."""
    if not documents_dir.exists():
        raise FileNotFoundError(f"Documents directory does not exist: {documents_dir}")
    if not documents_dir.is_dir():
        raise NotADirectoryError(f"Documents path is not a directory: {documents_dir}")

    allowed = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in supported_extensions}
    discovered = [
        path
        for path in documents_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in allowed
        and not _is_folder_readme(path, documents_dir)
    ]
    return sorted(discovered, key=lambda p: p.as_posix())


def _load_file(path: Path) -> list[Document]:
    """Load a single file using the appropriate SlimStack loader."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return PDFLoader().load(path)
    if ext in {".md", ".markdown"}:
        return MarkdownLoader().load(path)
    if ext == ".txt":
        return TextLoader().load(path)
    raise ValueError(f"Unsupported file extension: {ext}")


def _chunk_documents(
    path: Path,
    documents: list[Document],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Chunk loaded documents using MarkdownChunker or RecursiveTextChunker."""
    ext = path.suffix.lower()
    if ext in {".md", ".markdown"}:
        chunker = MarkdownChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    else:
        chunker = RecursiveTextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return chunker.chunk(documents)


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Coerce metadata values to Chroma-compatible primitive types."""
    sanitized: dict[str, str | int | float | bool] = {}
    for key, val in metadata.items():
        if isinstance(val, (str, int, float, bool)):
            sanitized[key] = val
        elif val is not None:
            sanitized[key] = str(val)
    return sanitized


def _deterministic_chunk_id(chunk: Chunk) -> str:
    """Derive a stable UUIDv5 ID so Chroma upsert avoids duplicate records on re-ingest."""
    meta = chunk.metadata
    source = str(meta.get("source", chunk.doc_id))
    page = str(meta.get("page", ""))
    chunk_index = str(meta.get("chunk_index", ""))
    start_char = str(meta.get("start_char", ""))
    end_char = str(meta.get("end_char", ""))
    key = f"{source}|{page}|{chunk_index}|{start_char}|{end_char}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def _prepare_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """Filter empty chunks, sanitize metadata, and assign deterministic IDs."""
    prepared: list[Chunk] = []
    for chunk in chunks:
        if not chunk.content.strip():
            continue
        prepared.append(
            chunk.model_copy(
                update={
                    "id": _deterministic_chunk_id(chunk),
                    "metadata": _sanitize_metadata(chunk.metadata),
                }
            )
        )
    return prepared


async def ingest_documents(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    vectorstore: VectorStore | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> IngestionResult:
    """Discover, load, chunk, embed, and persist documents into Chroma."""
    emit = on_progress or (lambda _msg: None)

    emit("Discovering documents...")
    discovered = discover_documents(settings.documents_dir, settings.supported_extensions)
    if not discovered:
        return IngestionResult(files_discovered=[])

    emit(f"Found {len(discovered)} document(s).")

    files_processed: list[Path] = []
    files_failed: list[Path] = []
    errors: dict[Path, str] = {}
    documents_loaded = 0
    all_chunks: list[Chunk] = []

    emit("Loading:")
    for path in discovered:
        emit(f"  {path.name}")
        try:
            docs = _load_file(path)
            documents_loaded += len(docs)
            raw_chunks = _chunk_documents(
                path,
                docs,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            prepared = _prepare_chunks(raw_chunks)
            all_chunks.extend(prepared)
            files_processed.append(path)
        except Exception as exc:
            logger.warning("Failed to process %s: %s", path, exc)
            files_failed.append(path)
            errors[path] = str(exc)

    chunks_generated = len(all_chunks)
    if not all_chunks:
        return IngestionResult(
            files_discovered=discovered,
            files_processed=files_processed,
            files_failed=files_failed,
            documents_loaded=documents_loaded,
            chunks_generated=0,
            chunks_indexed=0,
            errors=errors,
        )

    emit("Chunking documents...")
    emit(f"Generated {chunks_generated} chunks.")

    owns_embedder = embedder is None
    active_embedder = embedder or OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        base_url=settings.base_url,
        batch_size=settings.embedding_batch_size,
    )

    try:
        settings.storage_dir.mkdir(parents=True, exist_ok=True)
        active_store = vectorstore or ChromaVectorStore(
            collection_name=settings.chroma_collection,
            path=settings.storage_dir,
            collection_metadata={"embedding_model": settings.embedding_model},
        )
        retrieval = Retrieval(embedder=active_embedder, vectorstore=active_store)

        emit("Generating embeddings...")
        emit("Indexing in Chroma...")
        indexed_ids = await retrieval.ingest(all_chunks)
    except (EmbeddingError, VectorStoreError, ValueError, OSError) as exc:
        raise IngestionError(f"Failed to embed or index chunks: {exc}") from exc
    finally:
        if owns_embedder and hasattr(active_embedder, "aclose"):
            await active_embedder.aclose()

    return IngestionResult(
        files_discovered=discovered,
        files_processed=files_processed,
        files_failed=files_failed,
        documents_loaded=documents_loaded,
        chunks_generated=chunks_generated,
        chunks_indexed=len(indexed_ids),
        errors=errors,
    )
