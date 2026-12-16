"""Unit and local Chroma integration tests for rag_chatbot.ingestion and cli."""

from __future__ import annotations

from pathlib import Path

import pytest
from slimstack import InMemoryVectorStore
from slimstack.vectorstores import ChromaVectorStore

from rag_chatbot.cli import main as cli_main
from rag_chatbot.config import Settings
from rag_chatbot.ingestion import discover_documents, ingest_documents
from tests.conftest import FakeEmbedder, make_minimal_pdf


def test_discover_documents_filters_and_sorts(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text(
        "<!-- slimstack-examples:folder-readme -->\n# Folder Guide\n",
        encoding="utf-8",
    )
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "a.md").write_text("# a", encoding="utf-8")
    (tmp_path / "c.pdf").write_bytes(make_minimal_pdf())
    (tmp_path / "ignore.png").write_bytes(b"png")
    (tmp_path / "subdir").mkdir()
    (tmp_path / "subdir" / "nested.txt").write_text("nested", encoding="utf-8")
    (tmp_path / "subdir" / "README.md").write_text("# Real project doc", encoding="utf-8")

    found = discover_documents(tmp_path)

    assert [p.relative_to(tmp_path).as_posix() for p in found] == [
        "a.md",
        "b.txt",
        "c.pdf",
        "subdir/README.md",
        "subdir/nested.txt",
    ]


def test_discover_documents_empty_and_missing(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert discover_documents(empty_dir) == []

    with pytest.raises(FileNotFoundError):
        discover_documents(tmp_path / "does-not-exist")


@pytest.mark.asyncio
async def test_ingest_documents_success_and_metadata(sample_settings: Settings) -> None:
    docs_dir = sample_settings.documents_dir
    (docs_dir / "notes.txt").write_text("Plain text content for SlimStack.", encoding="utf-8")
    (docs_dir / "guide.md").write_text("# Title\n\nMarkdown body text.", encoding="utf-8")
    (docs_dir / "paper.pdf").write_bytes(make_minimal_pdf("PDF content inside SlimStack"))

    embedder = FakeEmbedder()
    store = InMemoryVectorStore()

    result = await ingest_documents(sample_settings, embedder=embedder, vectorstore=store)

    assert len(result.files_discovered) == 3
    assert len(result.files_processed) == 3
    assert result.files_failed == []
    assert result.documents_loaded == 3
    assert result.chunks_generated >= 3
    assert result.chunks_indexed == result.chunks_generated
    assert result.errors == {}

    hits = await store.search(await embedder.embed_query("Title"), k=10)
    sources = {hit.record.metadata.get("file_name") for hit in hits}
    assert sources == {"notes.txt", "guide.md", "paper.pdf"}

    md_hits = [h for h in hits if h.record.metadata.get("file_name") == "guide.md"]
    assert md_hits[0].record.metadata.get("h1") == "Title"

    pdf_hits = [h for h in hits if h.record.metadata.get("file_name") == "paper.pdf"]
    assert pdf_hits[0].record.metadata.get("page_number") == 1


@pytest.mark.asyncio
async def test_ingest_documents_filters_empty_and_handles_partial_failure(
    sample_settings: Settings,
) -> None:
    docs_dir = sample_settings.documents_dir
    (docs_dir / "valid.txt").write_text("Valid document content.", encoding="utf-8")
    (docs_dir / "blank.txt").write_text("   \n\t  ", encoding="utf-8")
    (docs_dir / "corrupt.pdf").write_bytes(b"not a valid pdf")

    embedder = FakeEmbedder()
    store = InMemoryVectorStore()

    result = await ingest_documents(sample_settings, embedder=embedder, vectorstore=store)

    assert [p.name for p in result.files_processed] == ["blank.txt", "valid.txt"]
    assert [p.name for p in result.files_failed] == ["corrupt.pdf"]
    assert docs_dir / "corrupt.pdf" in result.errors
    assert result.chunks_generated == 1
    assert result.chunks_indexed == 1


@pytest.mark.asyncio
async def test_ingest_documents_empty_directory(sample_settings: Settings) -> None:
    embedder = FakeEmbedder()
    store = InMemoryVectorStore()

    result = await ingest_documents(sample_settings, embedder=embedder, vectorstore=store)

    assert result.files_discovered == []
    assert result.chunks_indexed == 0
    assert embedder.calls == []


@pytest.mark.asyncio
async def test_chroma_persistence_and_duplicate_protection(sample_settings: Settings) -> None:
    docs_dir = sample_settings.documents_dir
    (docs_dir / "doc.md").write_text("# Heading\n\nPersistent Chroma content.", encoding="utf-8")

    embedder = FakeEmbedder()
    store1 = ChromaVectorStore(
        collection_name=sample_settings.chroma_collection,
        path=sample_settings.storage_dir,
    )

    first = await ingest_documents(sample_settings, embedder=embedder, vectorstore=store1)
    assert first.chunks_indexed == 1

    # Re-ingesting unchanged files should upsert identical deterministic IDs, not duplicate.
    second = await ingest_documents(sample_settings, embedder=embedder, vectorstore=store1)
    assert second.chunks_indexed == 1

    # Re-open from disk to verify persistence across restarts.
    store2 = ChromaVectorStore(
        collection_name=sample_settings.chroma_collection,
        path=sample_settings.storage_dir,
    )
    hits = await store2.search(await embedder.embed_query("Persistent"), k=10)
    assert len(hits) == 1
    assert hits[0].record.metadata["file_name"] == "doc.md"
    assert hits[0].record.metadata["h1"] == "Heading"


def test_cli_ingest_empty_dir_and_missing_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    missing_env = tmp_path / "missing.env"
    code = cli_main(["ingest", "--env-file", str(missing_env)])
    assert code == 1
    assert "OPENAI_API_KEY is required" in capsys.readouterr().err

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    code = cli_main(
        [
            "ingest",
            "--env-file",
            str(missing_env),
            "--documents-dir",
            str(docs_dir),
            "--storage-dir",
            str(tmp_path / "storage"),
        ]
    )
    assert code == 0
    assert "No supported documents found" in capsys.readouterr().out
