"""Shared test fixtures and fake SlimStack implementations."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from rag_chatbot.config import Settings


class FakeEmbedder:
    """Deterministic local embedder for tests without network calls."""

    def __init__(self, dim: int = 4) -> None:
        self._dim = dim
        self.calls: list[list[str]] = []
        self.query_calls: list[str] = []

    @property
    def dimensions(self) -> int | None:
        return self._dim

    async def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return self._vec(text)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        self.calls.append(batch)
        return [self._vec(t) for t in batch]

    def _vec(self, text: str) -> list[float]:
        # Simple deterministic non-zero vector based on text length and char sum.
        total = float(sum(ord(c) for c in text) % 97 + 1)
        length = float(len(text) or 1)
        return [1.0, length / 100.0, total / 100.0, 0.5][: self._dim]


def make_minimal_pdf(text: str = "Hello SlimStack PDF") -> bytes:
    """Construct a minimal valid single-page PDF containing extractable text."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
            + stream
            + b"\nendstream endobj\n"
        ),
    ]
    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        body.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    body.extend(
        (
            f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(body)


@pytest.fixture
def sample_settings(tmp_path: Path) -> Settings:
    docs_dir = tmp_path / "documents"
    storage_dir = tmp_path / "storage"
    docs_dir.mkdir()
    return Settings(
        openai_api_key="test-key",
        documents_dir=docs_dir,
        storage_dir=storage_dir,
        chunk_size=200,
        chunk_overlap=20,
    )
