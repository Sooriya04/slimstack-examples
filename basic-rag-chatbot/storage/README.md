# `storage/` — Persistent Chroma Vector Database

Runtime directory where `ChromaVectorStore(collection_name=..., path=...)` persists vector embeddings, chunk text, and metadata across restarts.

## What Gets Stored Here

When you run `ingest`, Chroma creates:
- `chroma.sqlite3` — Collection metadata (including `embedding_model`), chunk text, and primitive metadata (`str`, `int`, `float`, `bool`).
- `<collection-uuid>/` — HNSW vector index files.

## Usage Syntax

Point queries or chat at a custom storage directory:

```bash
PYTHONPATH=src uv run --project .. python -m rag_chatbot.cli ask "Your question?" --storage-dir ./storage
PYTHONPATH=src uv run --project .. python -m rag_chatbot.cli chat --storage-dir ./storage
```

Or configure via `.env`:

```env
CHROMA_PATH=./storage
CHROMA_COLLECTION=rag_documents
```

## Notes for Humans & Agents

- **Do not pre-create `chroma.sqlite3`:** `RetrievalService` checks `(storage_dir / "chroma.sqlite3").is_file()` before opening Chroma so `ask`/`chat` fail cleanly with `StorageNotFoundError` instead of creating an empty database.
- **Embedding model lock:** Ingestion stores `embedding_model` in Chroma's `collection_metadata`. If you switch `SLIMSTACK_EMBED_MODEL`, delete `storage/*` (keeping `.gitkeep` and `README.md`) or use a new `CHROMA_PATH` / `CHROMA_COLLECTION` and re-ingest.
- **Git ignore behavior:** `storage/*` is ignored except `.gitkeep` and this `README.md`.
