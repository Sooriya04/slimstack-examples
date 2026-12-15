# Basic RAG Chatbot

A terminal-based Retrieval-Augmented Generation (RAG) chatbot built with [SlimStack](https://github.com/Sooriya04/slimstack).

**Current Status:** Phase 2 complete (Document Ingestion Pipeline). Question answering and interactive chat will be added in Phases 3 and 4.

---

## 1. Overview

This example demonstrates how to build a local, persistent document ingestion pipeline using SlimStack's loaders, chunkers, OpenAI-compatible embeddings, and Chroma vector store.

## 2. Requirements

- Python `>=3.10`
- `uv` (recommended) or `pip`
- An OpenAI-compatible API key and `/v1/embeddings` endpoint (OpenAI, Ollama, OpenRouter, vLLM, etc.)

## 3. Installation

From the `slimstack-examples` workspace root:

```bash
uv sync
```

Or install `basic-rag-chatbot` directly in editable mode:

```bash
cd basic-rag-chatbot
uv pip install -e .
```

## 4. Environment Configuration

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

| Variable | Default | Description |
| --- | --- | --- |
| `OPENAI_API_KEY` | *(required)* | API key for the OpenAI-compatible embeddings endpoint |
| `SLIMSTACK_BASE_URL` | `https://api.openai.com/v1` | Base URL for the API |
| `SLIMSTACK_EMBED_MODEL` | `text-embedding-3-small` | Embedding model name |
| `SLIMSTACK_EMBED_BATCH_SIZE` | `64` | Number of chunks per embedding batch request |
| `CHROMA_COLLECTION` | `rag_documents` | Chroma collection name |
| `CHROMA_PATH` | `./storage` | Local directory for persistent Chroma storage |
| `DOCUMENTS_DIR` | `./documents` | Directory scanned for source documents |
| `CHUNK_SIZE` | `800` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `120` | Overlap characters between adjacent chunks |

## 5. Supported Document Formats

- `.pdf` — loaded per page via SlimStack `PDFLoader` (`slimstack[pdf]`)
- `.txt` — loaded via SlimStack `TextLoader`
- `.md` — loaded via SlimStack `MarkdownLoader`

Unsupported file extensions are ignored during discovery.

## 6. Document Directory Usage

Place `.pdf`, `.txt`, or `.md` files (including nested subdirectories) inside `./documents/` (or point `DOCUMENTS_DIR` / `--documents-dir` to another folder).

## 7. Ingestion Architecture

1. **Discovery:** `discover_documents()` scans `DOCUMENTS_DIR` recursively and sorts matching files deterministically.
2. **Loading:** Dispatches `.pdf` -> `PDFLoader`, `.md` -> `MarkdownLoader`, `.txt` -> `TextLoader`. Individual file errors are recorded without aborting valid files.
3. **Chunking:** Uses `MarkdownChunker` for Markdown (preserving `h1`/`h2`/`h3` metadata) and `RecursiveTextChunker` for PDF/TXT. Empty/whitespace-only chunks are filtered out.
4. **Embedding & Persistence:** Uses `OpenAIEmbeddings` + `ChromaVectorStore(collection_name=..., path=...)` via SlimStack `Retrieval.ingest()`. Deterministic UUIDv5 chunk IDs prevent duplicate records when re-ingesting unchanged files.

## 8. How to Run Ingestion

From `basic-rag-chatbot/` (with `OPENAI_API_KEY` set or in `.env`):

```bash
PYTHONPATH=src uv run python -m rag_chatbot.cli ingest
```

Optional overrides:

```bash
PYTHONPATH=src uv run python -m rag_chatbot.cli ingest --documents-dir ./documents --storage-dir ./storage
```

## 9. Storage Behavior

- Vectors, document text, and primitive metadata are persisted automatically to `CHROMA_PATH` (`./storage` by default) via `ChromaVectorStore`.
- Re-ingesting unchanged files updates existing records in place via deterministic chunk IDs.
- **Known limitation:** If a previously ingested file is shortened or deleted, stale trailing chunk IDs are not automatically pruned because SlimStack's `VectorStore.delete(ids)` accepts record IDs rather than metadata filters.

## 10. Troubleshooting

- **`OPENAI_API_KEY is required`:** Ensure `OPENAI_API_KEY` is exported or present in `.env`.
- **`Documents directory does not exist`:** Create `./documents` or pass `--documents-dir <path>`.
- **Empty PDF pages:** Scanned image-only PDFs produce empty text; blank chunks are skipped automatically.

## 11. Current Implementation Status

- Phase 1: Repository Audit & Architecture Planning — Complete
- Phase 2: Document Ingestion Pipeline — Complete
- Phase 3: Retrieval, Generation & Conversation Memory — Pending
- Phase 4: Interactive Chat CLI — Pending
- Phase 5: End-to-End Tests & CI — Pending

## 12. What Comes in Phase 3

Phase 3 will add semantic retrieval (`Retrieval.search()`), grounded LLM responses with source citations (`Model.astream()`), and bounded conversation history (`ConversationBufferWindowMemory`).
