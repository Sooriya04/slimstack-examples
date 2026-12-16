# Basic RAG Chatbot

A terminal-based Retrieval-Augmented Generation (RAG) chatbot built with [SlimStack](https://github.com/Sooriya04/slimstack).

**Current Status:** Phase 5 complete (End-to-End Testing, Audit & Production Readiness).

---

## 1. Overview

This example demonstrates how to build a local, persistent document ingestion pipeline using SlimStack's loaders, chunkers, OpenAI-compatible embeddings, and Chroma vector store.

## 2. Requirements

- Python `>=3.10`
- `uv` (recommended) or `pip`
- An OpenAI-compatible API key and `/v1/embeddings` endpoint (OpenAI, Ollama, OpenRouter, vLLM, etc.)

## 3. Installation

From the `slimstack-examples` workspace root (recommended — links local `../slimstack` in editable mode):

```bash
uv sync
```

Or in an isolated virtual environment (note: `slimstack>=0.1.0` must be installed from the local `slimstack` checkout until `0.1.0` is published on PyPI):

```bash
cd basic-rag-chatbot
uv venv
uv pip install -e ../../slimstack[chroma,pdf] -e .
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
| `SLIMSTACK_CHAT_MODEL` | `gpt-4o-mini` | Chat completion model name |
| `TEMPERATURE` | `0.1` | Sampling temperature for answer generation |
| `STREAM` | `false` | Reserved setting (`AnswerGenerator.generate_stream()` supports streaming; CLI uses non-streaming `ask()`) |
| `TOP_K` | `5` | Maximum number of chunks retrieved per question |
| `SCORE_THRESHOLD` | *(unset)* | Optional minimum similarity score filter |
| `MAX_CONTEXT_CHARS` | `6000` | Maximum character budget for retrieved context |
| `MEMORY_WINDOW` | `5` | Number of recent user-assistant turns retained in session memory |
| `SHOW_SOURCES` | `true` | Automatically print supporting sources after answers |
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
PYTHONPATH=src uv run --project .. python -m rag_chatbot.cli ingest
```

Optional overrides:

```bash
PYTHONPATH=src uv run --project .. python -m rag_chatbot.cli ingest --documents-dir ./documents --storage-dir ./storage
```

## 9. Retrieval & Question-Answering Architecture

1. **Retrieval (`retrieval.py`):** `RetrievalService` opens the existing persistent Chroma collection (failing explicitly if storage is missing, the collection is empty, or `SLIMSTACK_EMBED_MODEL` mismatches the collection metadata) and queries via SlimStack `Retrieval.search()`.
2. **Context Construction (`generation.py`):** `build_context()` deduplicates retrieved chunks, wraps each chunk in `<document_chunk>` delimiters (treating document text as untrusted data), and enforces `MAX_CONTEXT_CHARS` without truncating the user question.
3. **Answer Generation (`generation.py`):** `AnswerGenerator` sends a strict grounding system prompt + user prompt to SlimStack `Model.agenerate()` (or `Model.astream()`), instructing the model to rely only on retrieved context and report insufficient evidence when applicable.
4. **Source Attribution (`retrieval.py` & `chatbot.py`):** `RAGChatbot.ask()` returns a structured `ChatbotAnswer` with `sources: list[SourceReference]` containing only metadata actually present (`file_name`, `source`, `page_number`, `chunk_index`, `score`).

## 10. How to Ask Questions (CLI)

After ingesting documents, ask a single question:

```bash
PYTHONPATH=src uv run --project .. python -m rag_chatbot.cli ask "What is this research paper about?"
```

Optional overrides: `--storage-dir ./storage`, `--top-k 5`, `--env-file .env`.

If no chunks pass `TOP_K` / `SCORE_THRESHOLD`, the chatbot returns an insufficient-context message with no fabricated sources.

## 11. Interactive Chat & Conversation Memory

1. **Memory (`conversation.py`):** `ConversationManager` wraps SlimStack's `ConversationBufferWindowMemory(k=memory_window * 2)` so history is bounded in-session without a separate database. Failed or incomplete exchanges are never saved.
2. **Follow-up Handling (`chatbot.py` & `generation.py`):** Short or anaphoric follow-up questions (e.g., *"What are its limitations?"*) are enriched with the prior user turn for vector search without extra LLM calls, while bounded conversation history is passed to `Model.agenerate()` alongside the freshly retrieved `<document_chunk>` context.
3. **Interactive CLI (`cli.py`):** Start a session with:

```bash
PYTHONPATH=src uv run --project .. python -m rag_chatbot.cli chat
```

Available in-session commands:
- `/help` — Show available commands
- `/sources` — Show sources from the previous answer
- `/clear` — Clear conversation history
- `/exit` — Exit the chatbot (also handles Ctrl+C and EOF gracefully)

## 12. Storage Behavior

- Vectors, document text, and primitive metadata are persisted automatically to `CHROMA_PATH` (`./storage` by default) via `ChromaVectorStore`.
- Re-ingesting unchanged files updates existing records in place via deterministic chunk IDs.
- **Known limitation:** If a previously ingested file is shortened or deleted, stale trailing chunk IDs are not automatically pruned because SlimStack's `VectorStore.delete(ids)` accepts record IDs rather than metadata filters.

## 13. Troubleshooting

- **`OPENAI_API_KEY is required`:** Ensure `OPENAI_API_KEY` is exported or present in `.env`.
- **`Documents directory does not exist`:** Create `./documents` or pass `--documents-dir <path>`.
- **`Vector storage directory not found` / `Collection ... does not exist`:** Run `ingest` before running `ask`.
- **`Embedding model mismatch`:** Re-ingest into a fresh collection/storage directory if you change `SLIMSTACK_EMBED_MODEL`.
- **Empty PDF pages:** Scanned image-only PDFs produce empty text; blank chunks are skipped automatically.

## 14. Current Implementation Status

- Phase 1: Repository Audit & Architecture Planning — Complete
- Phase 2: Document Ingestion Pipeline — Complete
- Phase 3: Retrieval, Grounded Generation & Single-Question CLI — Complete
- Phase 4: Conversation Memory & Interactive Chat CLI — Complete
- Phase 5: End-to-End Tests & Production Readiness Audit — Complete

## 15. Known Limitations

- `slimstack>=0.1.0` is not yet published on PyPI (`0.0.1` is on PyPI), so isolated installs require `../slimstack[chroma,pdf]`.
- Conversation history is session-scoped in memory and does not persist across CLI restarts.
- Shortened or deleted source files leave stale trailing chunk IDs in Chroma until the collection directory is cleared and re-ingested.
- `chromadb` emits a Python 3.14 `DeprecationWarning` for `asyncio.iscoroutinefunction` inside its telemetry module.
