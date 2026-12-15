# Basic RAG Chatbot — Architecture & Implementation Plan

## 1. Overview

A minimal, terminal-based RAG chatbot built directly on SlimStack's async primitives (`loaders`, `chunkers`, `OpenAIEmbeddings`, `ChromaVectorStore`, `Retrieval`, `Model`, and `ConversationBufferWindowMemory`).

Design constraints:
- Single-process terminal CLI (no FastAPI, web UI, multi-agent orchestration, reranking, hybrid search, or distributed infrastructure).
- Direct `Retrieval` + `Model` pipeline (no `Agent` loop needed for basic single-step RAG, keeping latency predictable and grounding explicit).
- Persistent local vector storage via `ChromaVectorStore` so indexed documents survive restarts.

---

## 2. Data Flow

```mermaid
flowchart TD
    subgraph Ingestion Pipeline
        A[Files: .pdf, .txt, .md] --> B[Loader Dispatch]
        B -->|PDFLoader / TextLoader / MarkdownLoader| C[list of Document]
        C -->|MarkdownChunker for .md, RecursiveTextChunker for .pdf/.txt| D[list of Chunk]
        D -->|Retrieval.ingest -> OpenAIEmbeddings| E[ChromaVectorStore on disk]
    end

    subgraph Query & Chat Pipeline
        U[User Query] --> M[ConversationBufferWindowMemory]
        U -->|Retrieval.search| E
        E -->|list of RetrievedChunk| P[Prompt Builder with Context & Sources]
        M -->|Recent History| P
        P -->|Model.astream| L[OpenAI-compatible LLM]
        L -->|StreamChunk deltas| O[Terminal Output + Source Citations]
        O -->|Save user & assistant Messages| M
    end
```

---

## 3. Pipelines

### Ingestion Pipeline
1. **File discovery & validation:** Accept a file or directory path; filter for `.pdf`, `.txt`, `.md`, `.markdown` and reject/warn on unsupported extensions.
2. **Loading:**
   - `.pdf` -> `PDFLoader().load(path)` (one `Document` per page, with `page_number` and `file_name` metadata).
   - `.md` / `.markdown` -> `MarkdownLoader().load(path)`.
   - `.txt` -> `TextLoader().load(path)`.
3. **Chunking:**
   - Markdown documents -> `MarkdownChunker(chunk_size, chunk_overlap)` (preserves `h1`/`h2`/`h3` heading metadata).
   - PDF and plain text documents -> `RecursiveTextChunker(chunk_size, chunk_overlap)`.
   - Skip empty/whitespace-only chunks before calling `Retrieval.ingest()` (since `Retrieval.ingest` raises `ValueError` on empty content, e.g., blank PDF pages).
4. **Embedding & persistence:** `await retrieval.ingest(chunks)` embeds via `OpenAIEmbeddings` and upserts into `ChromaVectorStore(collection_name=..., path=...)`.

### Retrieval & Generation Pipeline
1. **Search:** `hits = await retrieval.search(query, k=top_k, score_threshold=min_score)`.
2. **Context assembly:** Format each `RetrievedChunk` with an index `[1]`, source (`file_name`, `page_number` or heading if present), and `hit.content`.
3. **Prompt construction:** Build `list[Message]` containing:
   - `Message(role="system", content=...)` instructing the model to answer using only the retrieved context and cite `[1]`, `[2]`, etc., or say when the context is insufficient.
   - Recent conversation turns from `await memory.get()`.
   - `Message(role="user", content=...)` combining the retrieved context block and the user's question.
4. **Streaming generation:** Stream tokens with `async for chunk in model.astream(messages):` and print `chunk.delta` incrementally, then print deduplicated source citations from `hits`.

### Conversation Flow
1. On each user turn, load recent messages via `await memory.get()` (windowed by `ConversationBufferWindowMemory(k=...)`).
2. Store only the raw user question and final assistant answer (`Message(role="user", content=query)` and `Message(role="assistant", content=answer)`) in memory—not the injected retrieved context—so conversation history stays compact.
3. Support `/clear` in the CLI to call `await memory.clear()`.

---

## 4. Dependency Choices

| Layer | Choice | Justification |
| --- | --- | --- |
| Document Loading | `PDFLoader`, `TextLoader`, `MarkdownLoader` (`slimstack[pdf]`) | Covers PDF, TXT, and Markdown with built-in file validation and metadata. |
| Chunking | `MarkdownChunker`, `RecursiveTextChunker` | Preserves markdown headings for `.md` and splits `.pdf`/`.txt` cleanly with overlap. |
| Embeddings | `OpenAIEmbeddings` | Only SlimStack embedder; supports batching and any `/v1/embeddings` endpoint (OpenAI or Ollama). |
| Vector Store | `ChromaVectorStore` (`slimstack[chroma]`) | Automatic local persistence via `path`, dynamic dimension locking, native metadata filtering. |
| LLM | `Model` with `RetryPolicy` | Async streaming (`astream`), retry/backoff, and OpenAI-compatible endpoint support. |
| Memory | `ConversationBufferWindowMemory` | Bounded turn history with zero extra dependencies or LLM summarization calls. |

---

## 5. Proposed Module Responsibilities

Inside `basic-rag-chatbot/src/rag_chatbot/`:

- `config.py`: Dataclass/Pydantic settings loaded from environment variables (`OPENAI_API_KEY`, `SLIMSTACK_BASE_URL`, `SLIMSTACK_CHAT_MODEL`, `SLIMSTACK_EMBED_MODEL`, `CHROMA_PATH`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `MEMORY_WINDOW`).
- `ingestion.py`: Extension-based loader/chunker routing, empty-content filtering, and `Retrieval.ingest()` wrapper.
- `retrieval.py`: Thin wrapper around `Retrieval.search()` and source/context formatting for prompts and citations.
- `conversation.py`: Thin wrapper around `ConversationBufferWindowMemory` (`add_turn`, `get_history`, `clear`).
- `chatbot.py`: Composes `Model`, `OpenAIEmbeddings`, `ChromaVectorStore`, `Retrieval`, and conversation memory; handles `ask_stream()` and `aclose()` resource cleanup.
- `cli.py`: Interactive terminal loop (`ingest <path>`, `/clear`, `/help`, `exit`/`quit`) and `asyncio.run(...)` entrypoint.

---

## 6. Final Proposed Project Structure

```text
slimstack-examples/
├── README.md
├── pyproject.toml
├── uv.lock
├── .gitignore
├── docs/
│   ├── api-audit.md
│   └── architecture.md
└── basic-rag-chatbot/                  # Created in Phase 2+
    ├── README.md
    ├── pyproject.toml
    ├── .env.example
    ├── .gitignore
    ├── documents/
    │   └── .gitkeep
    ├── storage/
    │   └── .gitkeep
    ├── src/
    │   └── rag_chatbot/
    │       ├── __init__.py
    │       ├── config.py
    │       ├── ingestion.py
    │       ├── retrieval.py
    │       ├── conversation.py
    │       ├── chatbot.py
    │       └── cli.py
    └── tests/
```
