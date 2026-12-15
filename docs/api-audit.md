# SlimStack API Compatibility & Dependency Audit

- **Inspected Repository:** `/media/workspace/slimstack`
- **Version / Commit:** `0.1.0` (`1b12b6f`)
- **Python Compatibility:** `>=3.10` (tested in `.venv` with Python 3.14.9), Pydantic `>=2.14.0`

All class names, signatures, and behaviors below are verified directly against the SlimStack source code in `src/slimstack/`.

---

## 1. Core Contracts (`slimstack.types`)

Defined in `src/slimstack/types/documents.py`, `messages.py`, and `engine.py` (all frozen Pydantic `BaseModel`s):

- `Document(id: str = uuid4(), content: str, metadata: dict[str, Any] = {})`
- `Chunk(id: str, doc_id: str, content: str, metadata: dict[str, Any] = {}, embedding: list[float] | None = None)`
- `Role = Literal["system", "user", "assistant", "tool"]`
- `ToolCall(id: str, name: str, arguments: dict[str, Any])`
- `Message(role: Role, content: str | None = None, tool_calls: tuple[ToolCall, ...] | None = None, tool_call_id: str | None = None)`
- `Usage(prompt_tokens: int, completion_tokens: int, total_tokens: int)`
- `ModelResponse(message: Message, usage: Usage | None = None)`
- `StreamChunk(delta: str, tool_calls: tuple[ToolCallDelta, ...] | None = None, finish_reason: str | None = None, usage: Usage | None = None, approval_request: ApprovalRequest | None = None, pending_state: PendingExecution | None = None)`

---

## 2. Document Ingestion (`slimstack.loaders` & `slimstack.chunkers`)

### Loaders (`src/slimstack/loaders/`)
All loaders implement `lazy_load(source: str | Path) -> Iterator[Document]` and `load(source: str | Path) -> list[Document]`, validating file existence, regular-file status, and `max_bytes` via `_utils.validate_file`.

| Class | Signature | Metadata Produced | Notes |
| --- | --- | --- | --- |
| `TextLoader` | `TextLoader(encoding: str = "utf-8-sig", errors: str = "strict", max_bytes: int | None = None)` | `source`, `file_name`, `size_bytes` | Wraps `UnicodeDecodeError` in `ValueError`. |
| `MarkdownLoader` | Inherits `TextLoader.__init__` | `source`, `file_name`, `size_bytes` | Uses `newline=""` to preserve raw markdown and line endings. |
| `PDFLoader` | `PDFLoader(password: str | None = None, max_bytes: int | None = None)` | `source`, `file_name`, `page` (0-based), `page_number` (1-based), `size_bytes`, `total_pages` | Requires `slimstack[pdf]` (`pypdf>=7.2.0`). Yields one `Document` per page. |

- **Unsupported files:** SlimStack loaders do not dispatch by file extension automatically. The application layer must route `.pdf`, `.txt`, and `.md`/`.markdown` explicitly and reject unsupported extensions before calling a loader.

### Chunkers (`src/slimstack/chunkers/`)
- `Chunker` (`Protocol`): `chunk(self, documents: Iterable[Document]) -> list[Chunk]`
- `RecursiveTextChunker(chunk_size: int = 800, chunk_overlap: int = 120, separators: Sequence[str] = ("\n\n", "\n", ". ", " "))`
  - `chunk(documents: Document | Iterable[Document]) -> list[Chunk]`
  - `split_text(text: str) -> list[str]`
- `MarkdownChunker(chunk_size: int = 800, chunk_overlap: int = 120)`
  - `chunk(documents: Document | Iterable[Document]) -> list[Chunk]`
  - Protects fenced code blocks and adds heading breadcrumbs (`h1`, `h2`, `h3`) to chunk metadata.
- **Metadata preservation:** Both chunkers copy `doc.metadata` into each `Chunk.metadata` and add `chunk_index`, `start_char`, and `end_char`.
- **Limitation:** Input `Document.metadata` must not already contain reserved keys `{"chunk_index", "start_char", "end_char"}` or `ValueError` is raised.

```python
from slimstack import MarkdownChunker, MarkdownLoader, PDFLoader, RecursiveTextChunker, TextLoader

docs = PDFLoader().load("manual.pdf")
chunks = RecursiveTextChunker(chunk_size=800, chunk_overlap=120).chunk(docs)

md_docs = MarkdownLoader().load("guide.md")
md_chunks = MarkdownChunker(chunk_size=800, chunk_overlap=120).chunk(md_docs)
```

---

## 3. Embeddings (`slimstack.embeddings`)

- Protocol: `Embedder` (`dimensions: int | None`, `async embed_query(text: str) -> list[float]`, `async embed_documents(texts: Sequence[str]) -> list[list[float]]`).
- Only built-in implementation: `OpenAIEmbeddings` (`src/slimstack/embeddings/openai.py`), which inherits `_AsyncHTTPClientMixin`.

```python
OpenAIEmbeddings(
    model: str,
    api_key: str | None = None,          # falls back to OPENAI_API_KEY env var
    base_url: str = "https://api.openai.com/v1",
    dimensions: int | None = None,
    batch_size: int | None = None,       # chunks embed_documents() requests if set
    timeout: float | httpx.Timeout | None = 30.0,
    client: httpx.AsyncClient | None = None,
)
```

- **Sync vs Async:** Async-only (`embed_query`, `embed_documents`). No synchronous methods.
- **Batching:** Supported via `embed_documents(texts)` with optional `batch_size` splitting.
- **Error handling & lifecycle:** Raises `EmbeddingError(message, status_code=...)` on HTTP `>=400`, timeouts, invalid JSON, or malformed vectors; raises `ValueError` on empty/whitespace-only input text. Supports `async with OpenAIEmbeddings(...)` or `await embedder.aclose()`.
- **Recommendation:** `OpenAIEmbeddings` (works with OpenAI and any `/v1/embeddings`-compatible local server like Ollama).

---

## 4. Vector Stores (`slimstack.vectorstores`)

All backends implement the async `VectorStore` protocol (`dimensions`, `add(records)`, `get(ids)`, `delete(ids)`, `search(query_vector, *, k=5, filter=None)`) using `VectorRecord(id, vector, text, metadata)` and `SearchResult(record, score)`.

| Backend | Persistence | Initialization | Filtering | Cleanup |
| --- | --- | --- | --- | --- |
| `InMemoryVectorStore` | None (ephemeral) | `InMemoryVectorStore(dimensions=None, metric="cosine")` | Exact-match dict (`_matches_filter`) | None |
| `ChromaVectorStore` | Automatic on disk when `path` is set (`chromadb.PersistentClient`) | `ChromaVectorStore(collection_name="slimstack", *, path=None, client=None, dimensions=None, metric="cosine", collection_metadata=None)` | Translates dict to Chroma `where` (`$and` for multiple keys) | None (`chromadb` persists on upsert/delete) |
| `FAISSVectorStore` | Manual `save(path)` / `load(path)` (`index.faiss` + `state.json`) | `FAISSVectorStore(dimensions: int, metric="cosine")` (requires known `dimensions` upfront) | Post-filter via `_matches_filter` | None |
| `QdrantVectorStore` | Disk (`path`) or remote (`url`, `api_key`) | `QdrantVectorStore(collection_name="slimstack", *, path=None, url=None, api_key=None, location=None, client=None, dimensions=None, metric="cosine")` | Translates dict to Qdrant `FieldCondition` | `async def aclose()` |

- **Recommendation:** `ChromaVectorStore(collection_name=..., path=...)` (`slimstack[chroma]`).
  - **Why:** Unlike `InMemoryVectorStore`, it persists across restarts. Unlike `FAISSVectorStore`, it does not require hardcoding `dimensions` at init time and persists automatically on `add()`/`delete()` without manual `save()`/`load()` calls. Unlike `QdrantVectorStore`, it needs no separate server or `aclose()` lifecycle management for local disk usage.
- **Limitation:** `ChromaVectorStore` offloads synchronous `chromadb` calls via `asyncio.to_thread(...)` and does not expose `aclose()`. Metadata values should be Chroma-compatible primitives (`str`, `int`, `float`, `bool`).

---

## 5. Retrieval (`slimstack.retrieval`)

`Retrieval` (`src/slimstack/retrieval.py`) composes an `Embedder` and a `VectorStore`:

- **Init:** `Retrieval(embedder: Embedder, vectorstore: VectorStore)` — validates both protocols and checks `dimensions` compatibility if both are set.
- **Ingest:** `async def ingest(self, items: Sequence[Document | Chunk]) -> list[str]` — embeds items (reusing `Chunk.embedding` if already populated) and upserts `VectorRecord`s into the vector store. Raises `ValueError` if any `item.content` is empty/whitespace-only.
- **Search:** `async def search(self, query: str, *, k: int = 5, filter: Mapping[str, Any] | None = None, score_threshold: float | None = None) -> list[RetrievedChunk]`
- **Result shape:** `RetrievedChunk(id: str, content: str, score: float, metadata: dict[str, Any])` — source metadata (`file_name`, `source`, `page_number`, `h1`/`h2`/`h3`, etc.) is preserved directly on `hit.metadata`.

---

## 6. LLM Generation (`slimstack.models`)

- Only model provider class: `Model` (`src/slimstack/models.py`), targeting OpenAI-compatible `/v1/chat/completions` endpoints (works with OpenAI, Ollama, OpenRouter, vLLM, etc.).

```python
Model(
    model_name: str | None = None,
    base_url: str = "https://api.openai.com/v1",
    api_key: str | None = None,          # falls back to OPENAI_API_KEY env var
    client: httpx.AsyncClient | None = None,
    timeout: float | httpx.Timeout | None = 60.0,
    retry_policy: RetryPolicy | None = None,
    request_timeout: float | None = None,
    *,
    model: str | None = None,
)
```

- **Non-streaming:** `await model.agenerate(messages: list[Message], tools: list[dict[str, Any]] | None = None, **kwargs: Any) -> ModelResponse`
- **Streaming:** `async for chunk in model.astream(messages: list[Message], tools: list[dict[str, Any]] | None = None, **kwargs: Any)` yielding `StreamChunk` (`chunk.delta` contains text tokens).
- **Error handling & lifecycle:** Raises `ModelError(message, status_code=...)` or `ModelTimeoutError` (subclass of `ModelError` and `TimeoutError`). Supports `RetryPolicy` with exponential backoff and `Retry-After` handling. Implements `async with Model(...)` / `await model.aclose()`.

---

## 7. Conversation Memory (`slimstack.memory`)

SlimStack provides 8 memory classes in `src/slimstack/memory/`:

| Class | Retrieval Method | Add / Clear | Notes |
| --- | --- | --- | --- |
| `ConversationBufferMemory` | `async get_messages() -> list[Message]` | `async add(Message)`, `async clear()` | Unbounded full history. |
| `ConversationBufferWindowMemory(k: int)` | `async get() -> list[Message]` | `async add(Message)`, `async clear()` | Retains most recent `k` messages (`deque(maxlen=k)`). |
| `ConversationTokenBufferMemory(max_token_limit: int = 2000, *, token_counter=None)` | `async get() -> list[Message]` | `async add(Message)`, `async clear()` | Evicts oldest messages once token estimate exceeds limit. |
| `ConversationSummaryMemory` / `ConversationSummaryBufferMemory` | `get_summary()` / `get_messages()` | `add(Message)`, `clear()` | Requires a `Model` to summarize older turns. |
| `EntityMemory` / `KnowledgeGraphMemory` / `LongTermMemory` | `search(...)`, `get(...)` | `add(...)` / `extract_and_store(...)` | Structured/long-term memory; overkill for a basic CLI chatbot. |

- **API quirk discovered:** `ConversationBufferMemory` exposes `get_messages()`, whereas `ConversationBufferWindowMemory` and `ConversationTokenBufferMemory` expose `get()`.
- **Recommendation:** `ConversationBufferWindowMemory(k=...)` (e.g. `k=10` messages / 5 user-assistant turns). It is zero-dependency, requires no extra LLM calls for summarization, bounds context growth, and has a simple `add` / `get` / `clear` async interface.

---

## 8. Dependency Audit

### Required SlimStack Core Dependencies (from `/media/workspace/slimstack/pyproject.toml`)
- `httpx>=0.28.1`
- `pydantic>=2.14.0`
- `uuid6>=2025.0.1`

### Optional SlimStack Integrations Required for Basic RAG Chatbot
- `slimstack[chroma]` -> `chromadb>=1.5.9` (persistent local vector store)
- `slimstack[pdf]` -> `pypdf>=7.2.0` (PDF document loading)

### Application-Specific Dependencies
- `python-dotenv>=1.0.0` (optional/lightweight `.env` loading for API keys and model config; standard library `os.environ` works without it, so keep `.env` loading minimal or optional).

### Development & Testing Dependencies
- `pytest>=8.0`
- `pytest-asyncio>=0.23.0`
