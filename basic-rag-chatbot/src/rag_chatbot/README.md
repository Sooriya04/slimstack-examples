# `src/rag_chatbot/` — Application Package

Core implementation of the SlimStack Basic RAG Chatbot. Every module is async-first, strictly typed (Python `>=3.10`, Pydantic v2), and delegates LLM/RAG primitives directly to `slimstack`.

## Module Map

| File | Responsibility | Key SlimStack Primitives Used |
| --- | --- | --- |
| `__init__.py` | Public package exports (`__all__`) | — |
| `config.py` | Env/`.env` loading and validation (`Settings`, `load_settings`) | — |
| `ingestion.py` | Discovery, loading, chunking, deterministic IDs, and Chroma upsert | `PDFLoader`, `TextLoader`, `MarkdownLoader`, `RecursiveTextChunker`, `MarkdownChunker`, `OpenAIEmbeddings`, `ChromaVectorStore`, `Retrieval` |
| `retrieval.py` | Open existing Chroma DB, semantic search, and `SourceReference` extraction | `OpenAIEmbeddings`, `ChromaVectorStore`, `Retrieval`, `RetrievedChunk` |
| `generation.py` | Context budget/dedup (`build_context`), prompt assembly, and LLM calls | `Model`, `RetryPolicy`, `Message`, `ModelError` |
| `conversation.py` | Bounded session history (`ConversationManager`) | `ConversationBufferWindowMemory` |
| `chatbot.py` | Multi-turn orchestrator (`RAGChatbot.ask()`) combining history, retrieval, generation | `Message` |
| `cli.py` | Subcommands `ingest`, `ask`, `chat` and interactive loop (`run_chat_loop`) | — |

## Programmatic Usage Syntax

### 1. Load Settings & Ingest Documents

```python
import asyncio
from rag_chatbot import ingest_documents, load_settings

async def run_ingest() -> None:
    settings = load_settings(env_file=".env")
    result = await ingest_documents(settings, on_progress=print)
    print(f"Indexed {result.chunks_indexed} chunks from {len(result.files_processed)} files.")

asyncio.run(run_ingest())
```

### 2. Multi-Turn Q&A Session (`RAGChatbot`)

Always wrap `RAGChatbot` in `async with` so owned `OpenAIEmbeddings` and `Model` HTTP clients close cleanly via `aclose()`:

```python
import asyncio
from rag_chatbot import RAGChatbot, load_settings

async def run_chat() -> None:
    settings = load_settings(env_file=".env")
    async with RAGChatbot(settings) as bot:
        res = await bot.ask("What is this document about?")
        print(res.answer)
        for idx, src in enumerate(res.sources, start=1):
            print(f"{idx}. {src.format_label()}")

asyncio.run(run_chat())
```

## Key Conventions for Agents

- **SlimStack memory API difference:** `ConversationBufferWindowMemory` exposes `await memory.get()` (used in `conversation.py`), whereas `ConversationBufferMemory` exposes `get_messages()`.
- **Resource ownership:** Classes accept optional injected dependencies (`embedder=`, `vectorstore=`, `model=`, `retrieval_service=`, `generator=`). Owned clients are closed in `aclose()`; caller-injected clients are left open.
- **No duplicate logic:** Do not re-implement chunking, vector math, or HTTP retries—use SlimStack's `chunkers`, `Retrieval`, and `RetryPolicy`.
