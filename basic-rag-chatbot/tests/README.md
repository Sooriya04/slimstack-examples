# `tests/` — Automated Test Suite

Contains fast offline unit/end-to-end tests (fake embeddings + mocked LLM + temporary Chroma directories) plus an optional `.env`-driven live Ollama test.

## Test Files

| File | Scope |
| --- | --- |
| `conftest.py` | Shared fixtures (`sample_settings`, `FakeEmbedder`, `make_minimal_pdf()`) |
| `test_config.py` | Env/`.env` loading, defaults, missing credentials, and validation errors |
| `test_ingestion.py` | Discovery, PDF/TXT/MD loading, chunk metadata, partial failures, Chroma upsert deduplication |
| `test_retrieval.py` | Existing Chroma open, missing storage/collection, empty collection, embedding model mismatch |
| `test_generation.py` | Context deduplication & char budget, `SYSTEM_PROMPT`, `AnswerGenerator` success/failure |
| `test_chatbot.py` | Single-turn `RAGChatbot.ask()`, insufficient context, error propagation, `ask` CLI |
| `test_conversation.py` | `ConversationManager` windowing/clear, follow-ups, failed turns not saved, `chat` CLI commands/EOF/Ctrl+C |
| `test_e2e.py` | Full ingest -> restart/reopen Chroma -> multi-turn follow-up -> `/clear` preserves Chroma |
| `test_live_ollama.py` | Optional real Ollama test reading `basic-rag-chatbot/.env` (skipped unless `RUN_LIVE_TESTS=1`) |

## Running Tests Syntax

Run all deterministic tests (no API keys or Ollama required):

```bash
uv run pytest basic-rag-chatbot/tests -v
```

Run the live `.env`-driven test (requires local Ollama or API endpoint configured in `basic-rag-chatbot/.env`):

```bash
RUN_LIVE_TESTS=1 uv run pytest basic-rag-chatbot/tests/test_live_ollama.py -v
```

## Pytest & Fake Conventions for Agents

- **`pyproject.toml` test settings:** `asyncio_default_fixture_loop_scope = "function"` and `pythonpath = ["src", "."]` allow importing both `rag_chatbot.*` and `tests.conftest`.
- **Writing async tests:** Decorate with `@pytest.mark.asyncio` (uses `pytest-asyncio` strict mode).
- **Offline fakes:** Pass `FakeEmbedder()` to `ingest_documents(..., embedder=...)` / `RetrievalService(..., embedder=...)` and a fake model implementing `agenerate(messages, ...)` + `aclose()` to `AnswerGenerator(..., model=...)`. Never make network calls in unit tests.
