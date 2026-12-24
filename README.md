# SlimStack Examples

A collection of production-quality, beginner-friendly example projects built with [SlimStack](https://github.com/Sooriya04/slimstack) — the unbloated, async-first Python AI framework.

## Why This Repository Exists

SlimStack provides minimal, composable primitives for LLM inference, embeddings, document loading, chunking, vector storage, retrieval, agents, and conversation memory without heavy transitive dependencies.

This repository hosts standalone example applications that demonstrate how to combine those primitives into complete, real-world projects.

## Relationship with SlimStack

- **Core framework:** [`Sooriya04/slimstack`](https://github.com/Sooriya04/slimstack) (`slimstack==0.1.0`).
- **This repository:** An independent examples workspace (`slimstack-examples`). It does not modify or vendor SlimStack source code; it installs `slimstack` as an external dependency via `uv`.

## Available Examples

| Project | Status | Description |
| --- | --- | --- |
| [`basic-rag-chatbot`](basic-rag-chatbot/README.md) | Phase 5 Complete (Audited & Ready) | Terminal-based RAG chatbot with PDF/TXT/Markdown ingestion, persistent Chroma vector storage, grounded responses with source attribution, and bounded conversation memory. |
| [`tool-calling-assistant`](tool-calling-assistant/README.md) | Level 5 (33 tools + HITL + Checkpoints) | Tool-calling personal assistant built with SlimStack `Agent`, `@tool`, `ToolRegistry`, `ApprovalPolicy` HITL prompts, `SQLiteCheckpointStore` resume, `ConversationBufferWindowMemory`, and local Ollama defaults. |

*(More SlimStack example projects will be added here over time.)*

## Repository Structure

```text
slimstack-examples/
├── README.md
├── pyproject.toml              # uv workspace configuration (depends on slimstack)
├── uv.lock
├── .gitignore
├── docs/
│   ├── api-audit.md            # Verified SlimStack API & dependency audit
│   └── architecture.md         # Basic RAG chatbot architecture & implementation plan
└── basic-rag-chatbot/          # Example 1: Terminal RAG chatbot
    ├── README.md
    ├── pyproject.toml
    ├── .env.example
    ├── .gitignore
    ├── documents/
    ├── storage/
    ├── src/rag_chatbot/
    └── tests/
```

## Requirements

- Python `>=3.10`
- `uv` (recommended) or `pip`
- An OpenAI-compatible API key and endpoint (OpenAI, Ollama, OpenRouter, vLLM, etc.)

## Installation Guidance

```bash
# From the repository root (links local ../slimstack in editable mode with extras)
uv sync
```

## Roadmap (Basic RAG Chatbot)

1. **Phase 1 — Repository Audit & Architecture Planning (Complete):** Verified SlimStack `0.1.0` (`1b12b6f`) public APIs, selected dependencies, and documented the target architecture.
2. **Phase 2 — Document Ingestion Pipeline (Complete):** Implemented configuration, document discovery, `PDFLoader`/`TextLoader`/`MarkdownLoader` loading, `RecursiveTextChunker`/`MarkdownChunker` chunking, `OpenAIEmbeddings` + persistent `ChromaVectorStore` indexing, `ingest` CLI, and unit/integration tests.
3. **Phase 3 — Retrieval & Answer Generation (Complete):** Implemented `RetrievalService`, context builder, grounded `AnswerGenerator` (`Model`), `RAGChatbot.ask()`, structured `SourceReference` attribution, and `ask` CLI command.
4. **Phase 4 — Conversation Memory & Interactive CLI (Complete):** Integrated `ConversationBufferWindowMemory`, follow-up retrieval enrichment, and the interactive `chat` CLI (`/help`, `/sources`, `/clear`, `/exit`).
5. **Phase 5 — Testing, Documentation & Production Audit (Complete):** Verified full codebase, packaging, fresh isolated installation, error handling, and end-to-end integration tests.
