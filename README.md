# SlimStack Examples

Production-quality, beginner-friendly example applications built on top of [SlimStack](https://github.com/Sooriya04/slimstack) — the unbloated, async-first Python AI framework.

## Why This Repository Exists

SlimStack provides minimal, composable primitives for LLM inference, embeddings, document loading, chunking, vector storage, retrieval, and conversation memory without heavy transitive dependencies.

This repository serves as:
- A practical reference for building real-world applications using SlimStack's public APIs.
- A standalone examples workspace that consumes `slimstack` as an external dependency (rather than living inside the core framework package).
- A step-by-step showcase starting with a terminal-based RAG chatbot.

## Relationship with SlimStack

- **Core framework:** [`Sooriya04/slimstack`](https://github.com/Sooriya04/slimstack) (`slimstack==0.1.0`).
- **This repository:** An independent examples workspace (`slimstack-examples`). It does not modify or vendor SlimStack source code; it installs `slimstack` into its virtual environment via `uv`.

## Available Examples

| Example | Status | Description |
| --- | --- | --- |
| `basic-rag-chatbot` | Planned (Phase 1 Audit Complete) | Terminal-based RAG chatbot with PDF/TXT/Markdown ingestion, persistent Chroma vector storage, grounded responses with source attribution, and conversation memory. |

## Repository Structure

```text
slimstack-examples/
├── README.md
├── pyproject.toml              # uv workspace configuration (depends on slimstack)
├── uv.lock
├── .gitignore
└── docs/
    ├── api-audit.md            # Verified SlimStack API & dependency audit
    └── architecture.md         # Basic RAG chatbot architecture & implementation plan
```

## Requirements

- Python `>=3.10`
- `uv` (recommended) or `pip`
- An OpenAI-compatible API key and endpoint (OpenAI, Ollama, OpenRouter, vLLM, etc.)

## Installation Guidance

Clone both repositories side by side or install `slimstack` directly:

```bash
# Using uv in this workspace (editable link to local ../slimstack)
uv sync

# To include optional extras needed for the RAG chatbot (Phase 2+):
uv add --editable "../slimstack[chroma,pdf]"
```

## Project Status and Roadmap

1. **Phase 1 — Repository Audit & Architecture Planning (Complete):** Verified SlimStack `0.1.0` (`1b12b6f`) public APIs, selected dependencies, and documented the target architecture.
2. **Phase 2 — Ingestion & Vector Store Pipeline:** Implement document loading (`PDFLoader`, `TextLoader`, `MarkdownLoader`), chunking, and persistent `ChromaVectorStore` indexing.
3. **Phase 3 — Retrieval, Generation & Memory:** Wire `Retrieval`, `Model`, and `ConversationBufferWindowMemory` for grounded responses with source attribution.
4. **Phase 4 — Interactive CLI:** Build the terminal chat loop with ingestion commands, streaming output, and clean resource shutdown.
5. **Phase 5 — Testing & CI:** Add unit/integration tests and GitHub Actions workflow.
