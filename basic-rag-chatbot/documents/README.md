<!-- slimstack-examples:folder-readme -->
# `documents/` — Source Documents Drop Zone

Place the files you want indexed by the RAG pipeline into this directory (nested subdirectories are supported).

## Supported Extensions

| Extension | SlimStack Loader | SlimStack Chunker | Metadata Captured |
| --- | --- | --- | --- |
| `.pdf` | `PDFLoader` | `RecursiveTextChunker` | `source`, `file_name`, `page`, `page_number`, `total_pages`, `chunk_index` |
| `.txt` | `TextLoader` | `RecursiveTextChunker` | `source`, `file_name`, `size_bytes`, `chunk_index` |
| `.md` | `MarkdownLoader` | `MarkdownChunker` | `source`, `file_name`, `h1`, `h2`, `h3`, `chunk_index` |

Other extensions (e.g., `.csv`, `.png`) are ignored by `discover_documents()`.

## Usage Syntax

Ingest everything in this folder from `basic-rag-chatbot/`:

```bash
PYTHONPATH=src uv run --project .. python -m rag_chatbot.cli ingest
```

Override the folder path without moving files:

```bash
PYTHONPATH=src uv run --project .. python -m rag_chatbot.cli ingest --documents-dir /path/to/docs
```

## Notes for Humans & Agents

- **Git ignore behavior:** `documents/*` is ignored in `.gitignore` so personal PDFs/notes are never committed; only `.gitkeep` and this `README.md` are tracked.
- **Ingestion exclusion:** The HTML comment on line 1 (`<!-- slimstack-examples:folder-readme -->`) tells `discover_documents()` to skip this guide file. Any normal `README.md` you add (including inside subdirectories) will be indexed normally.
