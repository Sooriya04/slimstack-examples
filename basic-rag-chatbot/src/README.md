# `src/` — Source Layout Root

This project uses the standard Python **`src/` layout** configured in `basic-rag-chatbot/pyproject.toml`:

```toml
[tool.hatch.build.targets.wheel]
packages = ["src/rag_chatbot"]
```

## Why `src/` Layout?

Using `src/rag_chatbot/` prevents accidental imports from the repository working directory when running tests or scripts before the package is installed.

## Import & Run Syntax

- **Editable install:** `uv pip install -e ../../slimstack[chroma,pdf] -e .` puts `rag_chatbot` directly on `sys.path` and registers the `rag-chatbot` console script.
- **Workspace run without editable install of `basic-rag-chatbot`:** Set `PYTHONPATH=src`:

```bash
PYTHONPATH=src uv run --project .. python -m rag_chatbot.cli --help
```

- **Inside `src/`:** All application modules live under [`rag_chatbot/`](rag_chatbot/README.md).
