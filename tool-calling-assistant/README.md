# Tool-Calling Personal Assistant

An example project built with [SlimStack](https://github.com/Sooriya04/slimstack) demonstrating an autonomous tool-calling assistant using `@tool`, `ToolRegistry`, `Agent`, `ConversationBufferWindowMemory`, and local Ollama.

**Status:** Level 5 complete (33 local `@tool` utilities + HITL approval + SQLite checkpointing/resume + `Agent` loop + CLI).

## Structure

```text
tool-calling-assistant/
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── src/
│   └── personal_assistant/
│       ├── __init__.py
│       ├── approval.py
│       ├── config.py
│       ├── assistant.py
│       ├── cli.py
│       └── tools/
│           ├── __init__.py
│           ├── calculator_tools.py
│           ├── file_tools.py
│           ├── fs_tools.py
│           ├── random_tools.py
│           ├── sql_analyst_tools.py
│           ├── sqlite_tools.py
│           ├── text_tools.py
│           ├── time_tools.py
│           └── unit_tools.py
└── tests/
    ├── test_approval.py
    ├── test_assistant.py
    ├── test_checkpoints.py
    ├── test_calculator_tools.py
    ├── test_file_tools.py
    ├── test_fs_tools.py
    ├── test_random_tools.py
    ├── test_sql_analyst_tools.py
    ├── test_sqlite_tools.py
    ├── test_text_tools.py
    ├── test_time_tools.py
    └── test_unit_tools.py
```

## Tools (`ALL_TOOLS` — 33 `@tool` functions)

| Module | Tools |
| --- | --- |
| `time_tools.py` | `get_current_time`, `get_current_date`, `get_current_datetime`, `get_current_day`, `get_timezone_info` |
| `unit_tools.py` | `convert_unit` (`length`, `weight`, `volume`, `speed`, `time`, `data` [1024-based], `temperature`), `list_supported_units` |
| `text_tools.py` | `count_words`, `count_characters`, `get_text_stats` |
| `calculator_tools.py` | `calculate` (safe AST evaluator, no `eval()`) |
| `random_tools.py` | `generate_random_number`, `generate_password` (stdlib `secrets`) |
| `file_tools.py` | `read_file`, `create_file`, `append_to_file`, `edit_file`, `delete_file`, `search_in_file` |
| `fs_tools.py` | `list_dir`, `create_dir`, `file_info`, `move_file`, `copy_file`, `find_files` |
| `sqlite_tools.py` | `add_item`, `list_items`, `update_item`, `delete_item`, `get_summary` (`ASSISTANT_DB_PATH`) |
| `sql_analyst_tools.py` | `list_tables`, `describe_table`, `run_query` (strict read-only URI + 50-row cap) |

## Configuration (Ollama Default)

Defaults in `.env.example` target local Ollama's OpenAI-compatible endpoint:

```bash
cp .env.example .env
```

```env
OPENAI_API_KEY=ollama
SLIMSTACK_BASE_URL=http://localhost:11434/v1
SLIMSTACK_CHAT_MODEL=phi4-mini
TEMPERATURE=0.2
MAX_ITERATIONS=6
MEMORY_WINDOW=5
ASSISTANT_DB_PATH=./assistant.db
CHECKPOINT_DB_PATH=./checkpoints.db
```

Any OpenAI-compatible endpoint works by overriding `SLIMSTACK_BASE_URL`, `OPENAI_API_KEY`, and `SLIMSTACK_CHAT_MODEL`.

## Safety / HITL Approval (`approval.py`)

Destructive tools are marked `@tool(requires_approval=True)`:
- `edit_file`, `delete_file` (`file_tools.py`)
- `move_file` (`fs_tools.py`)
- `delete_item` (`sqlite_tools.py`)

By default, `TerminalApprovalPolicy` prompts `[y]es / [n]o / [c]ancel` with the tool name and JSON arguments before executing any of these tools via SlimStack's `Agent.resume(...)`. Pass `--yes` to `ask` or `chat` to auto-approve.

## Checkpointing & Restart Resume (`SQLiteCheckpointStore`)

Every run automatically snapshots turn boundaries (`AgentState`) and paused HITL approvals (`InterruptedRunState`) into `CHECKPOINT_DB_PATH` (`./checkpoints.db`, gitignored via `*.db`).

```bash
# List saved runs and any runs awaiting approval
PYTHONPATH=src uv run --project .. python -m personal_assistant.cli runs

# Resume a paused approval or failed/cancelled run after restarting the CLI
PYTHONPATH=src uv run --project .. python -m personal_assistant.cli resume <run_id>
```

## CLI Usage

Run from `tool-calling-assistant/`:

```bash
# Single prompt (add --yes to skip approval prompts)
PYTHONPATH=src uv run --project .. python -m personal_assistant.cli ask "Generate a 16-character password"

# Interactive chat (/help, /tools, /runs, /clear, /exit; add --yes to skip approval prompts)
PYTHONPATH=src uv run --project .. python -m personal_assistant.cli chat
```

## Running Tests

From the `slimstack-examples` workspace root (zero network calls or live Ollama required):

```bash
uv run pytest tool-calling-assistant/tests -v
```
