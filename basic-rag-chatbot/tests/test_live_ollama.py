"""Optional live integration test driven by local .env (skipped unless RUN_LIVE_TESTS=1)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from rag_chatbot.chatbot import RAGChatbot
from rag_chatbot.config import load_settings
from rag_chatbot.ingestion import ingest_documents

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ENV_FILE = _PROJECT_ROOT / ".env"


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_TESTS") != "1",
    reason="Set RUN_LIVE_TESTS=1 to run live model integration tests using .env.",
)
async def test_live_rag_pipeline_from_env(tmp_path: Path) -> None:
    env_path = Path(os.environ.get("RAG_CHATBOT_ENV_FILE", _DEFAULT_ENV_FILE))
    if not env_path.is_file():
        pytest.skip(f"No .env file found at {env_path}")

    base_settings = load_settings(env_file=env_path)

    docs_dir = tmp_path / "documents"
    storage_dir = tmp_path / "storage"
    docs_dir.mkdir()
    (docs_dir / "slimstack_notes.md").write_text(
        "# SlimStack Overview\n\n"
        "SlimStack is a minimal, async-first Python AI library.\n"
        "It uses httpx, pydantic, and uuid6 as its core dependencies.\n",
        encoding="utf-8",
    )

    settings = base_settings.model_copy(
        update={
            "documents_dir": docs_dir,
            "storage_dir": storage_dir,
            "chroma_collection": "live_test_collection",
        }
    )

    ingest_result = await ingest_documents(settings)
    assert len(ingest_result.files_processed) == 1
    assert ingest_result.chunks_indexed >= 1

    async with RAGChatbot(settings) as bot:
        res1 = await bot.ask("What core dependencies does SlimStack use?")
        assert res1.has_sufficient_context is True
        assert res1.sources
        assert "slimstack_notes.md" in res1.sources[0].format_label()
        assert any(dep in res1.answer.lower() for dep in ("httpx", "pydantic", "uuid6"))

        res2 = await bot.ask("Is it async-first?")
        assert res2.has_sufficient_context is True
        assert len(await bot.get_history()) == 4
