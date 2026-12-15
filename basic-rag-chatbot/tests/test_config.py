"""Unit tests for rag_chatbot.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_chatbot.config import Settings, load_settings


def test_load_settings_defaults(tmp_path: Path) -> None:
    settings = load_settings(env_file=None, environ={"OPENAI_API_KEY": "sk-test"})

    assert settings.openai_api_key == "sk-test"
    assert settings.base_url == "https://api.openai.com/v1"
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.embedding_batch_size == 64
    assert settings.chroma_collection == "rag_documents"
    assert settings.storage_dir == Path("./storage")
    assert settings.documents_dir == Path("./documents")
    assert settings.supported_extensions == (".pdf", ".txt", ".md")
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 120


def test_load_settings_from_env_file_and_override(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "OPENAI_API_KEY=from-dotenv",
                "SLIMSTACK_EMBED_MODEL=nomic-embed-text",
                "SLIMSTACK_EMBED_BATCH_SIZE=16",
                "CHROMA_COLLECTION=custom_docs",
                f"CHROMA_PATH={tmp_path / 'db'}",
                f"DOCUMENTS_DIR={tmp_path / 'docs'}",
                "SUPPORTED_EXTENSIONS=pdf, .MD",
                "CHUNK_SIZE=500",
                "CHUNK_OVERLAP=50",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(env_file=env_file, environ={"OPENAI_API_KEY": "from-env"})

    assert settings.openai_api_key == "from-env"
    assert settings.embedding_model == "nomic-embed-text"
    assert settings.embedding_batch_size == 16
    assert settings.chroma_collection == "custom_docs"
    assert settings.storage_dir == tmp_path / "db"
    assert settings.documents_dir == tmp_path / "docs"
    assert settings.supported_extensions == (".pdf", ".md")
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 50


def test_load_settings_missing_api_key() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY is required"):
        load_settings(env_file=None, environ={})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"openai_api_key": "   "},
        {"openai_api_key": "sk-test", "embedding_batch_size": 0},
        {"openai_api_key": "sk-test", "chunk_size": 0},
        {"openai_api_key": "sk-test", "chunk_size": 100, "chunk_overlap": 100},
        {"openai_api_key": "sk-test", "supported_extensions": ()},
    ],
)
def test_settings_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Settings(**kwargs)  # type: ignore[arg-type]


def test_load_settings_invalid_int_env() -> None:
    with pytest.raises(ValueError, match="SLIMSTACK_EMBED_BATCH_SIZE"):
        load_settings(
            env_file=None,
            environ={"OPENAI_API_KEY": "sk-test", "SLIMSTACK_EMBED_BATCH_SIZE": "not-an-int"},
        )
