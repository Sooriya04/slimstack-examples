"""Application configuration for the SlimStack Basic RAG Chatbot."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".txt", ".md")


class Settings(BaseModel):
    """Validated runtime settings for document ingestion."""

    model_config = ConfigDict(frozen=True)

    openai_api_key: str
    base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "text-embedding-3-small"
    embedding_batch_size: int = Field(default=64, gt=0)
    chroma_collection: str = "rag_documents"
    storage_dir: Path = Path("./storage")
    documents_dir: Path = Path("./documents")
    supported_extensions: tuple[str, ...] = DEFAULT_SUPPORTED_EXTENSIONS
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=120, ge=0)

    @field_validator("openai_api_key", "base_url", "embedding_model", "chroma_collection")
    @classmethod
    def _must_be_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Configuration string value must not be empty.")
        return stripped

    @field_validator("supported_extensions", mode="before")
    @classmethod
    def _normalize_extensions(cls, value: object) -> tuple[str, ...]:
        if isinstance(value, str):
            raw_items = [item.strip() for item in value.split(",") if item.strip()]
        elif isinstance(value, (list, tuple, set, frozenset)):
            raw_items = [str(item).strip() for item in value if str(item).strip()]
        else:
            raise ValueError("supported_extensions must be a sequence or comma-separated string.")

        if not raw_items:
            raise ValueError("supported_extensions must contain at least one extension.")

        normalized: list[str] = []
        for ext in raw_items:
            lower = ext.lower()
            normalized.append(lower if lower.startswith(".") else f".{lower}")
        return tuple(dict.fromkeys(normalized))

    @model_validator(mode="after")
    def _validate_chunk_overlap(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size.")
        return self


def load_settings(
    env_file: str | Path | None = ".env",
    *,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Load and validate Settings from environment variables and an optional .env file."""
    merged: dict[str, str] = {}

    if env_file is not None:
        env_path = Path(env_file)
        if env_path.is_file():
            for key, val in dotenv_values(env_path).items():
                if val is not None:
                    merged[key] = val

    source_env = environ if environ is not None else os.environ
    for key, val in source_env.items():
        merged[key] = val

    api_key = merged.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is required. Set it in the environment or in a .env file."
        )

    raw_kwargs: dict[str, object] = {"openai_api_key": api_key}

    mapping: tuple[tuple[str, str, type], ...] = (
        ("SLIMSTACK_BASE_URL", "base_url", str),
        ("SLIMSTACK_EMBED_MODEL", "embedding_model", str),
        ("SLIMSTACK_EMBED_BATCH_SIZE", "embedding_batch_size", int),
        ("CHROMA_COLLECTION", "chroma_collection", str),
        ("CHROMA_PATH", "storage_dir", Path),
        ("DOCUMENTS_DIR", "documents_dir", Path),
        ("SUPPORTED_EXTENSIONS", "supported_extensions", str),
        ("CHUNK_SIZE", "chunk_size", int),
        ("CHUNK_OVERLAP", "chunk_overlap", int),
    )

    for env_key, field_name, caster in mapping:
        raw_val = merged.get(env_key)
        if raw_val is not None and raw_val.strip() != "":
            try:
                raw_kwargs[field_name] = caster(raw_val.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid value for {env_key}: {raw_val!r}") from exc

    return Settings(**raw_kwargs)
