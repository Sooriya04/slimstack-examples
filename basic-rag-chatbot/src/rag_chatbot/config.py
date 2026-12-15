"""Application configuration for the SlimStack Basic RAG Chatbot."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".txt", ".md")


class Settings(BaseModel):
    """Validated runtime settings for document ingestion and RAG querying."""

    model_config = ConfigDict(frozen=True)

    openai_api_key: str
    base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "text-embedding-3-small"
    embedding_batch_size: int = Field(default=64, gt=0)
    chat_model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    stream: bool = False
    chroma_collection: str = "rag_documents"
    storage_dir: Path = Path("./storage")
    documents_dir: Path = Path("./documents")
    supported_extensions: tuple[str, ...] = DEFAULT_SUPPORTED_EXTENSIONS
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=120, ge=0)
    top_k: int = Field(default=5, gt=0)
    score_threshold: float | None = None
    max_context_chars: int = Field(default=6000, gt=0)
    memory_window: int = Field(default=5, gt=0)
    show_sources: bool = True

    @field_validator("openai_api_key", "base_url", "embedding_model", "chat_model", "chroma_collection")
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

    @field_validator("score_threshold", "temperature")
    @classmethod
    def _validate_finite_float(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("Numeric configuration value must be finite.")
        return value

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
        ("SLIMSTACK_CHAT_MODEL", "chat_model", str),
        ("TEMPERATURE", "temperature", float),
        ("CHROMA_COLLECTION", "chroma_collection", str),
        ("CHROMA_PATH", "storage_dir", Path),
        ("DOCUMENTS_DIR", "documents_dir", Path),
        ("SUPPORTED_EXTENSIONS", "supported_extensions", str),
        ("CHUNK_SIZE", "chunk_size", int),
        ("CHUNK_OVERLAP", "chunk_overlap", int),
        ("TOP_K", "top_k", int),
        ("SCORE_THRESHOLD", "score_threshold", float),
        ("MAX_CONTEXT_CHARS", "max_context_chars", int),
        ("MEMORY_WINDOW", "memory_window", int),
    )

    for env_key, field_name, caster in mapping:
        raw_val = merged.get(env_key)
        if raw_val is not None and raw_val.strip() != "":
            try:
                raw_kwargs[field_name] = caster(raw_val.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid value for {env_key}: {raw_val!r}") from exc

    raw_stream = merged.get("STREAM")
    if raw_stream is not None and raw_stream.strip() != "":
        lowered = raw_stream.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            raw_kwargs["stream"] = True
        elif lowered in {"0", "false", "no", "off"}:
            raw_kwargs["stream"] = False
        else:
            raise ValueError(f"Invalid value for STREAM: {raw_stream!r}")

    raw_show_sources = merged.get("SHOW_SOURCES")
    if raw_show_sources is not None and raw_show_sources.strip() != "":
        lowered = raw_show_sources.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            raw_kwargs["show_sources"] = True
        elif lowered in {"0", "false", "no", "off"}:
            raw_kwargs["show_sources"] = False
        else:
            raise ValueError(f"Invalid value for SHOW_SOURCES: {raw_show_sources!r}")

    return Settings(**raw_kwargs)
