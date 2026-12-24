"""Application configuration for the SlimStack Tool-Calling Personal Assistant."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Settings(BaseModel):
    """Validated runtime settings defaulting to local Ollama."""

    model_config = ConfigDict(frozen=True)

    openai_api_key: str = "ollama"
    base_url: str = "http://localhost:11434/v1"
    chat_model: str = "phi4-mini"
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_iterations: int = Field(default=6, gt=0)
    memory_window: int = Field(default=5, gt=0)
    checkpoint_db_path: Path = Path("./checkpoints.db")

    @field_validator("openai_api_key", "base_url", "chat_model")
    @classmethod
    def _must_be_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Configuration string value must not be empty.")
        return stripped

    @field_validator("temperature")
    @classmethod
    def _validate_finite_temperature(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("temperature must be finite.")
        return value


def load_settings(
    env_file: str | Path | None = ".env",
    *,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Load Settings from environment variables and an optional .env file."""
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

    raw_kwargs: dict[str, object] = {}
    mapping: tuple[tuple[str, str, type], ...] = (
        ("OPENAI_API_KEY", "openai_api_key", str),
        ("SLIMSTACK_BASE_URL", "base_url", str),
        ("SLIMSTACK_CHAT_MODEL", "chat_model", str),
        ("TEMPERATURE", "temperature", float),
        ("MAX_ITERATIONS", "max_iterations", int),
        ("MEMORY_WINDOW", "memory_window", int),
        ("CHECKPOINT_DB_PATH", "checkpoint_db_path", Path),
    )

    for env_key, field_name, caster in mapping:
        raw_val = merged.get(env_key)
        if raw_val is not None and raw_val.strip() != "":
            try:
                raw_kwargs[field_name] = caster(raw_val.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid value for {env_key}: {raw_val!r}") from exc

    return Settings(**raw_kwargs)
