"""Settings, read once from the environment or a .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


class CocodeError(Exception):
    """A failure whose message tells the user what to fix. Shown to the agent as is."""


def _number(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise CocodeError(f"{name} must be a number, but it is set to {raw!r}.") from None
    if value < 0:
        raise CocodeError(f"{name} cannot be negative, but it is set to {raw!r}.")
    return value


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return default if not raw else raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Everything a user can change. API keys are read where they are used, not kept here."""

    database_url: str = "postgresql://localhost:5432/cocode"
    home: Path = Path.home() / ".cocode"

    embedding_provider: str = "google"
    embedding_model: str = ""  # empty means the provider's default
    embedding_dimensions: int = 0  # 0 means the provider's default

    rerank: bool = False
    rerank_model: str = "rerank-v5.0-pro"

    chunk_chars: int = 3_000
    max_file_bytes: int = 500_000
    output_chars: int = 20_000

    documentation_weight: float = 0.7
    config_weight: float = 0.6
    test_weight: float = 0.3

    @classmethod
    def from_env(cls) -> Settings:
        """Read settings. Real environment variables win over .env files."""
        home = Path(os.environ.get("COCODE_HOME") or cls.home).expanduser()
        load_dotenv(home / ".env")
        load_dotenv()  # the source checkout's .env, when running from one
        env = os.environ.get
        return cls(
            database_url=env("COCOINDEX_DATABASE_URL") or cls.database_url,
            home=home,
            embedding_provider=(env("EMBEDDING_PROVIDER") or cls.embedding_provider).lower(),
            embedding_model=env("EMBEDDING_MODEL", ""),
            embedding_dimensions=int(_number("EMBEDDING_DIMENSIONS", 0)),
            rerank=_flag("ENABLE_RERANKER", cls.rerank),
            rerank_model=env("RERANK_MODEL") or cls.rerank_model,
            chunk_chars=max(500, int(_number("CHUNK_SIZE", cls.chunk_chars))),
            max_file_bytes=int(_number("MAX_FILE_BYTES", cls.max_file_bytes)),
            output_chars=max(2_000, int(_number("MAX_OUTPUT_CHARS", cls.output_chars))),
            documentation_weight=_number("DOCUMENTATION_WEIGHT", cls.documentation_weight),
            config_weight=_number("CONFIG_WEIGHT", cls.config_weight),
            test_weight=_number("TEST_WEIGHT", cls.test_weight),
        )

    def category_weight(self, category: str) -> float:
        """How much a result of this category counts when the question is not about it."""
        return {
            "documentation": self.documentation_weight,
            "config": self.config_weight,
            "test": self.test_weight,
        }.get(category, 1.0)
