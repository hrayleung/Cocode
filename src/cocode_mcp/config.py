"""Settings, read once from the environment or a .env file."""

from __future__ import annotations

import math
import os
import re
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
    if not 0 <= value < math.inf:
        raise CocodeError(f"{name} must be zero or more, but it is set to {raw!r}.")
    return value


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return default if not raw else raw in {"1", "true", "yes", "on"}


def api_key(*names: str) -> str:
    """The first of these variables that is set, or an empty string.

    A line break or space in a key would fail deep inside the HTTP client, whose error quotes it.
    """
    for name in names:
        if key := os.environ.get(name, "").strip():
            if not re.fullmatch(r"[!-~]+", key):
                raise CocodeError(f"{name} contains spaces or unusual characters. Copy it again.")
            return key
    return ""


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
        checkout = Path(__file__).parents[2]  # when running from the source code
        if (checkout / "pyproject.toml").exists():
            load_dotenv(checkout / ".env")
        env = os.environ.get
        return cls(
            database_url=env("COCOINDEX_DATABASE_URL") or cls.database_url,
            home=home,
            embedding_provider=env("EMBEDDING_PROVIDER", "").strip().lower()
            or cls.embedding_provider,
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
