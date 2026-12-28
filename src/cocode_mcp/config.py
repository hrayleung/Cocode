"""Settings, read once from the environment or a .env file."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


class CocodeError(Exception):
    """A failure whose message tells the user what to fix. Shown to the agent as is."""


# What .env files set, and where. It never goes into the environment, because that is passed on to
# every program that is started, and API keys are none of their business
_from_files: dict[str, tuple[str, Path]] = {}


def _get(name: str) -> str:
    """A setting. The environment wins over .env files, even with an empty value."""
    in_file, _ = _from_files.get(name, ("", None))
    return os.environ.get(name, in_file).strip()


def _number(name: str, default: float) -> float:
    raw = _get(name)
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
    raw = _get(name).lower()
    return default if not raw else raw in {"1", "true", "yes", "on"}


def api_key(*names: str) -> str:
    """The first of these variables that is set, or an empty string.

    A line break or space in a key would fail deep inside the HTTP client, whose error quotes it.
    """
    for name in names:
        if key := _get(name):
            if not re.fullmatch(r"[!-~]+", key):
                raise CocodeError(f"{name} contains spaces or unusual characters. Copy it again.")
            return key
    return ""


def overruled_key(*names: str) -> str:
    """For errors about a key: a warning if it is not the one that somebody just put in a file."""
    for name in names:
        in_file, file = _from_files.get(name, ("", None))
        if in_file and os.environ.get(name, in_file) != in_file:
            return (
                f" The {name} in {file} is not used, because the environment, such as a shell "
                "profile, has a different one."
            )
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
        """Read settings from the environment, ~/.cocode/.env and the .env of a checkout."""
        home = Path(os.environ.get("COCODE_HOME") or cls.home).expanduser()
        files = [home / ".env"]
        checkout = Path(__file__).parents[2]  # when running from the source code
        if (checkout / "pyproject.toml").exists():
            files.append(checkout / ".env")
        _from_files.clear()
        for file in files:
            for name, value in dotenv_values(file).items():
                if value:
                    _from_files.setdefault(name, (value, file))
        return cls(
            database_url=_get("COCOINDEX_DATABASE_URL") or cls.database_url,
            home=home,
            embedding_provider=_get("EMBEDDING_PROVIDER").lower() or cls.embedding_provider,
            embedding_model=_get("EMBEDDING_MODEL"),
            embedding_dimensions=int(_number("EMBEDDING_DIMENSIONS", 0)),
            rerank=_flag("ENABLE_RERANKER", cls.rerank),
            rerank_model=_get("RERANK_MODEL") or cls.rerank_model,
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
