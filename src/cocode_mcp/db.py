"""PostgreSQL: connecting, the tables all indexes share, and names for the rest."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import asyncpg
from pgvector.asyncpg import register_vector

from .config import CocodeError

_SETUP_LOCK = 0x636F636F  # any fixed number: stops two sessions creating the tables at once

_SETUP = r"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS cocode;

-- One row per indexed repository. The fingerprint names the model and format the index was built
-- with, and state_id ties it to CocoIndex's records on disk. If either differs, it is rebuilt.
CREATE TABLE IF NOT EXISTS cocode.indexes (
    schema_name text PRIMARY KEY,
    path text NOT NULL,
    fingerprint text NOT NULL,
    state_id text NOT NULL,
    revision integer NOT NULL DEFAULT 0,
    files integer NOT NULL DEFAULT 0,
    chunks integer NOT NULL DEFAULT 0,
    average_terms real NOT NULL DEFAULT 1,
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS cocode.embedding_cache (
    key bytea PRIMARY KEY,
    embedding halfvec NOT NULL,
    used_on date NOT NULL DEFAULT current_date
);

-- getUserById_v2 -> get User By Id v 2. Used for both the index and the question.
CREATE OR REPLACE FUNCTION cocode.split_identifiers(source text) RETURNS text
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE
RETURN regexp_replace(regexp_replace(regexp_replace(regexp_replace(source,
    '([a-z])([A-Z])', '\1 \2', 'g'),
    '([A-Z]+)([A-Z][a-z])', '\1 \2', 'g'),
    '([[:alpha:]])([0-9])', '\1 \2', 'g'),
    '[^[:alnum:]]+', ' ', 'g');
"""


def schema_name(root: Path) -> str:
    """A readable schema name, unique per path and within PostgreSQL's 63-byte limit."""
    slug = re.sub(r"[^a-z0-9]+", "_", root.name.lower()).strip("_")[:40] or "repo"
    return f"cocode_{slug}_{hashlib.sha256(str(root).encode()).hexdigest()[:10]}"


async def connect(url: str) -> asyncpg.Pool:
    """Open a pool and create the shared tables. Errors say how to fix the setup."""
    try:
        connection = await asyncpg.connect(url, timeout=10)
    except (OSError, asyncpg.PostgresError, asyncpg.InterfaceError, ValueError) as error:
        raise _connection_error(url, error) from error
    try:
        await connection.execute("SELECT pg_advisory_lock($1)", _SETUP_LOCK)
        await connection.execute(_SETUP)
    except (asyncpg.UndefinedFileError, asyncpg.FeatureNotSupportedError) as error:
        raise CocodeError(
            f"PostgreSQL {connection.get_server_version().major} at {_place(url)} does not have "
            "the pgvector extension. Install pgvector for that version. Homebrew's package "
            "supports PostgreSQL 18 and newer."
        ) from error
    except asyncpg.InsufficientPrivilegeError as error:
        raise CocodeError(
            f"The database user cannot set up {_place(url)}: {error}. Ask an administrator to run "
            "CREATE EXTENSION vector, and to allow creating schemas."
        ) from error
    finally:
        await connection.close()
    return await asyncpg.create_pool(url, min_size=0, max_size=8, init=register_vector)


async def forget_unused_vectors(pool: asyncpg.Pool, days: int = 90) -> None:
    """Keep the vector cache from growing without end."""
    await pool.execute(
        "DELETE FROM cocode.embedding_cache WHERE used_on < current_date - $1::int", days
    )


def _place(url: str) -> str:
    """Where the database is, without the password."""
    parts = urlsplit(url)
    return f"{parts.hostname or 'the local socket'}:{parts.port or 5432}{parts.path}"


def _connection_error(url: str, error: Exception) -> CocodeError:
    place = _place(url)
    if isinstance(error, asyncpg.InvalidCatalogNameError):
        name = urlsplit(url).path.lstrip("/")
        return CocodeError(f"There is no database at {place}. Create it with: createdb {name}")
    if isinstance(error, asyncpg.InvalidAuthorizationSpecificationError):
        return CocodeError(
            f"PostgreSQL at {place} refused the login. Check COCOINDEX_DATABASE_URL."
        )
    if isinstance(error, OSError):
        start = (
            " Start it with: brew services start postgresql@18" if sys.platform == "darwin" else ""
        )
        return CocodeError(f"PostgreSQL is not running at {place}.{start}")
    return CocodeError(f"Could not connect to PostgreSQL at {place}: {error}")
