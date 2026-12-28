"""PostgreSQL: connecting, the tables all indexes share, and names for the rest."""

from __future__ import annotations

import errno
import hashlib
import re
import struct
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import asyncpg

from .config import CocodeError

_SETUP_LOCK = 0x636F636F  # any fixed number: stops two sessions creating the tables at once
_SETUP_VERSION = "1"  # raise when the statements below change. They run again on every database

# Seconds. Over a network, a database can fall silent without closing its connections
_PATIENCE = 60

_SETUP = r"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS cocode;

-- One row per index. The fingerprint names the model and format it was built with, and state_id
-- ties it to CocoIndex's records on disk. If either differs, it is rebuilt. The listing stands for
-- the files that are in it, and is missing if there is more to do. Revision 0 means that an update
-- is running or was interrupted. Other revisions are never used twice.
CREATE SEQUENCE IF NOT EXISTS cocode.revisions;
CREATE TABLE IF NOT EXISTS cocode.indexes (
    schema_name text PRIMARY KEY,
    path text NOT NULL,
    fingerprint text NOT NULL,
    state_id text NOT NULL,
    revision bigint NOT NULL DEFAULT 0,
    files integer NOT NULL DEFAULT 0,
    chunks integer NOT NULL DEFAULT 0,
    listing bytea,
    used_at timestamptz NOT NULL DEFAULT now()
);

-- getUserById_v2 -> get User By Id v 2. Used for both the index and the question.
CREATE OR REPLACE FUNCTION cocode.split_identifiers(source text) RETURNS text
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE
RETURN regexp_replace(regexp_replace(regexp_replace(regexp_replace(source,
    '([a-z])([A-Z])', '\1 \2', 'g'),
    '([A-Z]+)([A-Z][a-z])', '\1 \2', 'g'),
    '([[:alpha:]])([0-9])', '\1 \2', 'g'),
    '[^[:alnum:]]+', ' ', 'g');

CREATE TABLE IF NOT EXISTS cocode.embedding_cache (
    key bytea PRIMARY KEY,
    embedding halfvec NOT NULL,
    used_on date NOT NULL DEFAULT current_date
);
CREATE INDEX IF NOT EXISTS embedding_cache_used_on ON cocode.embedding_cache (used_on);
"""


def halfvec(numbers: Sequence[float]) -> bytes:
    """A vector as PostgreSQL stores it, with 2 bytes per number.

    As text it would be 10 times as long, and writing that took most of the time of an index.
    """
    return struct.pack(f">2H{len(numbers)}e", len(numbers), 0, *numbers)


def schema_name(root: Path, computer: str) -> str:
    """A readable schema name, within PostgreSQL's 63-byte limit.

    Computers that share a database may each have a project at the same path.
    """
    slug = re.sub(r"[^a-z0-9]+", "_", root.name.lower()).strip("_")[:40] or "repo"
    digest = hashlib.sha256(f"{computer}\0{root}".encode(errors="replace")).hexdigest()
    return f"cocode_{slug}_{digest[:10]}"


async def connect(url: str) -> asyncpg.Pool:
    """Open a pool. Fails at once if the database cannot be used, and says how to fix that."""
    return await asyncpg.create_pool(
        url,
        min_size=1,
        max_size=8,
        command_timeout=_PATIENCE,
        connect=open_connection,
        init=_prepare_connection,
    )


async def open_connection(url: str, **options: Any) -> asyncpg.Connection:
    """Connect without preparing anything. Errors say how to fix the problem."""
    try:
        return await asyncpg.connect(url, timeout=10, **options)
    except (OSError, asyncpg.PostgresError, asyncpg.InterfaceError, ValueError) as error:
        raise _connection_error(url, error) from error


async def _prepare_connection(connection: asyncpg.Connection) -> None:
    """Create the shared tables if they are missing, and teach the connection about vectors.

    They can also go missing later, when somebody replaces the database under a running server.
    """
    done = "SELECT obj_description(to_regnamespace('cocode')::oid, 'pg_namespace')"
    if await connection.fetchval(done) != _SETUP_VERSION:
        await connection.execute("SELECT pg_advisory_lock($1)", _SETUP_LOCK)
        try:
            await connection.execute(_SETUP)
            await connection.execute(f"COMMENT ON SCHEMA cocode IS '{_SETUP_VERSION}'")
        except asyncpg.UndefinedObjectError as error:
            raise CocodeError(
                "The database has a version of pgvector that is too old. Version 0.7 or newer is "
                "needed. After an upgrade, run: ALTER EXTENSION vector UPDATE"
            ) from error
        except (asyncpg.UndefinedFileError, asyncpg.FeatureNotSupportedError) as error:
            raise CocodeError(
                f"PostgreSQL {connection.get_server_version().major} does not have the pgvector "
                "extension. Install pgvector for that version. Homebrew's package supports "
                "PostgreSQL 18 and newer."
            ) from error
        except asyncpg.InsufficientPrivilegeError as error:
            raise CocodeError(
                f"The database user may not set up the database: {error}. Ask an administrator to "
                "run CREATE EXTENSION vector, and to allow creating schemas."
            ) from error
        finally:
            await connection.execute("SELECT pg_advisory_unlock($1)", _SETUP_LOCK)
    # Hosted databases often keep extensions in a schema of their own
    schema = await connection.fetchval(
        "SELECT nspname FROM pg_extension JOIN pg_namespace ON pg_namespace.oid = extnamespace "
        "WHERE extname = 'vector'"
    )
    await connection.set_type_codec(  # vectors come from halfvec() above
        "halfvec", schema=schema, encoder=bytes, decoder=bytes, format="binary"
    )


async def forget_unused_vectors(pool: asyncpg.Pool, days: int = 90) -> None:
    """Keep the vector cache from growing without end."""
    await pool.execute(
        """
        DELETE FROM cocode.embedding_cache WHERE key IN (
            SELECT key FROM cocode.embedding_cache WHERE used_on < current_date - $1::int
            FOR UPDATE SKIP LOCKED  -- another session may be doing the same
        )
        """,
        days,
    )


def _place(url: str) -> str:
    """Where the database is, without the user and password."""
    address = re.sub(r"//.*@", "//", url)  # up to the last @, because passwords may contain any
    try:
        parts = urlsplit(address)
        return f"{parts.hostname or 'the local socket'}:{parts.port or 5432}{parts.path}"
    except ValueError:
        return "the address in COCOINDEX_DATABASE_URL"


def _connection_error(url: str, error: Exception) -> CocodeError:
    place = _place(url)
    if isinstance(error, asyncpg.InvalidCatalogNameError):
        name = place.rpartition("/")[2]
        return CocodeError(f"There is no database at {place}. Create it with: createdb {name}")
    if isinstance(error, asyncpg.InvalidAuthorizationSpecificationError):
        return CocodeError(
            f"PostgreSQL at {place} refused the login. Check COCOINDEX_DATABASE_URL."
        )
    refused = f"[Errno {errno.ECONNREFUSED}]"  # one error stands for all addresses of a host
    # A missing socket has no file name, unlike a missing certificate
    missing = isinstance(error, FileNotFoundError) and not error.filename
    if missing or isinstance(error, ConnectionRefusedError) or refused in str(error):
        start = (
            " Start it with: brew services start postgresql@18" if sys.platform == "darwin" else ""
        )
        return CocodeError(f"PostgreSQL is not running at {place}.{start}")
    if isinstance(error, ValueError) and not isinstance(error, OSError):  # may quote the password
        return CocodeError(
            "COCOINDEX_DATABASE_URL is not a valid address. It looks like "
            "postgresql://user:password@host:5432/cocode, where characters such as / # @ in a "
            "password are written as %2F %23 %40."
        )
    return CocodeError(
        f"Could not connect to PostgreSQL at {place}: {str(error) or type(error).__name__}"
    )
