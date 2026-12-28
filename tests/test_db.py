"""Connecting to PostgreSQL, and what the user is told when it does not work."""

import asyncio
import re
import socket
import ssl
from pathlib import Path

import asyncpg
import pytest

from cocode_mcp import db
from cocode_mcp.config import CocodeError, Settings
from cocode_mcp.indexing import Indexer
from cocode_mcp.search import Searcher

from .conftest import FakeEmbedder


async def test_not_running():
    with pytest.raises(CocodeError, match=r"PostgreSQL is not running at localhost:1/cocode"):
        await db.connect("postgresql://localhost:1/cocode")


async def test_missing_database(database_url):
    with pytest.raises(CocodeError, match=r"Create it with: createdb test_\w+_absent"):
        await db.connect(re.sub(r"(test_\w+)", r"\1_absent", database_url))


@pytest.mark.parametrize("password", ["hunter2", "hun/ter2", "hun#ter2", "hun@ter2", "hun?ter2"])
async def test_the_password_is_never_shown(password):
    with pytest.raises(CocodeError) as error:
        await db.connect(f"postgresql://me:{password}@localhost:1/cocode")
    assert "ter2" not in str(error.value)


@pytest.mark.parametrize(
    ("cause", "message"),
    [
        (socket.gaierror(8, "name not known"), "Could not connect .* at db:5432/x: .*not known"),
        (ssl.SSLError(1, "certificate verify failed"), "Could not connect .*certificate verify"),
        (TimeoutError(), "Could not connect .*TimeoutError"),
        (ConnectionRefusedError(), "PostgreSQL is not running at db:5432/x"),
        (FileNotFoundError(2, "No such file"), "PostgreSQL is not running at db:5432/x"),
        (FileNotFoundError(2, "No such file", "ca.crt"), "Could not connect .*'ca.crt'"),
    ],
)
async def test_the_cause_is_named(monkeypatch, cause, message):
    async def connect(*_, **__):
        raise cause

    monkeypatch.setattr("cocode_mcp.db.asyncpg.connect", connect)
    with pytest.raises(CocodeError, match=message):
        await db.connect("postgresql://db/x")


async def test_extensions_in_a_schema_of_their_own(database_url, tmp_path):
    """As on Supabase."""
    name = re.search(r"test_\w+", database_url)[0]
    connection = await asyncpg.connect(database_url)
    await connection.execute(
        "CREATE SCHEMA extensions; CREATE EXTENSION vector SCHEMA extensions;"
        f"ALTER DATABASE {name} SET search_path = public, extensions"
    )
    await connection.close()
    settings = Settings(database_url=database_url, home=tmp_path / "home")
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "a.py").write_text("def total_price():\n    return 1\n")
    pool, embedder = await db.connect(database_url), FakeEmbedder()
    indexer = Indexer(settings, pool, embedder)
    status = await indexer.refresh(tmp_path / "project")
    answer = await Searcher(settings, pool, embedder).search(status, "total price")
    assert answer.files[0].path == "a.py"
    await indexer.close()
    await pool.close()


async def test_tables_of_a_later_version_reach_old_databases(pool, database_url, monkeypatch):
    monkeypatch.setattr(db, "_SETUP_VERSION", "2")
    monkeypatch.setattr(db, "_SETUP", db._SETUP + "CREATE TABLE cocode.brand_new (x integer);")
    second = await db.connect(database_url)
    assert await second.fetchval("SELECT count(*) FROM cocode.brand_new") == 0
    await second.close()


async def test_an_old_pgvector(database_url, monkeypatch):
    monkeypatch.setattr(db, "_SETUP", "CREATE TABLE x (y no_such_type)")
    with pytest.raises(CocodeError, match="Version 0.7 or newer is needed"):
        await db.connect(database_url)


async def test_a_database_that_is_replaced_under_a_running_server(pool, database_url):
    """What the README tells people to do when they upgrade."""
    name = re.search(r"test_\w+", database_url)[0]
    admin = await asyncpg.connect(re.sub(r"test_\w+", "postgres", database_url))
    await admin.execute(f"DROP DATABASE {name} WITH (FORCE)")
    await admin.execute(f"CREATE DATABASE {name}")
    await admin.close()
    assert await pool.fetchval("SELECT count(*) FROM cocode.indexes") == 0


async def test_sessions_can_start_together(database_url):
    pools = await asyncio.gather(*(db.connect(database_url) for _ in range(6)))
    await asyncio.gather(*(pool.close() for pool in pools))


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("getUserById", "get User By Id"),
        ("XMLParser", "XML Parser"),
        ("snake_case-and.dots/path", "snake case and dots path"),
        ("sha256", "sha 256"),
        ("naïveÉcole", "naïveÉcole"),
    ],
)
async def test_identifiers_are_split(pool, source, expected):
    assert await pool.fetchval("SELECT cocode.split_identifiers($1)", source) == expected


def test_schema_names():
    name = db.schema_name(Path("/work/My Repo (old)"), "computer")
    assert name.startswith("cocode_my_repo_old_")
    assert name != db.schema_name(Path("/old/My Repo (old)"), "computer")
    assert name != db.schema_name(Path("/work/My Repo (old)"), "another computer")
    assert len(db.schema_name(Path("/work/" + "long" * 50), "computer")) <= 63
