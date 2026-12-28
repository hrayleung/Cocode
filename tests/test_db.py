"""Connecting to PostgreSQL, and what the user is told when it does not work."""

import asyncio
import re
from pathlib import Path

import pytest

from cocode_mcp import db
from cocode_mcp.config import CocodeError


async def test_not_running():
    with pytest.raises(CocodeError, match=r"PostgreSQL is not running at localhost:1/cocode"):
        await db.connect("postgresql://localhost:1/cocode")


async def test_missing_database(database_url):
    with pytest.raises(CocodeError, match=r"Create it with: createdb test_\w+_absent"):
        await db.connect(re.sub(r"(test_\w+)", r"\1_absent", database_url))


async def test_the_password_is_never_shown():
    with pytest.raises(CocodeError) as error:
        await db.connect("postgresql://me:hunter2@localhost:1/cocode")
    assert "hunter2" not in str(error.value)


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
    name = db.schema_name(Path("/work/My Repo (old)"))
    assert name.startswith("cocode_my_repo_old_")
    assert db.schema_name(Path("/a/x")) != db.schema_name(Path("/b/x"))
    assert len(db.schema_name(Path("/work/" + "long" * 50))) <= 63
