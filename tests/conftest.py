"""Shared test setup: a throwaway PostgreSQL server and a fake embedding model."""

import asyncio
import hashlib
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import asyncpg
import pytest

from cocode_mcp import db
from cocode_mcp.config import CocodeError, Settings
from cocode_mcp.db import halfvec
from cocode_mcp.embeddings import LastingError
from cocode_mcp.indexing import Indexer


def _postgres_with_pgvector() -> Path | None:
    """The bin folder of a local PostgreSQL that can load pgvector."""
    candidates = [Path(p).parent for p in [shutil.which("pg_config")] if p]
    candidates += sorted(Path("/opt/homebrew/opt").glob("postgresql@*/bin"), reverse=True)
    candidates += sorted(Path("/usr/lib/postgresql").glob("*/bin"), reverse=True)
    for folder in candidates:
        if (folder / "initdb").exists():
            share = subprocess.check_output([folder / "pg_config", "--sharedir"], text=True).strip()
            if Path(share, "extension", "vector.control").exists():
                return folder
    return None


@pytest.fixture(scope="session")
def postgres_server():
    """Address of a server for tests. Nothing here touches existing databases."""
    if url := os.environ.get("COCODE_TEST_DATABASE_URL"):
        yield url
        return
    folder = _postgres_with_pgvector()
    if folder is None:
        pytest.skip("needs PostgreSQL with pgvector, or COCODE_TEST_DATABASE_URL")
    # Socket paths may not exceed about 100 characters, so avoid pytest's long temp folders
    home = Path(tempfile.mkdtemp(prefix="cocode-", dir="/tmp"))
    options = f"-k {home} -c listen_addresses='' -c fsync=off -c synchronous_commit=off"
    quiet = {"check": True, "stdout": subprocess.DEVNULL}
    try:
        subprocess.run(
            [folder / "initdb", "-D", home / "data", "-U", "postgres", "-E", "UTF8", "--no-sync"],
            **quiet,
        )
        start = ["-D", home / "data", "-l", home / "log", "-w", "-o", options, "start"]
        subprocess.run([folder / "pg_ctl", *start], **quiet)
        yield f"postgresql://postgres@/postgres?host={home}"
    finally:
        subprocess.run(
            [folder / "pg_ctl", "-D", home / "data", "-m", "immediate", "stop"],
            stdout=subprocess.DEVNULL,
        )
        shutil.rmtree(home, ignore_errors=True)


@pytest.fixture
async def database_url(postgres_server):
    """A new, empty database."""
    name = f"test_{os.urandom(6).hex()}"
    admin = await asyncpg.connect(postgres_server)
    await admin.execute(f"CREATE DATABASE {name}")
    yield re.sub(r"(?<=/)\w+(?=(\?|$))", name, postgres_server)
    await admin.execute(f"DROP DATABASE {name} WITH (FORCE)")
    await admin.close()


class FakeEmbedder:
    """Texts that share words get similar vectors. Counts what would have been paid for."""

    def __init__(self, identity: str = "fake:1", dimensions: int = 64) -> None:
        self.identity = identity
        self.dimensions = dimensions
        self.failure = None
        self.trouble = ""
        self.sent: list[str] = []
        self.requests = 0
        self.break_on = ""  # text that brings the provider down
        self.refuse = ""  # text that it does not accept
        self.offline = False  # for questions
        self.delay = 0.0

    def document(self, title: str, text: str) -> str:
        return f"{title}\n{text}"

    def begin(self, *, proven):
        self.failure = None

    def batches(self, texts):
        return [list(texts[i : i + 100]) for i in range(0, len(texts), 100)]

    async def documents(self, texts):
        self.requests += 1
        await asyncio.sleep(self.delay)
        if self.break_on and any(self.break_on in text for text in texts):
            raise LastingError("the fake provider is down")
        if self.refuse and any(self.refuse in text for text in texts):
            raise CocodeError("the fake provider refuses a text")
        self.sent += texts
        return [self._vector(text) for text in texts]

    async def query(self, text):
        if self.offline:
            raise CocodeError("The fake provider is offline.")
        return self._vector(text)

    async def close(self):
        pass

    def _vector(self, text: str):
        numbers = [1e-3] * self.dimensions
        for word in re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower()):
            numbers[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions] += 1
        length = math.hypot(*numbers)
        return halfvec([number / length for number in numbers])


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def settings(tmp_path, database_url):
    return Settings(database_url=database_url, home=tmp_path / "home")


@pytest.fixture
async def pool(database_url):
    pool = await db.connect(database_url)
    yield pool
    await pool.close()


@pytest.fixture
async def indexer(settings, pool, embedder):
    indexer = Indexer(settings, pool, embedder)
    yield indexer
    await indexer.close()


@pytest.fixture
def repo(tmp_path):
    """A small project."""
    root = tmp_path / "shop"
    files = {
        "app/billing.py": "from app import db\n\n\ndef total_price(items):\n    return sum(items)\n",
        "app/db.py": "def connect_database(url):\n    return open(url)\n",
        "README.md": "# Shop\n\nHow to install the shop.\n",
        ".gitignore": "secret/\n",
        "secret/key.py": "API_KEY_THAT_MUST_NOT_BE_INDEXED = 1\n",
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root
