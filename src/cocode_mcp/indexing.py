"""Keeps one index per repository up to date. The only module that runs CocoIndex.

CocoIndex compares the repository with what it saw last time and touches only what changed,
including files that were deleted or renamed. Its records live in a folder under the cocode home
directory; the index itself lives in one PostgreSQL schema per repository.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import shutil
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import asyncpg
import cocoindex as coco
import numpy as np
from cocoindex.connectors import localfs, postgres
from cocoindex.resources.schema import VectorSchema
from numpy.typing import NDArray

from .chunking import CHUNKING_VERSION, chunk_file
from .config import CocodeError, Settings
from .db import schema_name
from .embeddings import Embedder, VectorCache
from .files import LANGUAGES, RepoMatcher, categorize_file, get_language_from_file
from .parsing import extract_imports_ast

logger = logging.getLogger(__name__)

INDEX_VERSION = 1  # raise when the tables below change

Report = Callable[[int, str], Awaitable[None]]

ROOT = coco.ContextKey[Path]("cocode/root")
POSTGRES = coco.ContextKey[asyncpg.Pool]("cocode/postgres")
EMBEDDER = coco.ContextKey[Embedder]("cocode/embedder")
VECTORS = coco.ContextKey[VectorCache]("cocode/vectors")
FAILURES = coco.ContextKey[list[BaseException]]("cocode/failures")


# --- What CocoIndex runs ----------------------------------------------------------------------


@dataclass
class ChunkRow:
    id: int
    path: str
    language: str
    category: str
    kind: str
    symbol: str
    signature: str
    start_line: int
    end_line: int
    content: str
    embedding: NDArray[np.float32]


@dataclass
class FileRow:
    path: str
    language: str
    category: str
    imports: list[str]


# The search column is computed by PostgreSQL, so it can never disagree with the content.
# There is no index on the vectors: comparing a question with all of them is exact, and takes 25 ms
# for 43,000 chunks. An HNSW index would save 20 ms and need a minute to build. Keeping the vectors
# inside the rows (storage main) halves the time.
_TABLE_SETUP = """
ALTER TABLE "{schema}".chunks ALTER COLUMN embedding SET STORAGE MAIN;
ALTER TABLE "{schema}".chunks ADD COLUMN IF NOT EXISTS search tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('english', symbol || ' ' || cocode.split_identifiers(symbol)), 'A') ||
    setweight(to_tsvector('english', cocode.split_identifiers(path)), 'B') ||
    to_tsvector('english', content || ' ' || cocode.split_identifiers(content))
) STORED;
CREATE INDEX IF NOT EXISTS chunks_search ON "{schema}".chunks USING gin (search);
CREATE INDEX IF NOT EXISTS chunks_path ON "{schema}".chunks (path);
"""


@coco.fn.as_async(batching=True, max_batch_size=300, max_in_flight=4)
async def _embed(texts: list[str], vectors: VectorCache) -> list[NDArray[np.float32]]:
    return await vectors.documents(texts)


@coco.fn(memo=True)
async def _index_file(
    file: localfs.File,
    chunks: postgres.TableTarget[ChunkRow],
    files: postgres.TableTarget[FileRow],
    max_chars: int,
) -> None:
    path = file.file_path.path.as_posix()
    text = await file.read_text()
    if "\0" in text:  # binary data behind a source extension, such as .ts video
        return
    language = LANGUAGES[file.file_path.path.suffix.lower()]
    category = categorize_file(path)
    parsed = get_language_from_file(path)
    files.declare_row(
        row=FileRow(path, language, category, extract_imports_ast(text, parsed) if parsed else [])
    )

    pieces = chunk_file(path, text, max_chars)
    embedder, vectors = coco.use_context(EMBEDDER), coco.use_context(VECTORS)
    titles = [f"{path} > {piece.symbol}" if piece.symbol else path for piece in pieces]
    embedded = await asyncio.gather(
        *(
            _embed(embedder.document(title, piece.content), vectors)
            for title, piece in zip(titles, pieces, strict=True)
        )
    )
    seen: dict[tuple[str, str, str], int] = {}
    for piece, vector in zip(pieces, embedded, strict=True):
        # The id depends on the content, not the position, so moving code keeps its row
        identity = (piece.kind, piece.symbol, piece.content)
        seen[identity] = seen.get(identity, 0) + 1
        digest = hashlib.blake2b(
            json.dumps([path, *identity, seen[identity]]).encode(), digest_size=8
        ).digest()
        chunks.declare_row(
            row=ChunkRow(
                id=int.from_bytes(digest, "big", signed=True),
                path=path,
                language=language,
                category="test" if piece.is_test else category,
                kind=piece.kind,
                symbol=piece.symbol,
                signature=piece.signature,
                start_line=piece.start_line,
                end_line=piece.end_line,
                content=piece.content,
                embedding=vector,
            )
        )


@coco.fn
async def _index_repository(
    schema: str, dimensions: int, max_chars: int, max_file_bytes: int
) -> None:
    vector = VectorSchema(dtype=np.dtype(np.float16), size=dimensions)  # stored as halfvec
    chunks = await postgres.mount_table_target(
        POSTGRES,
        "chunks",
        await postgres.TableSchema.from_class(
            ChunkRow, primary_key=["id"], column_overrides={"embedding": vector}
        ),
        pg_schema_name=schema,
    )
    chunks.declare_sql_command_attachment(
        name="setup", setup_sql=_TABLE_SETUP.format(schema=schema)
    )
    files = await postgres.mount_table_target(
        POSTGRES,
        "files",
        await postgres.TableSchema.from_class(FileRow, primary_key=["path"]),
        pg_schema_name=schema,
    )
    failures = coco.use_context(FAILURES)
    walker = localfs.walk_dir(
        ROOT,
        recursive=True,
        path_matcher=RepoMatcher(coco.use_context(ROOT), max_file_bytes),
    )
    async with coco.exception_handler(lambda error, _context: failures.append(error)):
        await coco.mount_each(_index_file, walker.items(), chunks, files, max_chars)


# --- Keeping it fresh -------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexStatus:
    """The state of one index. A new revision means the content changed."""

    schema: str
    root: Path
    revision: int
    files: int
    chunks: int
    note: str = ""  # why results may be incomplete, for the agent


@dataclass
class _Repo:
    root: Path
    schema: str
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    environment: coco.Environment | None = None
    app: coco.App | None = None
    state_id: str = ""
    failures: list[BaseException] = field(default_factory=list)
    started_at: float = 0.0
    status: IndexStatus | None = None
    snapshot: dict[str, tuple[int, int, int]] = field(default_factory=dict)  # what status is for
    done: int = 0  # files handled by the update that is running now

    def close(self) -> None:
        if self.environment:
            self.environment.close()
        self.environment = self.app = None
        self.state_id = ""


class Indexer:
    """Creates, updates and removes indexes."""

    def __init__(self, settings: Settings, pool: asyncpg.Pool, embedder: Embedder) -> None:
        self._settings = settings
        self._pool = pool
        self._embedder = embedder
        self._vectors = VectorCache(pool, embedder)
        self._writer: asyncpg.Pool | None = None  # CocoIndex sends vectors as text, so no codec
        self._repos: dict[Path, _Repo] = {}
        self._tasks: set[asyncio.Task[IndexStatus]] = set()
        self._fingerprint = "|".join(
            (f"{INDEX_VERSION}.{CHUNKING_VERSION}", embedder.identity, str(settings.chunk_chars))
        )

    async def refresh(
        self, path: str | Path, report: Report | None = None, patience: float = 50.0
    ) -> IndexStatus:
        """Bring the index up to date with the files as they are now.

        Waits up to `patience` seconds. A first index of a large repository can take longer; it
        then carries on in the background, and the status describes what is searchable so far.
        """
        repo = self._repo(path)
        task = asyncio.create_task(self._refresh(repo, time.monotonic()))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        # The task is never cancelled from here: if the client gives up, the work is still kept
        deadline = time.monotonic() + patience
        while not task.done():
            await asyncio.wait({task}, timeout=min(1.0, max(0.0, deadline - time.monotonic())))
            if not task.done():
                if report:
                    await report(repo.done, f"Indexing {repo.root.name}: {repo.done} files done")
                if time.monotonic() >= deadline:
                    return await self._partial(repo)
        return task.result()

    async def clear(self, path: str | Path) -> bool:
        """Remove an index. Returns whether there was one."""
        repo = self._repo(path)
        async with repo.lock, self._exclusive(repo, wait=True):
            existed = await self._drop(repo)
            repo.status = None
        return existed

    async def forget_deleted_projects(self) -> None:
        """Remove the indexes of folders that are gone, such as finished worktrees.

        Only those with records on this computer: others may share the database.
        """
        rows = await self._pool.fetch(
            "SELECT schema_name, path FROM cocode.indexes "
            "WHERE updated_at < now() - interval '1 day'"
        )
        for row in rows:
            repo = _Repo(Path(row["path"]), row["schema_name"])
            if self._folder(repo).exists() and not repo.root.exists():
                async with self._exclusive(repo, wait=False) as mine:
                    if mine:
                        await self._drop(repo)

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        for repo in self._repos.values():
            repo.close()
        if self._writer:
            await self._writer.close()

    def _repo(self, path: str | Path) -> _Repo:
        root = Path(path).expanduser().resolve()
        if not root.is_dir():
            raise CocodeError(f"There is no directory at {root}.")
        if root in (Path.home(), Path(root.anchor)):
            raise CocodeError(
                f"{root} is not a repository. Pass the path of the project to search."
            )
        return self._repos.setdefault(root, _Repo(root, schema_name(root)))

    async def _refresh(self, repo: _Repo, asked_at: float) -> IndexStatus:
        async with repo.lock:
            if repo.status and repo.started_at >= asked_at:
                return repo.status  # an update that began after this request has already finished
            started_at = time.monotonic()
            stored = await self._stored(repo)
            matcher = RepoMatcher(repo.root, self._settings.max_file_bytes)
            snapshot = await asyncio.to_thread(matcher.snapshot)
            if stored and stored == repo.status and snapshot == repo.snapshot:
                repo.started_at = started_at
                return stored  # CocoIndex would find nothing to do, but takes longer to say so
            usable = stored if stored and stored.chunks else None
            async with self._exclusive(repo, wait=usable is None) as mine:
                if usable and not mine:
                    return replace(
                        usable,
                        note="Another session is updating this index, so the latest edits may be "
                        "missing.",
                    )
                await self._open(repo)
                changed = await self._update(repo)
                repo.status = await self._record(repo, changed)
                repo.snapshot = snapshot
                repo.started_at = started_at
            return repo.status

    @contextlib.asynccontextmanager
    async def _exclusive(self, repo: _Repo, *, wait: bool) -> AsyncIterator[bool]:
        """Hold the right to change an index, across all processes on this database."""
        key = int.from_bytes(hashlib.sha256(repo.schema.encode()).digest()[:8], "big", signed=True)
        async with self._pool.acquire() as connection:
            held = await connection.fetchval("SELECT pg_try_advisory_lock($1)", key)
            if wait and not held:
                await connection.execute("SELECT pg_advisory_lock($1)", key)
                held = True
            try:
                yield held
            finally:
                if held:
                    await connection.execute("SELECT pg_advisory_unlock($1)", key)

    async def _open(self, repo: _Repo) -> None:
        """Connect to CocoIndex's records, starting over if they do not match the database."""
        folder = self._folder(repo)
        id_file = folder / "id"
        row = await self._pool.fetchrow(
            "SELECT fingerprint, state_id FROM cocode.indexes WHERE schema_name = $1", repo.schema
        )
        on_disk = id_file.read_text() if id_file.exists() else ""
        if not row or row["fingerprint"] != self._fingerprint or row["state_id"] != on_disk:
            await self._drop(repo)
            on_disk = uuid.uuid4().hex
            folder.mkdir(parents=True)
            id_file.write_text(on_disk)
            await self._pool.execute(
                "INSERT INTO cocode.indexes (schema_name, path, fingerprint, state_id) "
                "VALUES ($1, $2, $3, $4)",
                repo.schema,
                str(repo.root),
                self._fingerprint,
                on_disk,
            )
        if repo.app and repo.state_id == on_disk:
            return
        repo.close()  # another session rebuilt the index since we last looked
        if self._writer is None:
            self._writer = await asyncpg.create_pool(
                self._settings.database_url, min_size=0, max_size=6
            )
        context = coco.ContextProvider()
        context.provide(ROOT, repo.root)
        context.provide(POSTGRES, self._writer)
        context.provide(EMBEDDER, self._embedder)
        context.provide(VECTORS, self._vectors)
        context.provide(FAILURES, repo.failures)
        repo.environment = coco.Environment(
            coco.Settings.from_env(db_path=folder / "cocoindex"), context_provider=context
        )
        repo.app = coco.App(
            coco.AppConfig(name="cocode", environment=repo.environment),
            _index_repository,
            repo.schema,
            self._embedder.dimensions,
            self._settings.chunk_chars,
            self._settings.max_file_bytes,
        )
        repo.state_id = on_disk

    async def _update(self, repo: _Repo) -> bool:
        """Run CocoIndex once. Returns whether any file was added, changed or removed."""
        assert repo.app
        repo.failures.clear()
        repo.done = 0
        self._embedder.failure = None
        changed = False
        async for snapshot in repo.app.update().watch():  # raises if the update fails
            stats = snapshot.stats.by_component.get(_index_file.__name__)
            if stats:
                repo.done = stats.num_unchanged + stats.num_adds + stats.num_reprocesses
                changed = bool(stats.num_adds or stats.num_reprocesses or stats.num_deletes)
        return changed

    async def _record(self, repo: _Repo, changed: bool) -> IndexStatus:
        status = None if changed else await self._stored(repo)
        if status is None or not status.revision:
            await self._pool.execute(
                f"""
                UPDATE cocode.indexes SET
                    revision = revision + 1,
                    files = (SELECT count(*) FROM "{repo.schema}".files),
                    chunks = (SELECT count(*) FROM "{repo.schema}".chunks),
                    updated_at = now()
                WHERE schema_name = $1
                """,
                repo.schema,
            )
            status = await self._stored(repo)
            assert status
        if repo.failures:
            first = repo.failures[0]
            logger.warning("%d files failed in %s", len(repo.failures), repo.root, exc_info=first)
            if not status.chunks:
                raise (
                    first
                    if isinstance(first, CocodeError)
                    else CocodeError(f"Indexing failed: {first}")
                )
            count = len(repo.failures)
            return replace(status, note=f"{count} files could not be updated: {first}")
        return status

    async def _stored(self, repo: _Repo) -> IndexStatus | None:
        """The last recorded state, if it was built with the current model and format."""
        row = await self._pool.fetchrow(
            "SELECT revision, files, chunks FROM cocode.indexes "
            "WHERE schema_name = $1 AND fingerprint = $2",
            repo.schema,
            self._fingerprint,
        )
        return IndexStatus(repo.schema, repo.root, *row) if row else None

    async def _partial(self, repo: _Repo) -> IndexStatus:
        """What can be searched while a long update is still running."""
        stored = await self._stored(repo)
        note = (
            f"Still indexing ({repo.done} files done), so results are incomplete. "
            "Ask again in a minute."
        )
        if stored and stored.chunks:
            return replace(stored, note=note)
        ready = await self._pool.fetchval("SELECT to_regclass($1)", f'"{repo.schema}".chunks')
        row = ready and await self._pool.fetchrow(
            f'SELECT count(DISTINCT path), count(*) FROM "{repo.schema}".chunks'
        )
        files, chunks = row or (0, 0)
        return IndexStatus(repo.schema, repo.root, 0, files, chunks, note)

    async def _drop(self, repo: _Repo) -> bool:
        repo.close()
        await self._pool.execute(f'DROP SCHEMA IF EXISTS "{repo.schema}" CASCADE')
        removed = await self._pool.fetchval(
            "DELETE FROM cocode.indexes WHERE schema_name = $1 RETURNING true", repo.schema
        )
        shutil.rmtree(self._folder(repo), ignore_errors=True)
        return bool(removed)

    def _folder(self, repo: _Repo) -> Path:
        return self._settings.home / "state" / repo.schema
