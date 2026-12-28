"""Keeps one index per project up to date, across all sessions that share it.

Each project has its own PostgreSQL schema. CocoIndex's records about it live in a folder under the
cocode home directory. If the two do not belong together, the index is rebuilt.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib
import logging
import os
import shutil
import sys
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import asyncpg

from .config import CocodeError, Settings
from .db import open_connection, schema_name
from .embeddings import Embedder, VectorCache
from .files import Stamp, list_files

if TYPE_CHECKING:
    from .pipeline import Run

if sys.platform != "win32":
    import fcntl

logger = logging.getLogger(__name__)

# Raise it when a change in parsing.py or chunking.py should rebuild existing indexes. Unchanged
# pieces come from the vector cache, so rebuilding is cheap
CHUNKING_VERSION = 2
INDEX_VERSION = 2  # raise it when the tables below change

# Seconds to wait for another session. It usually only looks for changes, or indexes a few edits
_LOCK_PATIENCE = 3.0
_LOCK_ROUND = 30.0  # those who wait for a first index ask again this often
_COUNTING = 5.0  # seconds, for a small query while an agent is waiting

Report = Callable[[str], Awaitable[None]]

# The search column is computed by PostgreSQL, so it can never disagree with the content.
# There is no index on the vectors: comparing a question with all of them is exact, and takes 25 ms
# for 43,000 chunks. An HNSW index would save 20 ms and need a minute to build. Keeping the vectors
# inside the rows (storage main) halves the time.
_TABLES = """
CREATE SCHEMA "{schema}";
CREATE TABLE "{schema}".files (
    path text PRIMARY KEY,
    imports text[] NOT NULL,
    pieces integer NOT NULL
);
CREATE TABLE "{schema}".chunks (
    id bigint PRIMARY KEY,
    path text NOT NULL,
    language text NOT NULL,
    category text NOT NULL,
    kind text NOT NULL,
    symbol text NOT NULL,
    signature text NOT NULL,
    start_line integer NOT NULL,
    end_line integer NOT NULL,
    content text NOT NULL,
    embedding halfvec({dimensions}) NOT NULL,
    search tsvector NOT NULL GENERATED ALWAYS AS (
        setweight(to_tsvector('english', symbol || ' ' || cocode.split_identifiers(symbol)), 'A') ||
        setweight(to_tsvector('english', cocode.split_identifiers(path)), 'B') ||
        to_tsvector('english', content || ' ' || cocode.split_identifiers(content))
    ) STORED
);
ALTER TABLE "{schema}".chunks ALTER COLUMN embedding SET STORAGE MAIN;
CREATE INDEX chunks_search ON "{schema}".chunks USING gin (search);
CREATE INDEX chunks_path ON "{schema}".chunks (path);
"""


@dataclass(frozen=True)
class IndexStatus:
    """The state of one index. A new revision means the content changed."""

    schema: str
    root: Path
    revision: int
    files: int
    chunks: int
    note: str = ""  # why results may be incomplete, for the agent
    listing: bytes | None = None  # stands for the files in it. None if there is more to do


@dataclass
class _Project:
    root: Path
    schema: str
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    started_at: float = 0.0
    status: IndexStatus | None = None
    run: Run | None = None  # the update that is running now

    @property
    def done(self) -> int:
        """Files that the running update has handled."""
        return self.run.done if self.run else 0


class Indexer:
    """Creates, updates and removes indexes."""

    def __init__(self, settings: Settings, pool: asyncpg.Pool, embedder: Embedder) -> None:
        self._settings = settings
        self._pool = pool
        self._embedder = embedder
        self._vectors = VectorCache(pool, embedder)
        self._computer = _computer_id(settings.home)
        self._projects: dict[Path, _Project] = {}
        self._tasks: set[asyncio.Task[IndexStatus]] = set()
        self._fingerprint = "|".join(
            (f"{INDEX_VERSION}.{CHUNKING_VERSION}", embedder.identity, str(settings.chunk_chars))
        )

    async def refresh(
        self, path: str | Path, report: Report | None = None, patience: float = 50.0
    ) -> IndexStatus:
        """Bring the index up to date with the files as they are now.

        Waits up to `patience` seconds. A first index of a large project can take longer; it
        then carries on in the background, and the status describes what is searchable so far.
        """
        project = self._project(path)
        task = asyncio.create_task(self._refresh(project, time.monotonic()))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        # The task is never cancelled from here: if the client gives up, the work is still kept
        deadline = time.monotonic() + patience
        while not task.done():
            await asyncio.wait({task}, timeout=min(1.0, max(0.0, deadline - time.monotonic())))
            if not task.done():
                if report:
                    await report(f"Indexing {project.root.name}: {project.done} files done")
                if time.monotonic() >= deadline:
                    return await self._partial(project)
        return task.result()

    async def clear(self, path: str | Path) -> bool:
        """Remove an index. Returns whether there was one."""
        project = self._project(path)
        busy = CocodeError("This index is being updated. Try again when that is finished.")
        if project.lock.locked():
            raise busy
        async with project.lock, self._exclusive(project, _LOCK_PATIENCE) as mine:
            if not mine:
                raise busy
            project.status = None
            return await self._drop(project)

    async def forget_old_projects(self) -> None:
        """Remove indexes that nobody needs any more. Another search would rebuild them for free.

        That is after a day if the folder is gone, such as a finished worktree, and after a month
        without use for all others, such as those of containers that no longer exist.
        """
        rows = await self._pool.fetch(
            "SELECT schema_name, path, used_at < now() - interval '30 days' AS unused "
            "FROM cocode.indexes WHERE used_at < now() - interval '1 day'"
        )
        for row in rows:
            project = _Project(Path(row["path"]), row["schema_name"])
            if row["unused"] or self._is_gone(project):
                async with self._exclusive(project, 0.01) as mine:
                    if mine:
                        await self._drop(project)

    @property
    def busy(self) -> bool:
        """Whether an update is running, even if nobody is waiting for it any more."""
        return bool(self._tasks)

    def _is_gone(self, project: _Project) -> bool:
        # Other computers may share the database. Only this one's records are kept in its folder
        return os.path.exists(self._folder(project)) and not os.path.lexists(project.root)

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def _project(self, path: str | Path) -> _Project:
        root = Path(path).expanduser().resolve()
        if not os.path.isdir(root):
            raise CocodeError(f"There is no directory at {root}, or it cannot be read.")
        root = _as_spelled_on_disk(root)
        home = Path.home().resolve()
        if root == Path(root.anchor) or (home.is_dir() and root.samefile(home)):
            raise CocodeError(f"{root} is not a project. Pass the folder of the project to search.")
        schema = schema_name(root, self._computer)
        return self._projects.setdefault(root, _Project(root, schema))

    async def _list(self, project: _Project) -> tuple[dict[str, Stamp], bytes]:
        """The files of a project, and a fingerprint that changes when any of them does."""

        def look() -> tuple[dict[str, Stamp], bytes]:
            files = list_files(project.root, self._settings.max_file_bytes)
            return files, hashlib.sha256(repr(sorted(files.items())).encode()).digest()

        return await asyncio.to_thread(look)

    async def _refresh(self, project: _Project, asked_at: float) -> IndexStatus:
        async with project.lock:
            if project.status and project.started_at >= asked_at:
                return project.status  # an update that began after this request already finished
            started_at = time.monotonic()
            stored = await self._stored(project)
            files, listing = await self._list(project)
            if stored and stored.listing == listing:
                # CocoIndex would find nothing to do, but would have to be loaded to say so
                await self._pool.execute(
                    "UPDATE cocode.indexes SET used_at = now() "
                    "WHERE schema_name = $1 AND used_at < now() - interval '1 hour'",
                    project.schema,
                )
                project.status, project.started_at = stored, started_at
                return stored
            usable = stored if stored and stored.chunks else None
            async with self._exclusive(project, _LOCK_PATIENCE if usable else None) as mine:
                if usable and not mine:
                    return replace(
                        usable,
                        note="Another session is updating this index, so the latest edits may be "
                        "missing.",
                    )
                if await self._stored(project) != stored:  # another session was faster
                    files, listing = await self._list(project)
                await self._prepare(project)
                project.status = await self._update(project, files, listing)
                project.started_at = started_at
            return project.status

    @contextlib.asynccontextmanager
    async def _exclusive(self, project: _Project, wait: float | None) -> AsyncIterator[bool]:
        """Hold the right to change an index, across all processes on this database.

        Gives False if another session still has it after `wait` seconds. None waits for ever.
        """
        digest = hashlib.sha256(project.schema.encode()).digest()
        key = int.from_bytes(digest[:8], "big", signed=True)
        # Not from the pool: if enough updates held one of its connections each, none would be
        # left for the work itself. The lock ends with the connection, even if this process dies
        connection = await open_connection(self._settings.database_url)
        try:
            # It says nothing for minutes while an index is built, and must not be dropped for that
            await connection.execute(
                "SET idle_session_timeout = 0; SET tcp_keepalives_idle = 60; "
                f"SET lock_timeout = {round((wait or _LOCK_ROUND) * 1000)}"
            )
            held = False
            while not held:
                try:
                    # The answer comes in time, unless the network is down
                    await connection.execute(
                        "SELECT pg_advisory_lock($1)", key, timeout=_LOCK_ROUND * 2
                    )
                    held = True
                except asyncpg.LockNotAvailableError:
                    if wait is not None:
                        break
            yield held
        finally:
            with contextlib.suppress(TimeoutError):
                await connection.close(timeout=5)

    async def _prepare(self, project: _Project) -> None:
        """Start over if CocoIndex's records do not match the database."""
        folder = self._folder(project)
        id_file = folder / "id"
        state = await self._pool.fetchval(
            "SELECT state_id FROM cocode.indexes WHERE schema_name = $1 AND fingerprint = $2 "
            "AND to_regclass(format('%I.chunks', schema_name)) IS NOT NULL",
            project.schema,
            self._fingerprint,
        )
        if state and id_file.exists() and state == id_file.read_text():
            return
        await self._drop(project)
        folder.mkdir(parents=True)
        on_disk = uuid.uuid4().hex
        id_file.write_text(on_disk)
        async with self._pool.acquire() as connection, connection.transaction():
            await connection.execute(
                _TABLES.format(schema=project.schema, dimensions=self._embedder.dimensions)
            )
            await connection.execute(
                "INSERT INTO cocode.indexes (schema_name, path, fingerprint, state_id) "
                "VALUES ($1, $2, $3, $4)",
                project.schema,
                str(project.root),
                self._fingerprint,
                on_disk,
            )

    async def _update(
        self, project: _Project, files: dict[str, Stamp], listing: bytes
    ) -> IndexStatus:
        """Run CocoIndex once and record the result."""
        pipeline = await asyncio.to_thread(importlib.import_module, "cocode_mcp.pipeline")
        before = await self._stored(project)
        # If this process dies now, revision 0 tells the next one that the numbers are out of date
        await self._pool.execute(
            "UPDATE cocode.indexes SET revision = 0, listing = NULL WHERE schema_name = $1",
            project.schema,
        )
        self._embedder.begin(proven=bool(before and before.chunks))
        run = project.run = pipeline.Run(
            root=project.root,
            schema=project.schema,
            pool=self._pool,
            embedder=self._embedder,
            vectors=self._vectors,
            max_chars=self._settings.chunk_chars,
        )
        try:
            await pipeline.update(run, files, self._folder(project) / "cocoindex")
        finally:
            project.run = None
        # A new number makes other sessions check the files again, so it has to mean something
        same = before.revision if before and not run.changed else 0
        await self._pool.execute(
            f"""
            UPDATE cocode.indexes SET
                revision = CASE WHEN $2 > 0 THEN $2 ELSE nextval('cocode.revisions') END,
                (files, chunks) = (
                    SELECT count(*), coalesce(sum(pieces), 0) FROM "{project.schema}".files
                ),
                listing = $3,
                used_at = now()
            WHERE schema_name = $1
            """,
            project.schema,
            same,
            listing if run.complete else None,  # so that the rest is tried again
        )
        status = await self._stored(project)
        assert status
        if not run.failures:
            return status
        first = run.failures[0]
        logger.warning("%d files failed in %s", len(run.failures), project.root, exc_info=first)
        if not status.chunks:
            raise (
                first
                if isinstance(first, CocodeError)
                else CocodeError(f"Indexing failed: {first}")
            )
        return replace(status, note=f"{len(run.failures)} files could not be updated: {first}")

    async def _stored(self, project: _Project) -> IndexStatus | None:
        """The last recorded state, if it was built with the current model and format."""
        row = await self._pool.fetchrow(
            "SELECT revision, files, chunks, listing FROM cocode.indexes "
            "WHERE schema_name = $1 AND fingerprint = $2 "
            "AND to_regclass(format('%I.chunks', schema_name)) IS NOT NULL",
            project.schema,
            self._fingerprint,
        )
        return IndexStatus(project.schema, project.root, **row) if row else None

    async def _partial(self, project: _Project) -> IndexStatus:
        """What can be searched while a long update is still running."""
        note = f"Still indexing ({project.done} files done), so results are incomplete. "
        if self._embedder.trouble:
            note += f"It is slow because {self._embedder.trouble}. "
        note += "Ask again in a minute."
        try:
            files, chunks = await self._pool.fetchrow(
                f"""
                SELECT count(*), coalesce(sum(pieces), 0) FROM "{project.schema}".files
                -- Another session may be at work with a model whose vectors mean nothing to us
                WHERE EXISTS (
                    SELECT FROM cocode.indexes WHERE schema_name = $1 AND fingerprint = $2
                )
                """,
                project.schema,
                self._fingerprint,
                timeout=_COUNTING,  # it may be the database that takes so long
            )
        except asyncpg.UndefinedTableError:  # it has only just begun
            files, chunks = 0, 0
        return IndexStatus(project.schema, project.root, 0, files, chunks, note)

    async def _drop(self, project: _Project) -> bool:
        # All or nothing: a record without its tables would keep the index from being rebuilt
        async with self._pool.acquire() as connection, connection.transaction():
            removed = await connection.fetchval(
                "DELETE FROM cocode.indexes WHERE schema_name = $1 RETURNING true", project.schema
            )
            await connection.execute(f'DROP SCHEMA IF EXISTS "{project.schema}" CASCADE')
        shutil.rmtree(self._folder(project), ignore_errors=True)
        return bool(removed)

    def _folder(self, project: _Project) -> Path:
        return self._settings.home / "state" / project.schema


def _as_spelled_on_disk(folder: Path) -> Path:
    """On macOS, 'dev' and 'Dev' are usually the same folder. It should have one index."""
    if sys.platform != "darwin":
        return folder
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        name = fcntl.fcntl(descriptor, fcntl.F_GETPATH, bytes(1024))
    finally:
        os.close(descriptor)
    return Path(os.fsdecode(name.rstrip(b"\0")))


def _computer_id(home: Path) -> str:
    """Tells apart the computers that share a database. Kept beside CocoIndex's records."""
    file = home / "id"
    if not file.exists():
        home.mkdir(parents=True, exist_ok=True)
        draft = home / f"id-{uuid.uuid4().hex}"
        draft.write_text(uuid.uuid4().hex)
        try:
            os.link(draft, file)
        except FileExistsError:  # another session was faster
            pass
        except OSError:  # a file system without hard links
            os.replace(draft, file)
        draft.unlink(missing_ok=True)
    return file.read_text()
