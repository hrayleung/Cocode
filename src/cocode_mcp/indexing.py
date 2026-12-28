"""Keeps one index per project up to date. The only module that runs CocoIndex.

CocoIndex compares the files with what it saw last time and touches only what changed, including
files that were deleted or renamed. Its records live in a folder under the cocode home directory;
the index itself lives in one PostgreSQL schema per project.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import hashlib
import json
import logging
import os
import shutil
import sys
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import asyncpg
import cocoindex as coco
import numpy as np
from cocoindex.connectors import postgres
from cocoindex.resources.schema import VectorSchema
from numpy.typing import NDArray

from .chunking import CHUNKING_VERSION, Chunk, chunk_file
from .config import CocodeError, Settings
from .db import open_connection, schema_name
from .embeddings import Embedder, LastingError, VectorCache
from .files import LANGUAGES, Stamp, categorize_file, get_language_from_file, list_files
from .parsing import extract_imports_ast

if sys.platform != "win32":
    import fcntl

logger = logging.getLogger(__name__)

INDEX_VERSION = 1  # raise when the tables below change

# Seconds to wait for another session. It usually only looks for changes, or indexes a few edits
_LOCK_PATIENCE = 3.0

Report = Callable[[int, str], Awaitable[None]]

ROOT = coco.ContextKey[Path]("cocode/root")
FILES = coco.ContextKey[dict[str, Stamp]]("cocode/files")
POSTGRES = coco.ContextKey[asyncpg.Pool]("cocode/postgres")
EMBEDDER = coco.ContextKey[Embedder]("cocode/embedder")
VECTORS = coco.ContextKey[VectorCache]("cocode/vectors")
FAILURES = coco.ContextKey[list[BaseException]]("cocode/failures")

# Parsing would hold up other questions for seconds if a file is large
_parser = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cocode-parser")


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
    try:
        return await vectors.documents(texts)
    except LastingError:
        raise
    except CocodeError as error:
        # The texts come from many files. Halve the batch until only the culprit's file fails
        raise coco.RetryWithSmallerBatch() from error


def _read(file: Path) -> str | None:
    """The text of a file, or None if there is none. Any other error is worth another try."""
    try:
        data = file.read_bytes()
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):  # changed a moment ago
        return None
    wide = data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    text = data.decode("utf-16" if wide else "utf-8-sig", errors="replace")
    if "\0" in text:  # binary data behind a source extension, such as .ts video
        return None
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _parse(path: str, text: str, max_chars: int) -> tuple[list[Chunk], list[str]]:
    """The pieces and imports of a file."""
    language = get_language_from_file(path)
    imports = extract_imports_ast(text, language) if language else []
    return chunk_file(path, text, max_chars), imports


@coco.fn(memo=True)
async def _index_file(
    file: tuple[str, Stamp],  # CocoIndex runs this again when either of them changes
    chunks: postgres.TableTarget[ChunkRow],
    files: postgres.TableTarget[FileRow],
    max_chars: int,
) -> None:
    path = file[0]
    embedder, vectors, root = (coco.use_context(key) for key in (EMBEDDER, VECTORS, ROOT))
    text = await asyncio.to_thread(_read, root / path)
    if text is None:
        return
    pieces, imports = await asyncio.get_running_loop().run_in_executor(
        _parser, _parse, path, text, max_chars
    )
    language = LANGUAGES[Path(path).suffix.lower()]
    category = categorize_file(path)
    files.declare_row(row=FileRow(path, language, category, imports))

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
async def _index_project(schema: str, dimensions: int, max_chars: int) -> None:
    vector = VectorSchema(dtype=np.dtype(np.float16), size=dimensions)  # stored as halfvec
    chunks = await postgres.mount_table_target(
        POSTGRES,
        "chunks",
        await postgres.TableSchema.from_class(
            ChunkRow, primary_key=["id"], column_overrides={"embedding": vector}
        ),
        pg_schema_name=schema,
    )
    files = await postgres.mount_table_target(
        POSTGRES,
        "files",
        await postgres.TableSchema.from_class(FileRow, primary_key=["path"]),
        pg_schema_name=schema,
    )
    # Not as an attachment of the table: CocoIndex would run it last, and until then nothing could
    # be searched
    pool = coco.use_context(POSTGRES)
    ready = await pool.fetchval(
        "SELECT 1 FROM information_schema.columns "
        "WHERE table_schema = $1 AND table_name = 'chunks' AND column_name = 'search'",
        schema,
    )
    if not ready:
        await pool.execute(_TABLE_SETUP.format(schema=schema))

    failures = coco.use_context(FAILURES)
    listed = coco.use_context(FILES)
    async with coco.exception_handler(lambda error, _context: failures.append(error)):
        await coco.mount_each(
            _index_file,
            [(path, (path, stamp)) for path, stamp in listed.items()],
            chunks,
            files,
            max_chars,
        )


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
class _Project:
    root: Path
    schema: str
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    started_at: float = 0.0
    status: IndexStatus | None = None
    files: dict[str, Stamp] = field(default_factory=dict)  # what the status was recorded for
    done: int = 0  # files handled by the update that is running now


class Indexer:
    """Creates, updates and removes indexes."""

    def __init__(self, settings: Settings, pool: asyncpg.Pool, embedder: Embedder) -> None:
        self._settings = settings
        self._pool = pool
        self._embedder = embedder
        self._vectors = VectorCache(pool, embedder)
        self._writer: asyncpg.Pool | None = None
        self._writer_lock = asyncio.Lock()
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
                    message = f"Indexing {project.root.name}: {project.done} files done"
                    await report(project.done, message)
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
            "SELECT schema_name, path, updated_at < now() - interval '30 days' AS unused "
            "FROM cocode.indexes WHERE updated_at < now() - interval '1 day'"
        )
        for row in rows:
            project = _Project(Path(row["path"]), row["schema_name"])
            if row["unused"] or self._is_gone(project):
                async with self._exclusive(project, 0.01) as mine:
                    if mine:
                        await self._drop(project)

    def _is_gone(self, project: _Project) -> bool:
        # Other computers may share the database. Only this one's records are kept in its folder
        return os.path.exists(self._folder(project)) and not os.path.lexists(project.root)

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._writer:
            await self._writer.close()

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

    async def _list(self, project: _Project) -> dict[str, Stamp]:
        return await asyncio.to_thread(list_files, project.root, self._settings.max_file_bytes)

    async def _refresh(self, project: _Project, asked_at: float) -> IndexStatus:
        async with project.lock:
            if project.status and project.started_at >= asked_at:
                return project.status  # an update that began after this request already finished
            started_at = time.monotonic()
            stored = await self._stored(project)
            files = await self._list(project)
            if stored and stored == project.status and files == project.files:
                project.started_at = started_at
                return stored  # CocoIndex would find nothing to do, but takes longer to say so
            usable = stored if stored and stored.chunks else None
            async with self._exclusive(project, _LOCK_PATIENCE if usable else None) as mine:
                if usable and not mine:
                    return replace(
                        usable,
                        note="Another session is updating this index, so the latest edits may be "
                        "missing.",
                    )
                files = await self._list(project)  # waiting for the lock can take a while
                await self._prepare(project)
                project.status = await self._update(project, files)
                project.files = files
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
                f"SET lock_timeout = {round((wait or 0) * 1000)}"
            )
            try:
                await connection.execute("SELECT pg_advisory_lock($1)", key)
                held = True
            except asyncpg.LockNotAvailableError:
                held = False
            yield held
        finally:
            await connection.close()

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
        await self._pool.execute(
            "INSERT INTO cocode.indexes (schema_name, path, fingerprint, state_id) "
            "VALUES ($1, $2, $3, $4)",
            project.schema,
            str(project.root),
            self._fingerprint,
            on_disk,
        )

    async def _update(self, project: _Project, files: dict[str, Stamp]) -> IndexStatus:
        """Run CocoIndex once and record the result."""
        async with self._writer_lock:  # other projects may be starting at the same time
            if self._writer is None:  # a pool for CocoIndex, which sends vectors as text
                self._writer = await asyncpg.create_pool(
                    self._settings.database_url, min_size=0, max_size=6, connect=open_connection
                )
        before = await self._stored(project)
        changed = False
        # If this process dies now, revision 0 tells the next one that the numbers are out of date
        await self._pool.execute(
            "UPDATE cocode.indexes SET revision = 0 WHERE schema_name = $1", project.schema
        )
        project.done = 0
        self._embedder.begin(proven=bool(before and before.chunks))
        failures: list[BaseException] = []
        context = coco.ContextProvider()
        context.provide(ROOT, project.root)
        context.provide(FILES, files)
        context.provide(POSTGRES, self._writer)
        context.provide(EMBEDDER, self._embedder)
        context.provide(VECTORS, self._vectors)
        context.provide(FAILURES, failures)
        environment = coco.Environment(
            coco.Settings.from_env(db_path=self._folder(project) / "cocoindex"),
            context_provider=context,
        )
        try:
            app = coco.App(
                coco.AppConfig(name="cocode", environment=environment),
                _index_project,
                project.schema,
                self._embedder.dimensions,
                self._settings.chunk_chars,
            )
            async for snapshot in app.update().watch():  # raises if the update fails
                if stats := snapshot.stats.by_component.get(_index_file.__name__):
                    project.done = stats.num_unchanged + stats.num_adds + stats.num_reprocesses
                    changed = bool(stats.num_adds or stats.num_reprocesses or stats.num_deletes)
        finally:
            # Its records must never be open without the lock. If a process is killed while
            # another one has them open, macOS leaves them locked for good
            environment.close()
        # A new number makes other sessions check the files again, so it has to mean something
        same = before.revision if before and not changed else 0
        await self._pool.execute(
            f"""
            UPDATE cocode.indexes SET
                revision = CASE WHEN $2 > 0 THEN $2 ELSE nextval('cocode.revisions') END,
                files = (SELECT count(*) FROM "{project.schema}".files),
                chunks = (SELECT count(*) FROM "{project.schema}".chunks),
                updated_at = now()
            WHERE schema_name = $1
            """,
            project.schema,
            same,
        )
        status = await self._stored(project)
        assert status
        if not failures:
            return status
        first = failures[0]
        logger.warning("%d files failed in %s", len(failures), project.root, exc_info=first)
        if not status.chunks:
            raise (
                first
                if isinstance(first, CocodeError)
                else CocodeError(f"Indexing failed: {first}")
            )
        return replace(status, note=f"{len(failures)} files could not be updated: {first}")

    async def _stored(self, project: _Project) -> IndexStatus | None:
        """The last recorded state, if it was built with the current model and format."""
        row = await self._pool.fetchrow(
            "SELECT revision, files, chunks FROM cocode.indexes "
            "WHERE schema_name = $1 AND fingerprint = $2 "
            "AND to_regclass(format('%I.chunks', schema_name)) IS NOT NULL",
            project.schema,
            self._fingerprint,
        )
        return IndexStatus(project.schema, project.root, *row) if row else None

    async def _partial(self, project: _Project) -> IndexStatus:
        """What can be searched while a long update is still running."""
        note = f"Still indexing ({project.done} files done), so results are incomplete. "
        if self._embedder.trouble:
            note += f"It is slow because {self._embedder.trouble}. "
        note += "Ask again in a minute."
        ready = await self._pool.fetchval(
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_schema = $1 AND table_name = 'chunks' AND column_name = 'search'",
            project.schema,
        )
        row = ready and await self._pool.fetchrow(
            f'SELECT count(DISTINCT path), count(*) FROM "{project.schema}".chunks'
        )
        files, chunks = row or (0, 0)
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
