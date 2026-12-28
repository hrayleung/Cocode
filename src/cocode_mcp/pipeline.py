"""What CocoIndex runs to bring an index in line with the files.

CocoIndex remembers what it made of every file, and only runs what changed. It takes files in
groups here, because it can skip a whole group: with 3,000 files, finding out that nothing changed
takes 10 ms instead of 350.

Loading CocoIndex takes 0.1 s and 30 MB. Import this module only when there is something to index.
"""

from __future__ import annotations

import asyncio
import codecs
import hashlib
import json
import zlib
from collections import defaultdict
from collections.abc import Collection, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any

import asyncpg
import cocoindex as coco

from .chunking import Chunk, chunk_file
from .config import CocodeError
from .embeddings import Embedder, LastingError, VectorCache
from .files import LANGUAGES, Stamp, categorize_file

_GROUPS = 64
# Held in memory, most of them waiting for their vectors. CocoIndex can limit this as well, but then
# it takes three times as long to get through the files
_FILES_AT_ONCE = 128
_FILES_PER_BATCH = 32
_GATHERING = 0.02  # seconds to wait for another file before a batch is sent
_WRITERS = 4  # of the 8 connections. Questions need some too

# A file that was listed, and is gone when it is read
_GONE = (FileNotFoundError, NotADirectoryError, IsADirectoryError)

# Parsing would hold up other questions for seconds if a file is large. tree-sitter lets go of
# Python while it parses, so a second thread helps a little
_parsers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cocode-parser")


@dataclass
class Run:
    """One update of one index."""

    root: Path
    schema: str
    pool: asyncpg.Pool
    embedder: Embedder
    vectors: VectorCache
    max_chars: int
    done: int = 0  # files that are ready to be written
    changed: bool = False  # whether anything was written
    complete: bool = True  # whether the index now has everything that was listed
    failures: list[BaseException] = field(default_factory=list)  # that somebody should know of
    slots: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(_FILES_AT_ONCE))
    batches: _Batches = field(init=False)

    def __post_init__(self) -> None:
        self.batches = _Batches(self.vectors)

    def failed(self, error: BaseException, _context: coco.ExceptionContext) -> None:
        self.complete = False
        if not isinstance(error, _GONE):  # it was just deleted, or will be back in a moment
            self.failures.append(error)


RUN = coco.ContextKey[Run]("cocode/run")


async def update(run: Run, files: dict[str, Stamp], records: Path) -> None:
    """Index what changed, and forget what is gone. Errors in single files end up in the run.

    The caller must hold the lock of the index: CocoIndex's records may only be open while it does.
    If a process is killed while another one has them open, macOS leaves them locked for good.
    """
    context = coco.ContextProvider()
    context.provide(RUN, run)
    environment = coco.Environment(
        coco.Settings.from_env(db_path=records), context_provider=context
    )
    try:
        config = coco.AppConfig(name="cocode", environment=environment)
        await coco.App(config, _index_project, files).update()
    finally:
        environment.close()


# --- From files to entries --------------------------------------------------------------------


@coco.fn
async def _index_project(files: dict[str, Stamp]) -> None:
    groups: dict[int, list[tuple[str, Stamp]]] = defaultdict(list)
    for file in sorted(files.items()):
        groups[zlib.crc32(file[0].encode()) % _GROUPS].append(file)
    async with coco.exception_handler(coco.use_context(RUN).failed):
        await coco.mount_each(_index_group, [(n, tuple(group)) for n, group in groups.items()])


@coco.fn(memo=True)
async def _index_group(files: tuple[tuple[str, Stamp], ...]) -> None:
    # A group in which a file failed is not remembered, so the file gets another chance next time
    async with coco.exception_handler(coco.use_context(RUN).failed):
        await coco.mount_each(_index_file, [(file[0], file) for file in files])


@coco.fn(memo=True)
async def _index_file(file: tuple[str, Stamp]) -> None:
    run = coco.use_context(RUN)
    path = file[0]
    async with run.slots:
        loaded = await asyncio.get_running_loop().run_in_executor(
            _parsers, _load, run.root / path, path, run.max_chars
        )
        if loaded is None:
            return
        pieces, imports = loaded
        titles = [f"{path} > {piece.symbol}" if piece.symbol else path for piece in pieces]
        texts = [
            run.embedder.document(title, piece.content)
            for title, piece in zip(titles, pieces, strict=True)
        ]
        keys = await run.batches.keys(texts) if texts else []
        coco.declare_target_state(_FILES.target_state(path, _entry(path, pieces, keys, imports)))
        run.done += 1


def _load(file: Path, path: str, max_chars: int) -> tuple[list[Chunk], list[str]] | None:
    text = _read(file)
    return None if text is None else chunk_file(path, text, max_chars)


def _read(file: Path) -> str | None:
    """The text of a file, or None if it has none. CocoIndex remembers that, but not an error."""
    data = file.read_bytes()
    wide = data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    text = data.decode("utf-16" if wide else "utf-8-sig", errors="replace")
    if "\0" in text:  # binary data behind a source extension, such as .ts video
        return None
    return text.replace("\r\n", "\n").replace("\r", "\n")


class _Batches:
    """Gets the vectors of files that are read at about the same time together.

    CocoIndex can do that as well. But it sends the first file alone, and the others when that is
    answered. After an edit in a few files, everybody would wait for the service twice.
    """

    def __init__(self, vectors: VectorCache) -> None:
        self._vectors = vectors
        self._waiting: list[tuple[list[str], asyncio.Future[list[bytes]]]] = []
        self._timer: asyncio.TimerHandle | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    async def keys(self, texts: list[str]) -> list[bytes]:
        """Make sure that the texts of a file have vectors. Returns their keys in the cache."""
        loop = asyncio.get_running_loop()
        answer: asyncio.Future[list[bytes]] = loop.create_future()
        self._waiting.append((texts, answer))
        if self._timer:
            self._timer.cancel()
        if len(self._waiting) < _FILES_PER_BATCH:
            self._timer = loop.call_later(_GATHERING, self._send)
        else:
            self._send()
        return await answer

    def _send(self) -> None:
        batch, self._waiting, self._timer = self._waiting, [], None
        task = asyncio.create_task(self._fetch(batch))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _fetch(self, batch: list[tuple[list[str], asyncio.Future[list[bytes]]]]) -> None:
        try:
            keys = iter(await self._vectors.ensure([text for texts, _ in batch for text in texts]))
        except Exception as error:
            one_text = isinstance(error, CocodeError) and not isinstance(error, LastingError)
            if one_text and len(batch) > 1:  # halve the batch until only its own file fails
                half = len(batch) // 2
                await asyncio.gather(self._fetch(batch[:half]), self._fetch(batch[half:]))
                return
            for _, answer in batch:
                if not answer.done():  # it is, if nobody waits for it any more
                    answer.set_exception(error)
            return
        for texts, answer in batch:
            found = list(islice(keys, len(texts)))
            if not answer.done():
                answer.set_result(found)


# --- From entries to PostgreSQL ---------------------------------------------------------------


@dataclass(frozen=True)
class _Entry:
    """All that is stored about one file."""

    imports: list[str]
    rows: list[tuple[Any, ...]]  # one per piece, in the order of _INSERT

    def fingerprint(self) -> bytes:
        return hashlib.sha256(repr((self.imports, self.rows)).encode()).digest()


# The vectors never leave the database: they are copied from the cache
_INSERT = """
INSERT INTO "{schema}".chunks (
    id, path, language, category, kind, symbol, signature, start_line, end_line, content, embedding
)
SELECT id, path, language, category, kind, symbol, signature, start_line, end_line, content,
       embedding
FROM unnest(
    $1::bigint[], $2::text[], $3::text[], $4::text[], $5::text[], $6::text[], $7::text[],
    $8::int[], $9::int[], $10::text[], $11::bytea[]
) AS piece (
    id, path, language, category, kind, symbol, signature, start_line, end_line, content, key
)
JOIN cocode.embedding_cache USING (key)
"""


def _entry(path: str, pieces: list[Chunk], keys: list[bytes], imports: list[str]) -> _Entry:
    language = LANGUAGES[Path(path).suffix.lower()]
    category = categorize_file(path)
    seen: dict[tuple[str, str, str], int] = defaultdict(int)
    rows = []
    for piece, key in zip(pieces, keys, strict=True):
        # Ties in a search are broken by the id. It depends on nothing but the content, so that
        # every index of a project gives the same answers
        same = (piece.kind, piece.symbol, piece.content)
        seen[same] += 1
        digest = hashlib.blake2b(json.dumps([path, *same, seen[same]]).encode(), digest_size=8)
        rows.append(
            (
                int.from_bytes(digest.digest(), "big", signed=True),
                path,
                language,
                "test" if piece.is_test else category,
                piece.kind,
                piece.symbol,
                piece.signature,
                piece.start_line,
                piece.end_line,
                piece.content,
                key,
            )
        )
    return _Entry(imports, rows)


class _Files:
    """Tells CocoIndex whether the stored version of a file has to be replaced."""

    def reconcile(
        self,
        path: str,
        entry: _Entry | coco.NonExistenceType,
        known: Collection[bytes],  # more than one if an update was interrupted
        may_be_missing: bool,
        /,
    ) -> coco.TargetReconcileOutput | None:
        if coco.is_non_existence(entry):
            if not known and not may_be_missing:
                return None
            return coco.TargetReconcileOutput((path, None), _SINK, coco.NON_EXISTENCE)
        fingerprint = entry.fingerprint()
        if known and not may_be_missing and all(old == fingerprint for old in known):
            return None
        return coco.TargetReconcileOutput((path, entry), _SINK, fingerprint)


async def _write(
    context: coco.ContextProvider, changes: Sequence[tuple[str, _Entry | None]]
) -> None:
    """Replace everything that is stored about these files."""
    run = context.get(RUN)
    writers = asyncio.Semaphore(_WRITERS)

    async def replace(part: Sequence[tuple[str, _Entry | None]]) -> None:
        async with writers:
            await _replace(run, part)

    parts = [changes[i : i + _FILES_PER_BATCH] for i in range(0, len(changes), _FILES_PER_BATCH)]
    # Let all of them finish. If one fails, CocoIndex tries the files again in smaller groups, and
    # must not meet a transaction that is still at work
    results = await asyncio.gather(*map(replace, parts), return_exceptions=True)
    if error := next((r for r in results if isinstance(r, BaseException)), None):
        run.complete = False  # CocoIndex tells nobody if this was a deletion
        raise error


async def _replace(run: Run, changes: Sequence[tuple[str, _Entry | None]]) -> None:
    paths = [path for path, _ in changes]
    files = [(path, e.imports, len(e.rows)) for path, e in changes if e is not None]
    rows = [row for _, entry in changes if entry is not None for row in entry.rows]
    async with run.pool.acquire() as connection, connection.transaction():
        for table in ("chunks", "files"):
            await connection.execute(
                f'DELETE FROM "{run.schema}".{table} WHERE path = ANY($1)', paths
            )
        await connection.executemany(
            f'INSERT INTO "{run.schema}".files (path, imports, pieces) VALUES ($1, $2, $3)', files
        )
        if rows:
            insert = _INSERT.format(schema=run.schema)
            done = await connection.execute(insert, *map(list, zip(*rows, strict=True)))
            if done != f"INSERT 0 {len(rows)}":  # somebody emptied the cache a moment ago
                raise CocodeError("Vectors disappeared while they were being used.")
    run.changed = True


_SINK = coco.TargetActionSink.from_async_fn(_write)
_FILES = coco.register_root_target_states_provider("cocode/files", _Files())
