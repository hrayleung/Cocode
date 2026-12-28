"""What the tools do, and the text of their answers, written for an agent to read."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from collections.abc import Awaitable, Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import asyncpg

from . import db
from .config import CocodeError, Settings
from .embeddings import Embedder
from .indexing import Indexer, IndexStatus
from .previews import telling_line, words
from .rerank import Reranker
from .search import FileResult, Hit, Searcher, embed

logger = logging.getLogger(__name__)

# Pieces shown in full for the first and second file, which hold the answer 9 times out of 10.
# The other files are listed: their code would double what the agent has to read.
_IN_FULL = (3, 2)
_LISTED = 4  # matches named per file, on top of those

_CLOSING = 5.0  # seconds. A client expects a server to end soon after it left


class ToolError(Exception):
    """What went wrong with a tool call, for the agent."""


class Engine:
    """Everything a tool call needs.

    Connects on first use rather than at startup, so that a missing key or a stopped database is
    explained to the agent instead of leaving the server unable to start.
    """

    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None) -> None:
        self._settings = settings
        self._embedder = embedder
        self._reranker: Reranker | None = None
        self._lock = asyncio.Lock()
        self._pool: asyncpg.Pool | None = None
        self._indexer: Indexer
        self._searcher: Searcher

    async def run(
        self, tool: str, arguments: dict[str, Any], report: Callable[[str], Awaitable[None]]
    ) -> str:
        """Carry out a tool call. Every failure is a ToolError."""
        with _explained():
            settings, embedder = self._configure()
            if tool == "clear_index":
                await self._connect(settings, embedder)
                return await self._clear(**arguments)
            # This takes longer than all the rest, so nothing else comes before it
            vector = embed(embedder, arguments["query"])
            await self._connect(settings, embedder)
            return await self._search(report, vector, **arguments)

    @property
    def busy(self) -> bool:
        """Whether an index is being updated, even if nobody is waiting for it any more."""
        return self._pool is not None and self._indexer.busy

    def _configure(self) -> tuple[Settings, Embedder]:
        if self._settings is None or self._embedder is None:
            settings = self._settings or Settings.from_env()
            self._reranker = Reranker.from_settings(settings)
            self._embedder = self._embedder or Embedder.from_settings(settings)
            self._settings = settings
        return self._settings, self._embedder

    async def _connect(self, settings: Settings, embedder: Embedder) -> None:
        async with self._lock:
            if self._pool:
                return
            pool = await db.connect(settings.database_url)
            try:
                self._indexer = Indexer(settings, pool, embedder)
            except BaseException:
                pool.terminate()
                raise
            self._searcher = Searcher(settings, pool, embedder, self._reranker)
            self._pool = pool
            try:
                await db.forget_unused_vectors(pool)
                await self._indexer.forget_old_projects()
            except Exception:  # tidying up is no reason to refuse to work
                logger.exception("Could not remove old data")

    async def close(self) -> None:
        """Let go of everything. This never fails, because the process ends or starts over next."""
        try:
            async with asyncio.timeout(_CLOSING):
                if self._pool:
                    await self._indexer.close()
                    await self._pool.close()
                for client in (self._embedder, self._reranker):
                    if client:
                        await client.close()
        except Exception:  # such as when the database cannot be reached any more
            logger.warning("Could not close all connections in an orderly way", exc_info=True)
            if self._pool:
                self._pool.terminate()

    async def _search(
        self,
        report: Callable[[str], Awaitable[None]],
        vector: asyncio.Future[bytes],
        query: str,
        path: str | None = None,
        top_k: int = 8,
        identifiers: Sequence[str] = (),
        include_tests: bool = False,
    ) -> str:
        status = await self._indexer.refresh(path or Path.cwd(), report)
        if not status.chunks:
            raise CocodeError(
                status.note
                or f"There are no source files to search in {status.root}. Files that Git "
                "ignores are left out."
            )
        answer = await self._searcher.search(
            status,
            query,
            vector=vector,
            limit=top_k,
            identifiers=identifiers,
            include_tests=include_tests,
        )
        notes = " ".join(filter(None, (status.note, answer.note)))
        asked = " ".join([query, *identifiers])
        return render(replace(status, note=notes), answer.files, self._settings.output_chars, asked)

    async def _clear(self, path: str | None = None) -> str:
        existed = await self._indexer.clear(path or Path.cwd())
        return "Index cleared. The next search rebuilds it." if existed else "There was no index."


@contextlib.contextmanager
def _explained() -> Iterator[None]:
    """Tell the agent what went wrong, and what to do about it."""
    try:
        yield
    except CocodeError as error:
        raise ToolError(str(error)) from error
    except (asyncpg.UndefinedTableError, asyncpg.InvalidSchemaNameError) as error:
        raise ToolError(
            "The index was removed or is being rebuilt. Ask again in a moment."
        ) from error
    except (
        asyncpg.PostgresConnectionError,
        asyncpg.AdminShutdownError,
        asyncpg.InterfaceError,
    ) as error:
        raise ToolError(f"The connection to PostgreSQL was lost ({error}). Ask again.") from error
    except TimeoutError as error:
        raise ToolError("PostgreSQL does not answer. Is it still reachable? Ask again.") from error
    except (asyncpg.PostgresError, OSError) as error:
        logger.exception("The database or a file could not be used")
        raise ToolError(f"{type(error).__name__}: {error}") from error
    except Exception as error:
        logger.exception("Unexpected error")
        raise ToolError(f"Cocode has a bug here. {type(error).__name__}: {error}") from error


def render(
    status: IndexStatus, files: Sequence[FileResult], budget: int, question: str = ""
) -> str:
    """Lay out results: the best code in full, the rest by name, within a character budget."""
    parts: list[str] = []
    left = budget
    wanted = words(question)

    def add(text: str) -> bool:
        """Append text, unless it no longer fits."""
        nonlocal left
        if len(text) >= left:
            return False
        parts.append(text)
        left -= len(text) + 1
        return True

    add(f"Searched {status.files} files in {status.root}.")
    if status.note:
        add(f"Note: {status.note}")
    if not files:
        add("Nothing matched.")
    for number, file in enumerate(files):
        full = _IN_FULL[number] if number < len(_IN_FULL) else 0
        if not add(f"\n## {file.path}"):
            break
        if full and (file.imports or file.used_by):
            # Files of a Swift module see each other without imports
            uses = "uses" if file.path.endswith(".swift") else "imports"
            links = ((uses, file.imports), ("used by", file.used_by))
            add(" | ".join(f"{label} {', '.join(paths)}" for label, paths in links if paths))
        listed = 0
        for position, hit in enumerate(file.hits):
            fence = "`" * max(3, *(len(ticks) + 1 for ticks in re.findall("`{3,}", hit.content)), 3)
            code = f"\n{_label(hit)}\n{fence}{hit.language}\n{hit.content}\n{fence}"
            if position < full and add(code):
                continue
            if listed == _LISTED:
                break
            if full and not listed:
                add("\nAlso matching:")
            add(f"- {_label(hit)}{_hint(hit, wanted)}")
            listed += 1
    return "\n".join(parts)


def _label(hit: Hit) -> str:
    lines = f"L{hit.start_line}-{hit.end_line}"
    if hit.symbol:
        return f"{lines} {hit.kind} {hit.symbol}"
    return f"{lines} module-level code" if hit.kind == "module" else lines


def _hint(hit: Hit, wanted: set[str]) -> str:
    """What to expect at a place that is only listed."""
    line = hit.signature
    if not hit.symbol or (line and line[:40] not in " ".join(hit.content.split())):
        line = telling_line(hit.content, wanted)  # it has no name, or continues a long function
    return f": `{line[:120]}`" if line else ""
