"""The MCP server: two tools, with answers written for an agent to read."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import re
import sys
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Annotated

import asyncpg
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from . import __version__, db
from .config import CocodeError, Settings
from .embeddings import Embedder
from .indexing import Indexer, IndexStatus
from .rerank import Reranker
from .search import FileResult, Hit, Searcher

logger = logging.getLogger(__name__)

INSTRUCTIONS = """\
Start with codebase_retrieval_full when a task or question describes what code does and you do not \
know yet where that code is: a bug report, "how does login work", "where are failed payments \
retried". One call returns the functions that matter in full, with file paths and line numbers. \
Use grep when you already have the exact name or string, or need every occurrence of it."""

# Pieces shown in full for the first and second file, which hold the answer 9 times out of 10.
# The other files are listed: their code would double what the agent has to read.
_IN_FULL = (3, 2)
_LISTED = 4  # matches named per file, on top of those


class Engine:
    """Everything a tool call needs.

    Connects on first use rather than at startup, so that a missing key or a stopped database is
    explained to the agent instead of leaving the server unable to start.
    """

    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None) -> None:
        self._settings = settings
        self._embedder = embedder
        self._lock = asyncio.Lock()
        self._pool: asyncpg.Pool | None = None
        self._reranker: Reranker | None = None
        self.settings: Settings
        self.indexer: Indexer
        self.searcher: Searcher

    async def connect(self) -> None:
        async with self._lock:
            if self._pool:
                return
            self.settings = self._settings or Settings.from_env()
            embedder = self._embedder or Embedder.from_settings(self.settings)
            self._reranker = Reranker.from_settings(self.settings)
            pool = await db.connect(self.settings.database_url)
            try:
                self.indexer = Indexer(self.settings, pool, embedder)
            except BaseException:
                pool.terminate()
                raise
            self.searcher = Searcher(self.settings, pool, embedder, self._reranker)
            self._embedder, self._pool = embedder, pool
            try:
                await db.forget_unused_vectors(pool)
                await self.indexer.forget_old_projects()
            except Exception:  # tidying up is no reason to refuse to work
                logger.exception("Could not remove old data")

    async def close(self) -> None:
        if self._pool:
            await self.indexer.close()
            await self._pool.close()
        for client in (self._embedder, self._reranker):
            if client:
                await client.close()


def create_server(engine: Engine) -> MCPServer:
    @contextlib.asynccontextmanager
    async def lifespan(_server: MCPServer) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await engine.close()

    server = MCPServer("cocode", instructions=INSTRUCTIONS, version=__version__, lifespan=lifespan)

    @server.tool(
        title="Search code by meaning",
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
        structured_output=False,
    )
    async def codebase_retrieval_full(
        ctx: Context,
        query: Annotated[
            str,
            Field(
                min_length=1,
                max_length=10_000,
                description="What the code does, or the task itself, in plain words.",
            ),
        ],
        path: Annotated[
            str | None,
            Field(description="Folder of the project. Defaults to the current directory."),
        ] = None,
        top_k: Annotated[int, Field(ge=1, le=30, description="How many files to return.")] = 8,
        identifiers: Annotated[
            list[str] | None,
            Field(description="Names that may appear in the code, if you can guess any."),
        ] = None,
        include_tests: Annotated[
            bool, Field(description="Rank tests as high as other code.")
        ] = False,
    ) -> str:
        """Find the code behind a task or question, described in plain words.

        The first step when you know what the code does but not where it is, as with a bug report
        or "how does login work". Searches by meaning and by words at once, so there is no need to
        guess names. Returns the best functions in full, grouped by file, with line numbers and
        the files each one imports or is used by. Always matches the files on disk. If you already
        have an exact name or string, use grep.
        """
        ticks = 0

        async def report(_done: int, message: str) -> None:
            nonlocal ticks
            ticks += 1  # progress must grow with every report, even while one file is slow
            await ctx.report_progress(ticks, message=message)

        with _explained():
            await engine.connect()
            status = await engine.indexer.refresh(path or Path.cwd(), report)
            if not status.chunks:
                raise CocodeError(
                    status.note
                    or f"There are no source files to search in {status.root}. Files that Git "
                    "ignores are left out."
                )
            answer = await engine.searcher.search(
                status,
                query,
                limit=top_k,
                identifiers=identifiers or (),
                include_tests=include_tests,
            )
        notes = " ".join(filter(None, (status.note, answer.note)))
        return render(replace(status, note=notes), answer.files, engine.settings.output_chars)

    @server.tool(
        title="Clear a search index",
        annotations=ToolAnnotations(destructive_hint=False, idempotent_hint=True),
        structured_output=False,
    )
    async def clear_index(
        path: Annotated[
            str | None,
            Field(description="Folder of the project. Defaults to the current directory."),
        ] = None,
    ) -> str:
        """Delete a project's search index, so that the next search rebuilds it.

        Rarely needed, because every search updates the index. Source files are not touched.
        """
        with _explained():
            await engine.connect()
            existed = await engine.indexer.clear(path or Path.cwd())
        return "Index cleared. The next search rebuilds it." if existed else "There was no index."

    return server


@contextlib.contextmanager
def _explained():
    """Tell the agent what went wrong. By default the SDK only says that the tool failed."""
    try:
        yield
    except CocodeError as error:
        raise ToolError(str(error)) from error
    except (
        asyncpg.UndefinedTableError,
        asyncpg.UndefinedColumnError,
        asyncpg.InvalidSchemaNameError,
    ) as error:
        raise ToolError(
            "The index was removed or is being rebuilt. Ask again in a moment."
        ) from error
    except (
        asyncpg.PostgresConnectionError,
        asyncpg.AdminShutdownError,
        asyncpg.InterfaceError,
    ) as error:
        raise ToolError(f"The connection to PostgreSQL was lost ({error}). Ask again.") from error
    except (asyncpg.PostgresError, OSError) as error:
        logger.exception("The database or a file could not be used")
        raise ToolError(f"{type(error).__name__}: {error}") from error
    except Exception as error:
        logger.exception("Unexpected error")
        raise ToolError(f"Cocode has a bug here. {type(error).__name__}: {error}") from error


def render(status: IndexStatus, files: Sequence[FileResult], budget: int) -> str:
    """Lay out results: the best code in full, the rest by name, within a character budget."""
    parts: list[str] = []
    left = budget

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
            links = (("imports", file.imports), ("used by", file.used_by))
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
            add(f"- {_label(hit)}{_hint(hit)}")
            listed += 1
    return "\n".join(parts)


def _label(hit: Hit) -> str:
    lines = f"L{hit.start_line}-{hit.end_line}"
    if hit.symbol:
        return f"{lines} {hit.kind} {hit.symbol}"
    return f"{lines} module-level code" if hit.kind == "module" else lines


def _hint(hit: Hit) -> str:
    """What to expect at a place that is only listed."""
    line = hit.signature or ("" if hit.symbol else hit.content.strip().split("\n")[0])
    return f": `{line[:120]}`" if line else ""


def main() -> None:
    parser = argparse.ArgumentParser(prog="cocode", description=(__doc__ or "").strip())
    parser.add_argument("--version", action="version", version=f"cocode {__version__}")
    parser.parse_args()
    # stdout carries the protocol, so logs go to stderr
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, format="%(name)s: %(message)s")
    create_server(Engine()).run()


if __name__ == "__main__":
    main()
