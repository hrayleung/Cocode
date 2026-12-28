"""The MCP server: two tools, with answers written for an agent to read."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import sys
from collections.abc import AsyncIterator, Sequence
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
Finds code by what it does. Use codebase_retrieval_full when you do not know the names involved: \
"where are failed payments retried", "how does login work", or to get your bearings in an \
unfamiliar project. It returns whole functions with file paths and line numbers, and updates its \
index before every search. When you already know an exact name or string, grep is faster."""

_SHOWN_IN_FULL = (3, 2, 2)  # pieces of the first, second and third file; one for the rest
_LISTED = 5  # further matches named per file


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
            await db.forget_unused_vectors(pool)
            self.indexer = Indexer(self.settings, pool, embedder)
            self.searcher = Searcher(self.settings, pool, embedder, self._reranker)
            self._embedder, self._pool = embedder, pool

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
                min_length=1, max_length=10_000, description="What the code does, in plain words."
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
        """Find code by what it does, when you do not know what it is called.

        Returns whole functions and class outlines, grouped by file, with line numbers and the
        files each one imports or is used by. The index is brought up to date first, so results
        match the files on disk. For exact names or strings, use grep instead.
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
                    status.note or f"There are no source files to search in {status.root}."
                )
            files = await engine.searcher.search(
                status,
                query,
                limit=top_k,
                identifiers=identifiers or (),
                include_tests=include_tests,
            )
        return render(status, files, engine.settings.output_chars)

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
    """Pass on errors that tell the agent what to do. Anything else is a bug and gets logged."""
    try:
        yield
    except CocodeError as error:
        raise ToolError(str(error)) from error


def render(status: IndexStatus, files: Sequence[FileResult], budget: int) -> str:
    """Lay out results: the best code in full, the rest by name, within a character budget."""
    head = f"Searched {status.files} files in {status.root}."
    if status.note:
        head += f"\nNote: {status.note}"
    if not files:
        return f"{head}\nNothing matched."
    parts = [head]
    left = budget - len(head)
    for number, file in enumerate(files):
        links = [
            f"{label} {', '.join(paths)}"
            for label, paths in (("imports", file.imports), ("used by", file.used_by))
            if paths
        ]
        block = [f"\n## {file.path}", *([" | ".join(links)] if links else [])]
        left -= sum(map(len, block))
        full = _SHOWN_IN_FULL[number] if number < len(_SHOWN_IN_FULL) else 1
        listed: list[str] = []
        for position, hit in enumerate(file.hits):
            code = f"\n{_label(hit)}\n```{hit.language}\n{hit.content}\n```"
            if position < full and len(code) <= left:
                block.append(code)
                left -= len(code)
            elif len(listed) < _LISTED:
                listed.append(f"- {_label(hit)}{_hint(hit)}")
        if listed:
            block.append("\nAlso matching:\n" + "\n".join(listed))
            left -= len(block[-1])
        parts.append("\n".join(block))
    return "\n".join(parts)


def _label(hit: Hit) -> str:
    lines = f"L{hit.start_line}-{hit.end_line}"
    if hit.symbol:
        return f"{lines} {hit.kind} {hit.symbol}"
    return f"{lines} module-level code" if hit.kind == "module" else lines


def _hint(hit: Hit) -> str:
    return f": `{hit.signature}`" if hit.signature else ""


def main() -> None:
    parser = argparse.ArgumentParser(prog="cocode", description=(__doc__ or "").strip())
    parser.add_argument("--version", action="version", version=f"cocode {__version__}")
    parser.parse_args()
    # stdout carries the protocol, so logs go to stderr
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, format="%(name)s: %(message)s")
    create_server(Engine()).run()


if __name__ == "__main__":
    main()
