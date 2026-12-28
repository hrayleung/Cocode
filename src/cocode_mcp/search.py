"""Finds the code that answers a question.

Two searches run side by side: by meaning, comparing vectors, and by words, with BM25. Their
rankings are combined, so a result that both like comes first.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import asyncpg

from .config import Settings
from .embeddings import Embedder
from .imports import ImportGraph
from .indexing import IndexStatus
from .rerank import Reranker

CANDIDATES = 50  # per search
_RERANKED = 40
_RANK_OFFSET = 60  # the usual constant for reciprocal rank fusion

# BM25 with field weights: a word in the symbol name counts 4 times, in the path twice.
# PostgreSQL's own ts_rank ignores how rare a word is, which matters more than anything else here.
_KEYWORDS = """
WITH words AS (
    SELECT DISTINCT lexeme
    FROM unnest(to_tsvector('english', $1 || ' ' || cocode.split_identifiers($1)))
    WHERE lexeme !~ '\\\\'
), rarity AS (
    SELECT lexeme, ln(1 + ($2 - found + 0.5) / (found + 0.5)) AS weight
    FROM words, LATERAL (
        SELECT count(*)::float8 AS found FROM "{schema}".chunks
        WHERE search @@ quote_literal(lexeme)::tsquery
    ) AS counts
    WHERE found > 0
)
SELECT chunk.id
FROM "{schema}".chunks AS chunk
CROSS JOIN LATERAL unnest(chunk.search) AS word
JOIN rarity USING (lexeme)
CROSS JOIN LATERAL (
    SELECT sum(CASE field WHEN 'A' THEN 4 WHEN 'B' THEN 2 ELSE 1 END)::float8 AS times
    FROM unnest(word.weights) AS field
) AS counted
WHERE chunk.search @@ (SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery FROM rarity)
GROUP BY chunk.id
ORDER BY sum(
    rarity.weight * times * 2.2 / (times + 1.2 * (0.25 + 0.75 * chunk.terms / $3::float8))
) DESC, chunk.id
LIMIT $4
"""

_ABOUT = {
    "test": re.compile(
        r"\b(unit|integration)?tests?\b|\btest(ed|ing)\b|\bpytest\b|\bfixtures?\b", re.I
    ),
    "documentation": re.compile(r"\bdocs?\b|\bdocumentation\b|\breadme\b|\bchangelog\b", re.I),
    "config": re.compile(
        r"\bconfig(uration)?\b|\bya?ml\b|\btoml\b|\bdocker\w*|\bworkflows?\b|\bCI\b", re.I
    ),
}


@dataclass(frozen=True)
class Hit:
    id: int
    path: str
    category: str
    language: str
    kind: str
    symbol: str
    signature: str
    start_line: int
    end_line: int
    content: str
    score: float = 0.0


@dataclass
class FileResult:
    """One file, with its matching pieces from best to worst."""

    path: str
    hits: list[Hit]
    imports: list[str] = field(default_factory=list)
    used_by: list[str] = field(default_factory=list)


class Searcher:
    def __init__(
        self,
        settings: Settings,
        pool: asyncpg.Pool,
        embedder: Embedder,
        reranker: Reranker | None = None,
    ) -> None:
        self._settings = settings
        self._pool = pool
        self._embedder = embedder
        self._reranker = reranker
        self._graphs: dict[str, tuple[int, ImportGraph]] = {}

    async def search(
        self,
        status: IndexStatus,
        question: str,
        *,
        limit: int = 8,
        identifiers: Sequence[str] = (),
        include_tests: bool = False,
    ) -> list[FileResult]:
        """Return up to `limit` files, best first."""
        words = " ".join([question, *identifiers])
        by_meaning, by_words = await asyncio.gather(
            self._by_meaning(status, question), self._by_words(status, words)
        )
        scores: dict[int, float] = defaultdict(float)
        for ranking in (by_meaning, by_words):
            for rank, chunk_id in enumerate(ranking, 1):
                scores[chunk_id] += 1 / (_RANK_OFFSET + rank)

        about = {category for category, words in _ABOUT.items() if words.search(question)}
        if include_tests:
            about.add("test")
        hits = self._weigh(await self._load(status, scores), about)
        if self._reranker:
            hits = await self._rerank(self._reranker, question, hits, about)

        files: dict[str, FileResult] = {}
        for hit in hits:
            if hit.path in files:
                files[hit.path].hits.append(hit)
            elif len(files) < limit:
                files[hit.path] = FileResult(hit.path, [hit])
        await self._add_neighbours(status, files, tests="test" in about)
        return list(files.values())

    async def _by_meaning(self, status: IndexStatus, question: str) -> list[int]:
        vector = await self._embedder.query(question)
        async with self._pool.acquire() as connection, connection.transaction():
            # pgvector 1.0 already scans this way; 0.8 would stop after 40 results
            await connection.execute("SET LOCAL hnsw.ef_search = 100")
            await connection.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            rows = await connection.fetch(
                f'SELECT id FROM "{status.schema}".chunks ORDER BY embedding <=> $1 LIMIT $2',
                vector,
                CANDIDATES,
            )
        return [row["id"] for row in rows]

    async def _by_words(self, status: IndexStatus, words: str) -> list[int]:
        rows = await self._pool.fetch(
            _KEYWORDS.format(schema=status.schema),
            words,
            float(status.chunks),
            max(1.0, status.average_terms),
            CANDIDATES,
        )
        return [row["id"] for row in rows]

    async def _load(self, status: IndexStatus, scores: dict[int, float]) -> list[Hit]:
        rows = await self._pool.fetch(
            f"""
            SELECT id, path, category, language, kind, symbol, signature, start_line, end_line,
                   content
            FROM "{status.schema}".chunks WHERE id = ANY($1::bigint[])
            """,
            list(scores),
        )
        return [Hit(*row, score=scores[row["id"]]) for row in rows]

    def _weigh(self, hits: list[Hit], about: set[str]) -> list[Hit]:
        """Prefer implementation code, unless the question asks for something else."""
        weighed = [
            replace(hit, score=hit.score * self._settings.category_weight(hit.category))
            if hit.category not in about
            else hit
            for hit in hits
        ]
        return sorted(weighed, key=lambda hit: (-hit.score, hit.path, hit.start_line))

    async def _rerank(
        self, reranker: Reranker, question: str, hits: list[Hit], about: set[str]
    ) -> list[Hit]:
        head, tail = hits[:_RERANKED], hits[_RERANKED:]
        documents = [f"{hit.path} {hit.symbol}\n{hit.content}" for hit in head]
        scores = await reranker.scores(question, documents) if head else None
        if scores is None:
            return hits
        head = [replace(hit, score=score) for hit, score in zip(head, scores, strict=True)]
        return self._weigh(head, about) + [replace(hit, score=0.0) for hit in tail]

    async def _add_neighbours(
        self, status: IndexStatus, files: dict[str, FileResult], *, tests: bool
    ) -> None:
        graph = await self._graph(status)
        for path, result in files.items():
            result.imports, result.used_by = graph.neighbours(path, files, limit=4, tests=tests)

    async def _graph(self, status: IndexStatus) -> ImportGraph:
        revision, graph = self._graphs.get(status.schema, (-1, None))
        if graph is None or revision != status.revision or not status.revision:
            rows = await self._pool.fetch(f'SELECT path, imports FROM "{status.schema}".files')
            graph = ImportGraph(
                {row["path"]: _names(row["imports"]) for row in rows}, _go_module(status)
            )
            self._graphs[status.schema] = (status.revision, graph)
        return graph


def _names(stored: str | list[str]) -> list[str]:
    return json.loads(stored) if isinstance(stored, str) else stored


def _go_module(status: IndexStatus) -> str:
    """The module path from go.mod, which Go puts in front of the project's own imports."""
    try:
        text = (status.root / "go.mod").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""
    found = re.search(r"^module\s+(\S+)", text, re.MULTILINE)
    return found[1].strip('"') if found else ""
