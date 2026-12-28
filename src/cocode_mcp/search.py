"""Finds the code that answers a question.

Two searches run side by side: by meaning, comparing vectors, and by words, with BM25. Each
votes for its best results, so what both like comes first. evals/ holds the measurements behind
the constants below.
"""

from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import asyncpg

from .config import CocodeError, Settings
from .embeddings import Embedder
from .imports import ImportGraph
from .indexing import IndexStatus
from .previews import says_nothing
from .rerank import Reranker

CANDIDATES = 50  # per search
_RERANKED = 40
_RANK_OFFSET = 60  # the usual constant for reciprocal rank fusion
_NEXT_PIECE = 0.3  # each further match in a file adds this share of the one before

# BM25 with field weights: a word in the symbol name counts 4 times, in the path twice. For a
# single word, ts_rank_cd is the sum of the weights of its positions, which is that count.
# PostgreSQL's own rankings ignore how rare a word is, which matters more than anything else here.
# BM25's usual correction for length is left out, because it favours tiny pieces: results got
# better the less of it there was.
_KEYWORDS = """
WITH words AS MATERIALIZED (
    SELECT DISTINCT quote_literal(lexeme)::tsquery AS word
    FROM unnest(to_tsvector('english', $1 || ' ' || cocode.split_identifiers($1)))
    WHERE lexeme !~ '\\\\'
), matches AS MATERIALIZED (
    SELECT id, word, 4 * ts_rank_cd('{{0.25, 0.25, 0.5, 1}}', search, word) AS times
    FROM words JOIN "{schema}".chunks ON search @@ word
), rarity AS (
    SELECT word, ln(1 + ($2 - count(*) + 0.5) / (count(*) + 0.5)) AS weight
    FROM matches GROUP BY word
)
SELECT id FROM matches JOIN rarity USING (word)
GROUP BY id ORDER BY sum(weight * times * 2.2 / (times + 1.2)) DESC, id
LIMIT $3
"""

_HIT = "id, path, category, language, kind, symbol, signature, start_line, end_line, content"
_INSTEAD = 3  # pieces shown for a file whose own matches say nothing
_CLOSEST = f"""
SELECT {_HIT} FROM (
    SELECT *, row_number() OVER (PARTITION BY path ORDER BY {{order}}) AS place
    FROM "{{schema}}".chunks WHERE path = ANY($1) AND symbol <> ''
) AS pieces WHERE place <= $2 ORDER BY path, place
"""

# The file behind each name of a type. A name that several files define could mean any of them
_SWIFT_TYPES = """
SELECT symbol, min(path) FROM "{schema}".chunks
WHERE language = 'swift' AND kind IN ('class', 'enum', 'interface') AND symbol NOT LIKE '%.%'
GROUP BY symbol HAVING min(path) = max(path)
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


@dataclass(frozen=True)
class Answer:
    files: list[FileResult]  # best first
    note: str = ""  # why the answer may be worse than usual, for the agent


def embed(embedder: Embedder, question: str) -> asyncio.Future[bytes]:
    """Begin to embed a question."""
    vector = asyncio.ensure_future(embedder.query(_clean(question)))
    vector.add_done_callback(lambda v: v.cancelled() or v.exception())  # nobody may ask for it
    return vector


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
        vector: asyncio.Future[bytes] | None = None,
        limit: int = 8,
        identifiers: Sequence[str] = (),
        include_tests: bool = False,
    ) -> Answer:
        """Find up to `limit` files. Without the embedding service, only by words."""
        words = _clean(" ".join([question, *identifiers]))
        vector = vector or embed(self._embedder, question)
        by_meaning, by_words, graph = await asyncio.gather(
            self._by_meaning(status, vector),  # waits for the embedding service
            self._by_words(status, words),
            self._graph(status),
            return_exceptions=True,
        )
        for result in (by_words, graph):
            if isinstance(result, BaseException):
                raise result
        note = ""
        if isinstance(by_meaning, CocodeError):
            note = f"{by_meaning} Until then, results only match words, not meaning."
            by_meaning = []
        elif isinstance(by_meaning, BaseException):
            raise by_meaning
        scores: dict[int, float] = defaultdict(float)
        for ranking in (by_meaning, by_words):
            for rank, chunk_id in enumerate(ranking, 1):
                scores[chunk_id] += _vote(rank)

        about = {category for category, words in _ABOUT.items() if words.search(question)}
        if include_tests:
            about.add("test")
        hits = [
            replace(hit, score=hit.score * self._weight(hit, about))
            for hit in await self._load(status, scores)
        ]
        hits.sort(key=_best_first)
        if self._reranker:
            hits = await self._rerank(self._reranker, question, hits, about)

        files = _best_files(hits, limit)
        await self._show_code(status, files, None if note else await vector)
        shown = {file.path for file in files}
        for file in files:
            file.imports, file.used_by = graph.neighbours(
                file.path, shown, limit=4, tests="test" in about
            )
        return Answer(files, note)

    async def _by_meaning(self, status: IndexStatus, vector: asyncio.Future[bytes]) -> list[int]:
        rows = await self._pool.fetch(
            f'SELECT id FROM "{status.schema}".chunks ORDER BY embedding <=> $1 LIMIT $2',
            await vector,
            CANDIDATES,
        )
        return [row["id"] for row in rows]

    async def _by_words(self, status: IndexStatus, words: str) -> list[int]:
        rows = await self._pool.fetch(
            _KEYWORDS.format(schema=status.schema),
            words,
            float(status.chunks),
            CANDIDATES,
        )
        return [row["id"] for row in rows]

    async def _load(self, status: IndexStatus, scores: dict[int, float]) -> list[Hit]:
        rows = await self._pool.fetch(
            f'SELECT {_HIT} FROM "{status.schema}".chunks WHERE id = ANY($1::bigint[])',
            list(scores),
        )
        return [Hit(*row, score=scores[row["id"]]) for row in rows]

    async def _show_code(
        self, status: IndexStatus, files: list[FileResult], vector: bytes | None
    ) -> None:
        """Leave out pieces with nothing but imports, which are often found by the file's name.

        A file that has no others shows its functions that are closest to the question instead.
        """
        bare = {}
        for file in files:
            telling = [hit for hit in file.hits if hit.symbol or not says_nothing(hit.content)]
            if telling:
                file.hits = telling
            else:
                bare[file.path] = file
        if not bare:
            return
        order = "embedding <=> $3" if vector else "start_line"
        rows = await self._pool.fetch(
            _CLOSEST.format(schema=status.schema, order=order),
            *(list(bare), _INSTEAD, *([vector] if vector else [])),
        )
        for path, file in bare.items():
            file.hits = [Hit(*row) for row in rows if row["path"] == path] or file.hits

    def _weight(self, hit: Hit, about: set[str]) -> float:
        """Prefer implementation code, unless the question asks for something else."""
        return 1.0 if hit.category in about else self._settings.category_weight(hit.category)

    async def _rerank(
        self, reranker: Reranker, question: str, hits: list[Hit], about: set[str]
    ) -> list[Hit]:
        """Give the reranker one vote next to the two searches. Letting it decide does worse."""
        head = hits[:_RERANKED]
        documents = [f"{hit.path} {hit.symbol}\n{hit.content}" for hit in head]
        relevance = await reranker.scores(question, documents) if head else None
        if relevance is None:
            return hits
        order = sorted(range(len(head)), key=lambda index: -relevance[index])
        for rank, index in enumerate(order, 1):
            hit = head[index]
            head[index] = replace(hit, score=hit.score + self._weight(hit, about) * _vote(rank))
        return sorted(head + hits[_RERANKED:], key=_best_first)

    async def _graph(self, status: IndexStatus) -> ImportGraph:
        revision, graph = self._graphs.get(status.schema, (-1, None))
        if graph is None or revision != status.revision or not status.revision:
            rows = await self._pool.fetch(f'SELECT path, imports FROM "{status.schema}".files')
            names = {row["path"]: row["imports"] for row in rows}
            types: dict[str, str] = {}
            if any(path.endswith(".swift") for path in names):
                types = dict(await self._pool.fetch(_SWIFT_TYPES.format(schema=status.schema)))
            graph = await asyncio.to_thread(lambda: ImportGraph(names, _go_module(status), types))
            self._graphs[status.schema] = (status.revision, graph)
        return graph


def _clean(text: str) -> str:
    """Without what neither PostgreSQL nor a request can hold: zero bytes, and halves of emoji."""
    return text.replace("\0", " ").encode(errors="replace").decode()


def _vote(rank: int) -> float:
    return 1 / (_RANK_OFFSET + rank)


def _best_first(hit: Hit) -> tuple[float, str, int]:
    return -hit.score, hit.path, hit.start_line


def _best_files(hits: Sequence[Hit], limit: int) -> list[FileResult]:
    """Group hits, given best first. A file with several good matches beats one with a single."""
    files: dict[str, FileResult] = {}
    scores: dict[str, float] = defaultdict(float)
    for hit in hits:
        file = files.setdefault(hit.path, FileResult(hit.path, []))
        scores[hit.path] += hit.score * _NEXT_PIECE ** len(file.hits)
        file.hits.append(hit)
    return sorted(files.values(), key=lambda file: -scores[file.path])[:limit]


def _go_module(status: IndexStatus) -> str:
    """The module path from go.mod, which Go puts in front of the project's own imports."""
    try:
        text = (status.root / "go.mod").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""
    found = re.search(r"^module\s+(\S+)", text, re.MULTILINE)
    return found[1].strip('"') if found else ""
