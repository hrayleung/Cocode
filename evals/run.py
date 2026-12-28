"""Measures how often a search puts the right file first, with the code that ships.

    python evals/run.py                                   # the default configuration
    python evals/run.py --methods words meaning hybrid    # one search at a time, then both
    python evals/run.py --provider mistral --repos cocode

Clones the projects below at fixed commits, indexes them, and asks the questions in
questions.jsonl. This sends their code (all of it public) to the embedding provider. The index
goes to its own database, and vectors are kept there, so repeating a run costs almost nothing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from cocode_mcp import db
from cocode_mcp.config import Settings
from cocode_mcp.embeddings import Embedder
from cocode_mcp.indexing import Indexer, IndexStatus
from cocode_mcp.rerank import Reranker
from cocode_mcp.search import Searcher

REPOS = {
    "cocode": ("hrayleung/Cocode", "0cb7d8b056d5deaa81c6f2558a39597d96129068"),
    "scrapy": ("scrapy/scrapy", "4a165508591da164393c448eebc86c9aa48081da"),
    "caddy": ("caddyserver/caddy", "0e8eb41b87ab60803d48cb2a183face3f4e4248e"),
    "core": ("vuejs/core", "86ad0764fd9f7b01cef75b4fc941b03419306bf8"),
    "kingfisher": ("onevcat/Kingfisher", "21caad71af5d1cb34ab174786e75c864fd2417bd"),
}
LIMIT = 8  # files per answer, as in the server
DATABASE = os.environ.get("COCODE_EVAL_DATABASE_URL", "postgresql://localhost/cocode_evals")
FOLDER = Path.home() / ".cache/cocode-evals"


class ByWords(Searcher):
    async def _by_meaning(self, *_: object) -> list[int]:
        return []


class ByMeaning(Searcher):
    async def _by_words(self, *_: object) -> list[int]:
        return []


METHODS = {"words": ByWords, "meaning": ByMeaning, "hybrid": Searcher, "reranked": Searcher}


@dataclass(frozen=True)
class Question:
    repo: str
    id: str
    question: str  # as somebody wrote it
    plain: str  # the same without names from the code
    files: tuple[str, ...]
    symbol: str = ""

    @property
    def held_out(self) -> bool:
        """Half of the questions are for tuning. The other half only checks the result."""
        return int(self.id.removeprefix("h"), 16) % 2 == 1

    @property
    def group(self) -> str:
        if self.repo == "kingfisher":  # came later, so the numbers of the others stay comparable
            return "Swift commits"
        return "written by hand" if self.symbol else "mined from commits"


@dataclass(frozen=True)
class Score:
    """How one ranking of files did on one question."""

    reciprocal_rank: float  # 1 for first place, 1/2 for second, ... 0 if missing
    found: float  # share of the right files that were returned

    @classmethod
    def of(cls, ranking: Sequence[str], right: Sequence[str]) -> Score:
        ranks = [ranking.index(path) + 1 for path in right if path in ranking]
        return cls(1 / min(ranks) if ranks else 0.0, len(ranks) / len(right))


def questions(repos: Sequence[str]) -> list[Question]:
    lines = (Path(__file__).parent / "questions.jsonl").read_text().splitlines()
    loaded = [json.loads(line) for line in lines]
    return [Question(**{**q, "files": tuple(q["files"])}) for q in loaded if q["repo"] in repos]


def home(folder: Path, database: str) -> Path:
    """Where the records of the indexes in this database are kept."""
    return folder / "home" / database.rsplit("/", 1)[-1]


def checkout(name: str, folder: Path) -> Path:
    slug, commit = REPOS[name]
    clone = folder / "repos" / name
    if not clone.exists():
        url = f"https://github.com/{slug}.git"
        subprocess.run(
            ["git", "clone", "-q", "--filter=blob:none", "--no-checkout", url, str(clone)],
            check=True,
        )
        subprocess.run(["git", "-C", str(clone), "checkout", "-q", commit], check=True)
    return clone


def table(rows: dict[tuple[str, ...], list[Score]], names: Sequence[str]) -> str:
    """A markdown table of averages."""
    lines = [
        f"| {' | '.join(names)} | questions | MRR | first | in top 5 | right files found |",
        "|" + "---|" * (len(names) + 5),
    ]
    for key, scores in rows.items():
        n = len(scores)
        first = sum(s.reciprocal_rank == 1 for s in scores) / n
        top5 = sum(s.reciprocal_rank >= 0.2 for s in scores) / n
        lines.append(
            f"| {' | '.join(key)} | {n} | {sum(s.reciprocal_rank for s in scores) / n:.3f} "
            f"| {first:.0%} | {top5:.0%} | {sum(s.found for s in scores) / n:.0%} |"
        )
    return "\n".join(lines)


async def run(arguments: argparse.Namespace) -> None:
    settings = replace(
        Settings.from_env(),
        database_url=arguments.database,
        home=home(arguments.folder, arguments.database),
        embedding_provider=arguments.provider,
        embedding_model=arguments.model,
        embedding_dimensions=arguments.dimensions,
        rerank="reranked" in arguments.methods,
    )
    pool = await db.connect(settings.database_url)
    embedder, reranker = Embedder.from_settings(settings), Reranker.from_settings(settings)
    indexer = Indexer(settings, pool, embedder)
    asked = [
        q
        for q in questions(arguments.repos)
        if arguments.half == "all" or q.held_out == (arguments.half == "held-out")
    ]
    results = []
    slots = asyncio.Semaphore(8)

    async def ask(searcher: Searcher, status: IndexStatus, q: Question, form: str) -> tuple:
        text = q.question if form == "as written" else q.plain
        async with slots:
            answer = await searcher.search(status, text, limit=LIMIT)
        if answer.note:
            raise SystemExit(f"The results would be wrong. {answer.note}")
        found = [file.path for file in answer.files]
        return q, form, found, Score.of(found, q.files)

    try:
        for name in arguments.repos:
            status = await indexer.refresh(checkout(name, arguments.folder), patience=3600)
            print(f"{name}: {status.files} files, {status.chunks} chunks {status.note}")
            for method in arguments.methods:
                searcher = METHODS[method](
                    settings, pool, embedder, reranker if method == "reranked" else None
                )
                # Questions written by hand contain no names to begin with
                answers = await asyncio.gather(
                    *(
                        ask(searcher, status, q, form)
                        for q in asked
                        if q.repo == name
                        for form in ("as written", "no names")[: 1 if q.symbol else 2]
                    )
                )
                results += [(method, *answer) for answer in answers]
    finally:
        await indexer.close()
        await pool.close()
        for client in (embedder, reranker):
            if client:
                await client.close()

    rows: dict[tuple[str, ...], list[Score]] = {}
    for method, q, form, _, score in sorted(results, key=lambda result: result[2]):
        rows.setdefault((q.group, form, method), []).append(score)
    print("\n" + table(rows, ("set", "form", "method")))
    if arguments.save:
        arguments.save.write_text(
            "".join(
                json.dumps({"method": m, "repo": q.repo, "id": q.id, "form": f, "found": found})
                + "\n"
                for m, q, f, found, _ in results
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["hybrid"])
    parser.add_argument("--repos", nargs="+", choices=REPOS, default=list(REPOS))
    parser.add_argument("--half", choices=("all", "tuning", "held-out"), default="all")
    parser.add_argument("--provider", default="google")
    parser.add_argument("--model", default="")
    parser.add_argument("--dimensions", type=int, default=0)
    parser.add_argument("--database", default=DATABASE)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--save", type=Path, help="write every ranking to this file")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
