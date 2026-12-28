"""Measures how to ask about something with several steps: all at once, or step by step.

    python evals/flows.py

flows.jsonl holds questions such as "how does an image get from a URL to the screen", the steps in
them, and the files that carry them out. Those were looked up with grep before the first search.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Iterator, Sequence
from dataclasses import replace
from itertools import zip_longest
from pathlib import Path

from cocode_mcp import db
from cocode_mcp.config import Settings
from cocode_mcp.embeddings import Embedder
from cocode_mcp.engine import render
from cocode_mcp.indexing import Indexer
from cocode_mcp.search import FileResult, Searcher
from run import DATABASE, FOLDER, checkout, home

# Name -> files per answer, whether to ask step by step, and whether to join the answers in one
WAYS = {
    "one question, 8 files": (8, False, False),
    "one question, 15 files": (15, False, False),
    "one question, 30 files": (30, False, False),
    "a question per step, 3 files each": (3, True, False),
    "a question per step, 5 files each": (5, True, False),
    "a question per step, 8 files each": (8, True, False),
    "a question per step, joined to 8 files": (8, True, True),
    "a question per step, joined to 15 files": (15, True, True),
}


def in_turn(answers: Sequence[list[FileResult]], limit: int) -> list[FileResult]:
    """The best file of every answer, then the second one of each, and so on."""

    def files() -> Iterator[FileResult]:
        for place in zip_longest(*answers):
            yield from filter(None, place)

    return list({file.path: file for file in reversed(list(files()))}.values())[::-1][:limit]


async def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--database", default=DATABASE)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    arguments = parser.parse_args()
    lines = (Path(__file__).parent / "flows.jsonl").read_text().splitlines()
    flows = [json.loads(line) for line in lines]
    settings = replace(
        Settings.from_env(),
        database_url=arguments.database,
        home=home(arguments.folder, arguments.database),
    )
    pool = await db.connect(settings.database_url)
    embedder = Embedder.from_settings(settings)
    indexer = Indexer(settings, pool, embedder)
    searcher = Searcher(settings, pool, embedder)
    try:
        status = await indexer.refresh(checkout("kingfisher", arguments.folder), patience=3600)
        # All vectors at once, because the service answers slowly
        await asyncio.gather(
            *(embedder.query(q) for f in flows for q in (f["question"], *f["steps"]))
        )
        print("| | Right files found | Characters |\n|---|---|---|")
        for name, (limit, split, joined) in WAYS.items():
            found = total = size = 0
            for flow in flows:
                questions = flow["steps"] if split else [flow["question"]]
                count = 30 if joined else limit
                results = [await searcher.search(status, q, limit=count) for q in questions]
                answers = [result.files for result in results]
                if joined:
                    answers = [in_turn(answers, limit)]
                right = set(flow["files"])
                found += len(right & {file.path for answer in answers for file in answer})
                total += len(right)
                for question, answer in zip(questions, answers, strict=False):
                    asked = " ".join(questions) if joined else question
                    size += len(render(status, answer, settings.output_chars, asked))
            print(
                f"| {name} | {found} of {total} ({found / total:.0%}) | {size / len(flows):,.0f} |"
            )
    finally:
        await indexer.close()
        await pool.close()
        await embedder.close()


if __name__ == "__main__":
    asyncio.run(main())
