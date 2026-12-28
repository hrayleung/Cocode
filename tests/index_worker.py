"""A session in a process of its own. Brings the index up to date once per line it reads.

At the end it tells whether that took CocoIndex.
"""

import asyncio
import sys
from pathlib import Path

from conftest import FakeEmbedder

from cocode_mcp import db
from cocode_mcp.config import Settings
from cocode_mcp.indexing import Indexer


async def main(url: str, home: str, repo: str, delay: str) -> None:
    pool = await db.connect(url)
    embedder = FakeEmbedder()
    embedder.delay = float(delay)
    indexer = Indexer(Settings(database_url=url, home=Path(home)), pool, embedder)
    print("ready", flush=True)
    while await asyncio.to_thread(sys.stdin.readline):
        status = await indexer.refresh(repo)
        print(status.files, status.chunks, bool(status.note), flush=True)
    await indexer.close()
    await pool.close()
    print("cocoindex" in sys.modules)


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
