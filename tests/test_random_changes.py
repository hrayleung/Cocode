"""Random edits, with sessions that compete and get killed. The index must always match the files."""

import asyncio
import os
import random
import shutil

import pytest

from cocode_mcp.db import schema_name
from cocode_mcp.files import list_files
from cocode_mcp.indexing import _computer_id, _parse, _read

from .test_indexing import ask_worker, start_worker

STEPS = 25


def code(rng):
    names = rng.sample(range(40), rng.randrange(6))
    body = "\n\n".join(f"def fn_{n}(a):\n    return a + {rng.randrange(5)}\n" for n in names)
    return rng.choice(["", "import os\n\n", "\n\n", "\ufeff"]) + body


def change(rng, root):
    """Do one thing that happens to projects."""
    files = [path for path in root.rglob("*") if path.is_file() and path.suffix in {".py", ".md"}]
    folders = [root, *(path for path in root.rglob("*") if path.is_dir())]
    target = rng.choice(folders) / f"m{rng.randrange(30)}.{rng.choice(['py', 'py', 'md'])}"
    file = rng.choice(files) if files else target
    match rng.choice(
        ["write"] * 4 + ["delete", "rename", "move", "copy", "swap", "touch", "rules"]
    ):
        case "write":
            rng.choice([file, target]).write_text(code(rng))
        case "delete":
            file.unlink(missing_ok=True)
        case "rename" if files:
            file.rename(target)
        case "move" if len(folders) > 1:
            place = root / f"d{rng.randrange(9)}"
            if not place.exists():
                rng.choice(folders[1:]).rename(place)
        case "copy" if files and file != target:
            shutil.copy2(file, target)
        case "swap" if len(files) > 1:
            other = rng.choice([path for path in files if path != file])
            first, second = file.read_bytes(), other.read_bytes()
            file.write_bytes(second)
            other.write_bytes(first)
        case "touch" if files:
            os.utime(file)
        case "rules":
            rules = rng.choice(["", "*.md\n", "m1*\n", "d1/\n", "*.md\n!m2.md\n"])
            (rng.choice(folders) / ".gitignore").write_text(rules)


@pytest.mark.parametrize("seed", [1, 2])
async def test_the_index_always_matches_the_files(settings, pool, tmp_path, seed):
    rng = random.Random(seed)
    root = (tmp_path / "project").resolve()
    for number in range(4):
        (root / f"d{number}").mkdir(parents=True)
        (root / f"d{number}" / "m1.py").write_text(code(rng))
    table = f'"{schema_name(root, _computer_id(settings.home))}".chunks'
    workers = [await start_worker(settings, root, 0.002) for _ in range(3)]
    try:
        for _ in range(STEPS):
            for _ in range(rng.randrange(1, 6)):
                change(rng, root)
            chosen = rng.randrange(3)
            if rng.random() < 0.3:  # one is killed somewhere in the middle
                workers[chosen].stdin.write(b"refresh\n")
                await asyncio.sleep(rng.random() * 0.08)
                workers[chosen].kill()
                await workers[chosen].wait()
                workers[chosen] = await start_worker(settings, root, 0.002)
            elif rng.random() < 0.3:  # all want to update while files still change
                asked = asyncio.gather(*map(ask_worker, workers))
                await asyncio.sleep(rng.random() * 0.03)
                change(rng, root)
                await asked
            reply = await asyncio.wait_for(ask_worker(rng.choice(workers)), timeout=15)

            files = {path: _read(root / path) for path in list_files(root, 500_000)}
            pieces = [
                (p, piece) for p, text in files.items() for piece in _parse(p, text, 3_000)[0]
            ]
            rows = await pool.fetch(f"SELECT path, content, start_line, end_line FROM {table}")
            assert sorted(map(tuple, rows)) == sorted(
                (path, piece.content, piece.start_line, piece.end_line) for path, piece in pieces
            )
            assert reply == f"{len(files)} {len(pieces)} False\n".encode()
    finally:
        for worker in workers:
            worker.kill()
            await worker.wait()
