"""The index follows the files, whatever happens to them or to the processes reading them."""

import asyncio
import shutil
import sys
from pathlib import Path

import pytest
from cocoindex.connectors import localfs

from cocode_mcp import db
from cocode_mcp.config import CocodeError, Settings
from cocode_mcp.files import RepoMatcher
from cocode_mcp.indexing import Indexer

from .conftest import FakeEmbedder

WORKER = Path(__file__).with_name("index_worker.py")


async def paths(pool, status):
    rows = await pool.fetch(
        f'SELECT DISTINCT path COLLATE "C" AS path FROM "{status.schema}".chunks ORDER BY 1'
    )
    return [row["path"] for row in rows]


async def lines(pool, status, symbol):
    return tuple(
        await pool.fetchrow(
            f'SELECT start_line, end_line FROM "{status.schema}".chunks WHERE symbol = $1', symbol
        )
    )


async def test_first_index_follows_gitignore(indexer, pool, repo):
    status = await indexer.refresh(repo)
    assert await paths(pool, status) == ["README.md", "app/billing.py", "app/db.py"]
    assert (status.files, status.revision, status.note) == (3, 1, "")
    assert await lines(pool, status, "total_price") == (4, 5)


async def test_nothing_is_sent_when_nothing_changed(indexer, embedder, repo):
    first = await indexer.refresh(repo)
    embedder.sent.clear()
    again = await indexer.refresh(repo)
    assert embedder.sent == [] and again.revision == first.revision


async def test_cocoindex_is_not_even_asked_when_nothing_changed(indexer, repo, monkeypatch):
    first = await indexer.refresh(repo)
    monkeypatch.setattr(indexer, "_update", None)  # calling it would fail
    assert await indexer.refresh(repo) == first


async def test_the_shortcut_sees_the_same_files_as_cocoindex(tmp_path):
    """Otherwise a change in a file that only CocoIndex sees would go unnoticed."""
    root, outside = tmp_path / "project", tmp_path / "shared"
    files = {
        root / ".gitignore": "build/\n*.gen.py\n/local.py\n!keep.gen.py\n",
        root / "local.py": "",
        root / "app" / "local.py": "",
        root / "app" / "a.gen.py": "",
        root / "app" / "keep.gen.py": "",
        root / "app" / ".gitignore": "!a.gen.py\nsecret/\n",
        root / "app" / "secret" / "s.py": "",
        root / "app" / "build" / "out.py": "",
        root / "app" / "notes.txt": "",
        root / "node_modules" / "x" / "index.js": "",
        root / "large.py": "#" * 2_000,
        root / ".git" / "info" / "exclude": "mine.py\n",
        root / "app" / "mine.py": "",
        outside / "util.py": "",
        outside / "deep" / "more.go": "",
    }
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (root / "linked").symlink_to(outside)
    (root / "app" / "loop").symlink_to(root)
    (root / "app" / "dangling.py").symlink_to(root / "nowhere.py")

    walk = localfs.walk_dir(root, recursive=True, path_matcher=RepoMatcher(root, 1_000))
    seen = {path async for path, _ in walk.items()}
    assert seen == {
        "app/a.gen.py",
        "app/keep.gen.py",
        "app/local.py",
        "linked/deep/more.go",
        "linked/util.py",
    }
    assert set(RepoMatcher(root, 1_000).snapshot()) == seen


async def test_a_change_behind_a_link_is_noticed(indexer, pool, repo, tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "util.py").write_text("def old_name():\n    return 'something to find'\n")
    (repo / "app" / "linked").symlink_to(shared)
    await indexer.refresh(repo)
    (shared / "util.py").write_text("def new_name():\n    return 'something to find'\n")
    assert await lines(pool, await indexer.refresh(repo), "new_name") == (1, 2)


async def test_editing_one_function_sends_only_that_function(indexer, pool, embedder, repo):
    file = repo / "app" / "billing.py"
    file.write_text(file.read_text() + "\n\ndef refund(order):\n    return -order.total\n")
    first = await indexer.refresh(repo)
    embedder.sent.clear()
    file.write_text(file.read_text().replace("-order.total", "-order.total * 0.9"))
    second = await indexer.refresh(repo)
    assert len(embedder.sent) == 1 and "0.9" in embedder.sent[0]
    assert second.revision > first.revision


async def test_moving_code_updates_lines_without_sending_anything(indexer, pool, embedder, repo):
    await indexer.refresh(repo)
    embedder.sent.clear()
    file = repo / "app" / "db.py"
    file.write_text("\n\n\n" + file.read_text())
    status = await indexer.refresh(repo)
    assert await lines(pool, status, "connect_database") == (4, 5)
    assert embedder.sent == []


async def test_deleted_and_renamed_files(indexer, pool, repo):
    await indexer.refresh(repo)
    (repo / "app" / "db.py").unlink()
    (repo / "app" / "billing.py").rename(repo / "app" / "invoices.py")
    status = await indexer.refresh(repo)
    assert await paths(pool, status) == ["README.md", "app/invoices.py"]
    assert await pool.fetchval(f'SELECT count(*) FROM "{status.schema}".files') == 2


async def test_changed_ignore_rules(indexer, pool, repo):
    await indexer.refresh(repo)
    (repo / ".gitignore").write_text("*.py\n!billing.py\nsecret/\n")
    (repo / "app" / ".gitignore").write_text("billing.py\n")
    (repo / "root_script.py").write_text("print('ignored by the root rules')\n")
    status = await indexer.refresh(repo)
    assert await paths(pool, status) == ["README.md"]
    (repo / "app" / ".gitignore").unlink()
    status = await indexer.refresh(repo)
    assert await paths(pool, status) == ["README.md", "app/billing.py"]


async def test_another_model_rebuilds_the_index(settings, pool, indexer, repo):
    old = await indexer.refresh(repo)
    await indexer.close()
    other = FakeEmbedder("fake:2", dimensions=32)
    second = Indexer(settings, pool, other)
    status = await second.refresh(repo)
    size = await pool.fetchval(
        f'SELECT vector_dims(embedding) FROM "{status.schema}".chunks LIMIT 1'
    )
    assert size == 32 and status.chunks == old.chunks and len(other.sent) == old.chunks
    await second.close()


async def test_lost_records_rebuild_without_paying_again(settings, pool, embedder, indexer, repo):
    first = await indexer.refresh(repo)
    await indexer.close()
    shutil.rmtree(settings.home)
    embedder.sent.clear()
    second = Indexer(settings, pool, embedder)
    status = await second.refresh(repo)
    assert (status.chunks, embedder.sent) == (first.chunks, [])
    await second.close()


async def test_a_copy_of_the_repository_costs_nothing(indexer, embedder, repo, tmp_path):
    first = await indexer.refresh(repo)
    embedder.sent.clear()
    shutil.copytree(repo, tmp_path / "worktree")
    status = await indexer.refresh(tmp_path / "worktree")
    assert status.schema != first.schema and status.chunks == first.chunks
    assert embedder.sent == []


async def test_a_provider_outage_is_reported_and_retried(indexer, pool, embedder, repo):
    await indexer.refresh(repo)
    embedder.break_on = "brand_new"
    (repo / "app" / "db.py").write_text("def brand_new():\n    return 1\n")
    status = await indexer.refresh(repo)
    assert "1 files could not be updated: the fake provider is down" in status.note
    assert await lines(pool, status, "connect_database")  # the old version is still searchable
    embedder.break_on = ""
    status = await indexer.refresh(repo)
    assert status.note == "" and await lines(pool, status, "brand_new")


async def test_total_failure_is_an_error(indexer, embedder, repo):
    embedder.break_on = " "
    with pytest.raises(CocodeError, match="the fake provider is down"):
        await indexer.refresh(repo)
    embedder.break_on = ""
    assert (await indexer.refresh(repo)).chunks


async def test_a_slow_first_index_returns_early_and_carries_on(indexer, embedder, repo):
    embedder.delay = 1.5
    reports = []

    async def report(done, message):
        reports.append(message)

    status = await indexer.refresh(repo, report, patience=0.3)
    assert "Still indexing" in status.note and reports
    status = await indexer.refresh(repo)
    assert status.note == "" and status.chunks


async def test_work_survives_a_client_that_gives_up(indexer, embedder, repo):
    embedder.delay = 0.5
    request = asyncio.create_task(indexer.refresh(repo))
    await asyncio.sleep(0.2)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    status = await indexer.refresh(repo)
    assert status.chunks and len(embedder.sent) == len(set(embedder.sent))


async def test_an_edit_made_while_indexing_is_not_missed(indexer, pool, embedder, repo):
    embedder.delay = 0.5
    first = asyncio.create_task(indexer.refresh(repo))
    await asyncio.sleep(0.25)
    (repo / "app" / "db.py").write_text("def written_during_indexing():\n    return 1\n")
    status = await indexer.refresh(repo)
    assert await lines(pool, status, "written_during_indexing")
    await first


async def test_clear(indexer, pool, settings, repo):
    status = await indexer.refresh(repo)
    assert await indexer.clear(repo) is True
    assert await pool.fetchval("SELECT to_regnamespace($1)", status.schema) is None
    assert not (settings.home / "state" / status.schema).exists()
    assert await indexer.clear(repo) is False
    assert (await indexer.refresh(repo)).chunks == status.chunks


async def test_indexes_of_deleted_folders_are_removed(
    settings, pool, embedder, indexer, repo, tmp_path
):
    worktree, elsewhere = tmp_path / "worktree", tmp_path / "elsewhere"
    for copy in (worktree, elsewhere):
        shutil.copytree(repo, copy)
    kept, gone, other = [await indexer.refresh(path) for path in (repo, worktree, elsewhere)]
    await indexer.close()
    shutil.rmtree(worktree)
    shutil.rmtree(elsewhere)
    # As if it had been indexed by another computer that uses the same database
    shutil.rmtree(settings.home / "state" / other.schema)

    fresh = Indexer(settings, pool, embedder)
    await fresh.forget_deleted_projects()
    assert await pool.fetchval("SELECT count(*) FROM cocode.indexes") == 3  # not on the first day
    await pool.execute("UPDATE cocode.indexes SET updated_at = now() - interval '2 days'")
    await fresh.forget_deleted_projects()
    left = {row["schema_name"] for row in await pool.fetch("SELECT * FROM cocode.indexes")}
    assert left == {kept.schema, other.schema}
    assert await pool.fetchval("SELECT to_regnamespace($1)", gone.schema) is None
    assert not (settings.home / "state" / gone.schema).exists()


async def test_unsuitable_paths(indexer, tmp_path):
    with pytest.raises(CocodeError, match="no directory"):
        await indexer.refresh(tmp_path / "missing")
    with pytest.raises(CocodeError, match="not a repository"):
        await indexer.refresh("/")


async def test_an_empty_folder_has_no_chunks(indexer, tmp_path):
    (tmp_path / "empty").mkdir()
    assert (await indexer.refresh(tmp_path / "empty")).chunks == 0


# --- Several processes ------------------------------------------------------------------------


async def start_worker(settings: Settings, repo: Path, delay: float):
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        WORKER,
        settings.database_url,
        settings.home,
        repo,
        str(delay),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert await process.stdout.readline() == b"ready\n"
    return process


async def test_three_sessions_at_once(settings, indexer, repo):
    workers = await asyncio.gather(*(start_worker(settings, repo, 0.2) for _ in range(3)))
    results = await asyncio.gather(*(worker.communicate() for worker in workers))
    status = await indexer.refresh(repo)
    expected = f"{status.files} {status.chunks} False\n".encode()
    assert [out for out, _ in results] == [expected] * 3, results


async def test_a_session_killed_halfway_leaves_a_usable_index(settings, indexer, pool, repo):
    whole = (await indexer.refresh(repo)).chunks
    await indexer.clear(repo)
    await pool.execute("TRUNCATE cocode.embedding_cache")
    for number in range(400):
        (repo / f"module_{number}.py").write_text(f"def task_{number}():\n    return {number}\n")

    worker = await start_worker(settings, repo, 0.3)
    table = f'"{db.schema_name(repo.resolve())}".chunks'
    written = 0
    while not written:
        await asyncio.sleep(0.01)
        if await pool.fetchval("SELECT to_regclass($1)", table):
            written = await pool.fetchval(f"SELECT count(*) FROM {table}")
    worker.kill()
    await worker.wait()
    written = await pool.fetchval(f"SELECT count(*) FROM {table}")
    assert 0 < written < whole + 400, "the worker was not stopped halfway"

    status = await indexer.refresh(repo)
    assert (status.files, status.chunks, status.note) == (403, whole + 400, "")
    assert await pool.fetchval(f"SELECT count(*) FROM {table}") == whole + 400
