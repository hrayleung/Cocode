"""The index follows the files, whatever happens to them or to the processes reading them."""

import asyncio
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import asyncpg
import httpx2
import pytest

from cocode_mcp import db
from cocode_mcp.config import CocodeError, Settings
from cocode_mcp.embeddings import VectorCache
from cocode_mcp.indexing import Indexer
from cocode_mcp.search import Searcher

from .conftest import FakeEmbedder
from .test_embeddings import google, google_reply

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


async def test_editing_one_function_sends_only_that_function(indexer, pool, embedder, repo):
    file = repo / "app" / "billing.py"
    file.write_text(file.read_text() + "\n\ndef refund(order):\n    return -order.total\n")
    first = await indexer.refresh(repo)
    embedder.sent.clear()
    file.write_text(file.read_text().replace("-order.total", "-order.total * 0.9"))
    second = await indexer.refresh(repo)
    assert len(embedder.sent) == 1 and "0.9" in embedder.sent[0]
    assert second.revision > first.revision


async def test_a_few_edits_need_one_request(indexer, embedder, repo):
    """Every further one would make the agent wait for the service once more."""
    await indexer.refresh(repo)
    embedder.requests = 0
    for number in range(20):
        (repo / f"new{number}.py").write_text(f"def added_{number}():\n    return {number}\n")
    assert (await indexer.refresh(repo)).files == 23
    assert embedder.requests == 1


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


async def test_new_content_with_an_old_time(indexer, pool, repo):
    """As when a release is unpacked whose files all have the same fixed time."""
    file = repo / "app" / "db.py"
    os.utime(file, (1_000_000_000, 1_000_000_000))
    await indexer.refresh(repo)
    file.write_text(file.read_text().replace("connect_database", "connect_to_server"))
    os.utime(file, (1_000_000_000, 1_000_000_000))
    assert await lines(pool, await indexer.refresh(repo), "connect_to_server") == (1, 2)


async def test_unusual_text(indexer, pool, repo):
    for name, data in {
        "bom.py": b"\xef\xbb\xbfdef with_mark():\n    return 1\n",
        "wide.py": "def wide():\n    return 'é'\n".encode("utf-16"),
        "latin.py": "# caf\xe9\ndef latin():\n    return 1\n".encode("latin-1"),
        "crlf.py": b"def windows():\r\n    return 1\r\n\r\nX = 1\r\n",
        "empty.py": b"",
        "video.ts": b"G\x40\x11\x00\x00binary",
    }.items():
        (repo / name).write_bytes(data)
    status = await indexer.refresh(repo)
    assert status.note == ""
    assert await lines(pool, status, "with_mark") == (1, 2)
    assert await lines(pool, status, "wide") == (1, 2)
    assert await lines(pool, status, "latin") == (1, 3)
    assert await lines(pool, status, "windows") == (1, 2)
    assert "video.ts" not in await paths(pool, status)
    query = f"""SELECT count(*) FROM "{status.schema}".chunks WHERE strpos(content, chr(13)) > 0"""
    assert await pool.fetchval(query) == 0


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


async def test_a_refused_text_only_costs_its_own_file(indexer, pool, embedder, repo, tmp_path):
    """Texts of many files, even of other projects, share one batch."""
    embedder.refuse = "unacceptable"
    for number in range(40):
        (repo / f"m{number}.py").write_text(f"def task_{number}():\n    return {number}\n")
    (repo / "bad.py").write_text("def unacceptable():\n    return 1\n")
    other = tmp_path / "other"
    shutil.copytree(repo, other, ignore=shutil.ignore_patterns("bad.py"))
    status, healthy = await asyncio.gather(indexer.refresh(repo), indexer.refresh(other))
    assert status.note == "1 files could not be updated: the fake provider refuses a text"
    assert (status.files, healthy.files, healthy.note) == (43, 43, "")


async def test_refused_texts_never_hold_up_healthy_files(settings, pool, repo):
    """With the real client: it stops early if its settings seem wrong."""

    def handler(request):
        if b"unacceptable" in request.content:
            return httpx2.Response(400, json={"error": {"message": "refused"}})
        return google_reply(request)

    indexer = Indexer(settings, pool, google(handler))
    for number in range(8):
        (repo / f"bad{number}.py").write_text(f"unacceptable = 'a rather long value {number}'\n")
    for attempt in range(6):
        (repo / "app" / "db.py").write_text(f"def attempt_{attempt}():\n    return 1\n")
        status = await indexer.refresh(repo)
        assert status.note.startswith("8 files could not be updated: Google returned an error")
        assert await lines(pool, status, f"attempt_{attempt}") == (1, 2)
    await indexer.close()


async def test_a_file_that_could_not_be_read_is_tried_again(indexer, pool, repo, monkeypatch):
    def fail(_file):
        raise OSError(24, "Too many open files")

    with monkeypatch.context() as patched:
        patched.setattr("cocode_mcp.pipeline._read", fail)
        with pytest.raises(CocodeError, match="Too many open files"):
            await indexer.refresh(repo)
    status = await indexer.refresh(repo)
    assert (status.files, status.note) == (3, "")


async def test_files_that_were_away_for_a_moment(indexer, embedder, repo, tmp_path):
    """A folder is renamed and back, or a network drive drops out. Its files look untouched."""
    for number in range(400):
        (repo / "app" / f"m{number}.py").write_text(f"def task_{number}():\n    return {number}\n")
    embedder.delay = 0.2
    update = asyncio.create_task(indexer.refresh(repo))
    await asyncio.sleep(0.25)
    (repo / "app").rename(tmp_path / "away")
    status = await update
    assert 0 < status.files < 403 and status.note == ""  # deleted files are nothing to report
    (tmp_path / "away").rename(repo / "app")
    assert (await indexer.refresh(repo)).files == 403


async def test_a_deletion_that_failed_is_tried_again(indexer, pool, repo, monkeypatch):
    """CocoIndex only logs it when the last file of a group cannot be removed."""
    await indexer.refresh(repo)
    (repo / "app" / "db.py").unlink()

    async def fail(_run, _changes):
        raise asyncpg.ConnectionDoesNotExistError("gone")

    with monkeypatch.context() as patched:
        patched.setattr("cocode_mcp.pipeline._replace", fail)
        await indexer.refresh(repo)
    status = await indexer.refresh(repo)
    assert status.files == 2
    assert await paths(pool, status) == ["README.md", "app/billing.py"]


async def test_total_failure_is_an_error(indexer, embedder, repo):
    embedder.break_on = " "
    with pytest.raises(CocodeError, match="the fake provider is down"):
        await indexer.refresh(repo)
    embedder.break_on = ""
    assert (await indexer.refresh(repo)).chunks


async def test_a_slow_first_index_returns_early_and_carries_on(indexer, embedder, repo):
    embedder.delay = 1.5
    reports = []

    async def report(message):
        reports.append(message)

    status = await indexer.refresh(repo, report, patience=0.3)
    assert "Still indexing" in status.note and reports
    status = await indexer.refresh(repo)
    assert status.note == "" and status.chunks


async def test_vectors_of_another_model_are_not_searched(settings, indexer, pool, repo):
    """A session with other settings rebuilds the index, and ours has to wait for that."""

    class Slow(FakeEmbedder):
        async def documents(self, texts):
            self.delay = 1.5 if self.requests else 0  # the first files are there at once
            return await super().documents(texts)

    for number in range(40):
        (repo / f"m{number}.py").write_text(f"def task_{number}():\n    return {number}\n")
    ours = await indexer.refresh(repo)
    other = Indexer(settings, pool, Slow("fake:2"))
    rebuild = asyncio.create_task(other.refresh(repo))
    while not (theirs := await other.refresh(repo, patience=0.05)).chunks:
        assert not rebuild.done()
    status = await indexer.refresh(repo, patience=0.05)
    assert 0 < theirs.files < ours.files and "Still indexing" in theirs.note
    assert (status.files, status.chunks) == (0, 0) and "Still indexing" in status.note
    await rebuild
    assert (await indexer.refresh(repo)).files == ours.files
    await other.close()


async def test_questions_during_a_first_index(settings, indexer, pool, embedder, repo):
    for number in range(700):
        (repo / f"m{number}.py").write_text(f"def task_{number}():\n    return {number}\n")
    embedder.delay = 0.3
    searcher = Searcher(settings, pool, embedder)
    found = 0
    while (status := await indexer.refresh(repo, patience=0.05)).note:
        assert "Still indexing" in status.note
        if status.chunks:  # must not fail, however early it is
            found += bool((await searcher.search(status, "task")).files)
    assert found and status.files == 703


async def test_many_projects_at_once(indexer, repo, tmp_path):
    """More than there are connections in the pool."""
    copies = [shutil.copytree(repo, tmp_path / f"copy{number}") for number in range(20)]
    statuses = await asyncio.wait_for(asyncio.gather(*map(indexer.refresh, copies)), timeout=30)
    assert {(status.files, status.note) for status in statuses} == {(3, "")}


async def test_a_busy_session_is_waited_for_a_moment(
    indexer, embedder, settings, repo, monkeypatch
):
    await indexer.refresh(repo)
    (repo / "new.py").write_text("def added():\n    return 1\n")
    embedder.delay = 1.0
    other = Indexer(settings, indexer._pool, embedder)
    busy = asyncio.create_task(other.refresh(repo))
    await asyncio.sleep(0.3)
    monkeypatch.setattr("cocode_mcp.indexing._LOCK_PATIENCE", 0.1)
    status = await indexer.refresh(repo)
    assert "Another session is updating this index" in status.note and status.files == 3
    monkeypatch.undo()
    status = await indexer.refresh(repo)
    assert (status.note, status.files) == ("", 4)
    await busy
    await other.close()


async def test_shutting_down_while_indexing(settings, pool, embedder, repo):
    embedder.delay = 5
    indexer = Indexer(settings, pool, embedder)
    task = asyncio.create_task(indexer.refresh(repo))
    await asyncio.sleep(0.5)
    await asyncio.wait_for(indexer.close(), timeout=3)
    with pytest.raises(asyncio.CancelledError):
        await task
    embedder.delay = 0
    second = Indexer(settings, pool, embedder)
    assert (await asyncio.wait_for(second.refresh(repo), timeout=10)).files == 3
    await second.close()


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


async def test_clearing_can_be_interrupted_at_any_time(indexer, repo):
    for attempt in range(25):
        await indexer.refresh(repo)
        task = asyncio.create_task(indexer.clear(repo))
        await asyncio.sleep(attempt / 2_000)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert (await indexer.refresh(repo)).files == 3


async def test_tables_that_vanish_are_built_again(indexer, pool, repo):
    status = await indexer.refresh(repo)
    await pool.execute(f'DROP SCHEMA "{status.schema}" CASCADE')
    again = await indexer.refresh(repo)
    assert (again.files, again.chunks, again.note) == (status.files, status.chunks, "")
    assert await paths(pool, again) == ["README.md", "app/billing.py", "app/db.py"]


async def test_revisions_are_never_used_twice(indexer, repo):
    """Searches keep what they know about a revision, such as which file uses which."""
    first = await indexer.refresh(repo)
    await indexer.clear(repo)
    assert (await indexer.refresh(repo)).revision > first.revision


async def test_an_interrupted_update_is_counted_again(settings, pool, embedder, indexer, repo):
    status = await indexer.refresh(repo)
    # What a process leaves behind that dies after changing the index, before recording it
    await pool.execute(
        "UPDATE cocode.indexes SET revision = 0, listing = NULL, files = 99, chunks = 99"
    )
    second = Indexer(settings, pool, embedder)
    again = await second.refresh(repo)
    assert (again.files, again.chunks) == (status.files, status.chunks) and again.revision
    await second.close()


async def test_sessions_do_not_keep_each_other_busy(
    settings, pool, embedder, indexer, repo, monkeypatch
):
    first = await indexer.refresh(repo)
    second = Indexer(settings, pool, embedder)
    assert await second.refresh(repo) == first  # looks at all files once, and finds no change
    for session in (indexer, second):
        monkeypatch.setattr(session, "_update", None)
        assert await session.refresh(repo) == first
    await second.close()


async def test_a_session_that_finds_nothing_to_do_stays_light(settings, indexer, repo):
    """CocoIndex takes 30 MB. It is only loaded when a file has changed."""
    await indexer.refresh(repo)
    for loaded in (b"False\n", b"True\n"):
        worker = await start_worker(settings, repo, 0)
        assert (await ask_worker(worker)).endswith(b" False\n")
        worker.stdin.close()
        assert await asyncio.wait_for(worker.stdout.read(), timeout=10) == loaded
        (repo / "new.py").write_text("def added():\n    return 1\n")


async def test_vectors_that_vanish_while_they_are_needed(indexer, pool, tmp_path, monkeypatch):
    """The rows would be missing without a word."""
    (tmp_path / "tiny").mkdir()
    (tmp_path / "tiny" / "a.py").write_text("def only():\n    return 1\n")
    ensure = VectorCache.ensure

    async def lose(self, texts):
        keys = await ensure(self, texts)
        await pool.execute("DELETE FROM cocode.embedding_cache")
        return keys

    with monkeypatch.context() as patched:
        patched.setattr(VectorCache, "ensure", lose)
        with pytest.raises(CocodeError, match="Vectors disappeared while they were being used"):
            await indexer.refresh(tmp_path / "tiny")
    assert (await indexer.refresh(tmp_path / "tiny")).files == 1


async def test_an_index_in_use_is_kept(settings, pool, embedder, indexer, repo):
    """Even if its files never change."""
    await indexer.refresh(repo)
    await pool.execute("UPDATE cocode.indexes SET used_at = now() - interval '29 days'")
    await indexer.refresh(repo)
    await pool.execute("UPDATE cocode.indexes SET used_at = used_at - interval '29 days'")
    await indexer.forget_old_projects()
    assert await pool.fetchval("SELECT count(*) FROM cocode.indexes") == 1


async def test_two_computers_with_one_database(settings, pool, embedder, indexer, repo):
    """Both have a project at the same path, but not the same files."""
    laptop = await indexer.refresh(repo)
    (repo / "app" / "billing.py").unlink()
    desktop = Indexer(replace(settings, home=settings.home / "desktop"), pool, embedder)
    status = await desktop.refresh(repo)
    assert await paths(pool, status) == ["README.md", "app/db.py"]
    assert "app/billing.py" in await paths(pool, laptop)
    await desktop.close()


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
    await fresh.forget_old_projects()
    assert await pool.fetchval("SELECT count(*) FROM cocode.indexes") == 3  # not on the first day
    await pool.execute("UPDATE cocode.indexes SET used_at = now() - interval '2 days'")
    await fresh.forget_old_projects()
    left = {row["schema_name"] for row in await pool.fetch("SELECT * FROM cocode.indexes")}
    assert left == {kept.schema, other.schema}
    assert await pool.fetchval("SELECT to_regnamespace($1)", gone.schema) is None
    assert not (settings.home / "state" / gone.schema).exists()

    # Nobody can tell whether another computer still exists. A month without use has to do
    await pool.execute("UPDATE cocode.indexes SET used_at = now() - interval '31 days'")
    await fresh.forget_old_projects()
    assert await pool.fetchval("SELECT count(*) FROM cocode.indexes") == 0
    assert (await fresh.refresh(repo)).files == 3
    await fresh.close()


async def test_unsuitable_paths(indexer, tmp_path):
    with pytest.raises(CocodeError, match="no directory"):
        await indexer.refresh(tmp_path / "missing")
    with pytest.raises(CocodeError, match="not a project"):
        await indexer.refresh("/")


async def test_the_home_folder_is_never_indexed(indexer, tmp_path, monkeypatch):
    (tmp_path / "real").mkdir()
    (tmp_path / "me").symlink_to(tmp_path / "real")
    monkeypatch.setenv("HOME", str(tmp_path / "me"))
    for path in ("~", tmp_path / "me", tmp_path / "real"):
        with pytest.raises(CocodeError, match="not a project"):
            await indexer.refresh(path)


@pytest.mark.skipif(sys.platform != "darwin", reason="elsewhere these are two folders")
async def test_one_index_however_the_path_is_spelled(indexer, repo):
    first = await indexer.refresh(repo)
    second = await indexer.refresh(repo.with_name("SHOP"))
    assert second == first and second.root.name == "shop"


async def test_the_reason_for_a_slow_index_is_named(indexer, embedder, repo):
    embedder.delay = 1
    embedder.trouble = "Google is overloaded"
    status = await indexer.refresh(repo, patience=0.1)
    assert "It is slow because Google is overloaded. Ask again in a minute." in status.note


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
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert await process.stdout.readline() == b"ready\n"
    return process


async def ask_worker(worker) -> bytes:
    worker.stdin.write(b"refresh\n")
    return await worker.stdout.readline()


async def test_three_sessions_at_once(settings, indexer, repo):
    workers = await asyncio.gather(*(start_worker(settings, repo, 0.2) for _ in range(3)))
    results = await asyncio.gather(*map(ask_worker, workers))
    status = await indexer.refresh(repo)
    assert results == [f"{status.files} {status.chunks} False\n".encode()] * 3
    for worker in workers:
        worker.stdin.close()  # they end when their client is gone
        assert await asyncio.wait_for(worker.wait(), timeout=10) == 0


async def test_a_session_killed_halfway_leaves_a_usable_index(settings, indexer, pool, repo):
    whole = (await indexer.refresh(repo)).chunks
    await indexer.clear(repo)
    await pool.execute("TRUNCATE cocode.embedding_cache")
    for number in range(400):
        (repo / f"module_{number}.py").write_text(f"def task_{number}():\n    return {number}\n")

    worker = await start_worker(settings, repo, 0.3)
    worker.stdin.write(b"refresh\n")
    computer = (settings.home / "id").read_text()
    table = f'"{db.schema_name(repo.resolve(), computer)}".chunks'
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


async def test_a_killed_session_does_not_block_the_others(settings, tmp_path):
    """On macOS, whoever has CocoIndex's records open waits forever if their writer is killed."""
    project = tmp_path / "project"
    project.mkdir()

    def edit(version):
        for number in range(400):
            code = f"def task_{number}():\n    return {version}\n"
            (project / f"m{number}.py").write_text(code)

    edit(0)
    survivor = await start_worker(settings, project, 0.001)
    try:
        assert await ask_worker(survivor) == b"400 400 False\n"
        for attempt in range(1, 6):
            edit(attempt)
            victim = await start_worker(settings, project, 0.001)
            victim.stdin.write(b"refresh\n")
            await asyncio.sleep(0.08 * attempt)  # somewhere in the middle of its work
            victim.kill()
            await victim.wait()
            answer = await asyncio.wait_for(ask_worker(survivor), timeout=15)
            assert answer == b"400 400 False\n"
    finally:
        survivor.kill()
        await survivor.wait()
