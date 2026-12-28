"""The server as an agent sees it."""

import asyncio
import functools
import inspect
import json
import os
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

import asyncpg
from mcp import Client, StdioServerParameters

from cocode_mcp.config import CocodeError, Settings
from cocode_mcp.engine import Engine, render
from cocode_mcp.indexing import IndexStatus
from cocode_mcp.search import FileResult, Hit

from .silence import Network
from .wire import connected


def with_client(test):
    """Open the client inside the test: its connection must be closed by the task that opened it."""

    @functools.wraps(test)
    async def run(settings, embedder, **fixtures):
        if "embedder" in inspect.signature(test).parameters:
            fixtures["embedder"] = embedder
        async with Client(connected(Engine(settings, embedder))) as client:
            await test(client=client, **fixtures)

    parameters = [p for name, p in inspect.signature(test).parameters.items() if name != "client"]
    names = {p.name for p in parameters}
    parameters += [
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY)
        for name in ("settings", "embedder")
        if name not in names
    ]
    run.__signature__ = inspect.Signature(parameters)
    return run


async def ask(client, query, path, **options):
    result = await client.call_tool(
        "codebase_retrieval_full", {"query": query, "path": str(path), **options}
    )
    return result.is_error, result.content[0].text


@with_client
async def test_tools(client):
    tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    assert set(tools) == {"codebase_retrieval_full", "clear_index"}  # the names from 0.1
    search = tools["codebase_retrieval_full"]
    assert search.annotations.read_only_hint is True
    assert search.input_schema["required"] == ["query"]
    assert set(search.input_schema["properties"]) >= {"query", "path", "identifiers"}


@with_client
async def test_answer(client, repo):
    failed, text = await ask(client, "how is the total price computed", repo)
    assert not failed
    assert text.startswith(f"Searched 3 files in {repo.resolve()}.\n")
    first = text.split("\n## ")[1]
    assert first.startswith("app/billing.py\nimports app/db.py\n")
    assert (
        "L4-5 function total_price\n```python\ndef total_price(items):\n    return sum(items)\n```"
        in first
    )


@with_client
async def test_answers_follow_edits(client, repo):
    await ask(client, "total price", repo)
    (repo / "app" / "billing.py").write_text(
        "def total_price(items):\n    return sum(items) * 1.2  # VAT\n"
    )
    _, text = await ask(client, "total price", repo)
    assert "# VAT" in text and "return sum(items)\n" not in text


@with_client
async def test_output_stays_within_the_budget(client, repo):
    for number in range(60):
        body = "\n".join(f"    price_{i} = load_price({i}, 'currency')" for i in range(60))
        (repo / f"price_{number}.py").write_text(f"def load_price_{number}(item):\n{body}\n")
    _, text = await ask(client, "load the price", repo, top_k=30)
    assert text.count("\n## ") == 30
    assert text.count("```python") == 2 and "Also matching" not in text  # one function per file
    assert re.search(r"\n## price_\d+\.py\n- L1-61 function load_price_\d+: `def load_price_", text)
    assert len(text) < 10_000


def test_the_limit_is_never_exceeded():
    def file(number):
        hits = [
            Hit(n, "", "", "python", "function", f"f{n}", f"def f{n}()", n, n + 9, "x" * 2_900)
            for n in range(9)
        ]
        return FileResult(f"pkg/file_{number}.py", hits, ["pkg/a.py"] * 4, ["pkg/b.py"] * 4)

    status = IndexStatus("s", Path("/project"), 1, 30, 270, note="Still indexing.")
    files = [file(number) for number in range(30)]
    whole = render(status, files, 1_000_000)
    assert whole.count("```python") == 5
    for budget in (*range(2_000, len(whole), 487), len(whole)):
        text = render(status, files, budget)
        assert len(text) <= budget
        assert text.startswith(
            "Searched 30 files in /project.\nNote: Still indexing.\n\n## pkg/file_0"
        )


def test_matches_are_never_listed_under_another_file():
    """When only the heading of a file no longer fits, its matches must go too."""

    def file(number):
        hit = Hit(1, "", "", "python", "function", f"in_{number}", "", 1, 9, "x" * 300)
        return FileResult(f"{'long/' * 12}{number}.py", [hit])

    status = IndexStatus("s", Path("/project"), 1, 30, 30)
    files = [file(number) for number in range(30)]
    for budget in range(500, len(render(status, files, 1_000_000)), 7):
        for block in render(status, files, budget).split("\n## ")[1:]:
            number = re.search(r"(\d+)\.py", block)[1]
            assert set(re.findall(r"in_(\d+)", block)) <= {number}


def test_listed_code_without_a_name_is_previewed_by_what_it_does():
    """This used to be the first line, which was often just an import."""

    def listed(hit, question="where is the video saved"):
        files = [FileResult(f"{n}", [hit]) for n in range(3)]
        text = render(IndexStatus("s", Path("/p"), 1, 3, 3), files, 5_000, question)
        return text.split("\n## 2\n")[1]

    nameless = Hit(1, "a", "", "", "text", "", "", 1, 9, "import os\n\ndef save(video):\n  pass")
    assert listed(nameless) == "- L1-9: `def save(video):`"
    begins = replace(
        nameless,
        kind="function",
        symbol="run",
        signature="def run( job )",
        content="def run(\n  job\n):",
    )
    assert listed(begins) == "- L1-9 function run: `def run( job )`"
    # Further parts of a long function would all look the same
    continues = replace(begins, content="    wait()\n    video.save()\n    return")
    assert listed(continues) == "- L1-9 function run: `video.save()`"
    section = replace(nameless, kind="section", symbol="Saving a video")
    assert listed(section) == "- L1-9 section Saving a video"


def test_swift_files_use_others_without_importing_them():
    def answer(path):
        hit = Hit(1, path, "", "", "function", "f", "", 1, 2, "code")
        return render(
            IndexStatus("s", Path("/p"), 1, 1, 1), [FileResult(path, [hit], ["b"], ["c"])], 5_000
        )

    assert "\nuses b | used by c\n" in answer("a.swift")
    assert "\nimports b | used by c\n" in answer("a.py")


def test_code_with_fences_stays_in_one_block():
    code = 'def f():\n    """Example:\n    ```\n    f()\n    ```\n    """'
    hit = Hit(1, "a.py", "", "python", "function", "f", "", 1, 6, code)
    text = render(IndexStatus("s", Path("/p"), 1, 1, 1), [FileResult("a.py", [hit])], 5_000)
    assert f"````python\n{code}\n````" in text


@with_client
async def test_progress_grows(client, embedder, repo):
    embedder.delay = 2.2
    seen = []

    async def progress(done, _total, message):
        seen.append((done, message))

    await client.call_tool(
        "codebase_retrieval_full", {"query": "price", "path": str(repo)}, progress_callback=progress
    )
    numbers = [done for done, _ in seen]
    assert numbers and numbers == sorted(set(numbers))
    assert "Indexing shop" in seen[0][1]


@with_client
async def test_a_long_index_does_not_block_other_questions(client, embedder, repo, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "a.py").write_text("def small():\n    return 1\n")
    await ask(client, "small", other)
    embedder.delay = 2.0
    slow = asyncio.create_task(ask(client, "price", repo))
    await asyncio.sleep(0.2)
    failed, _ = await asyncio.wait_for(ask(client, "small", other), timeout=1.0)
    assert not failed and not slow.done()
    assert (await slow)[0] is False


@with_client
async def test_clear_index(client, repo):
    await ask(client, "price", repo)
    result = await client.call_tool("clear_index", {"path": str(repo)})
    assert result.content[0].text.startswith("Index cleared")
    result = await client.call_tool("clear_index", {"path": str(repo)})
    assert result.content[0].text == "There was no index."


@with_client
async def test_helpful_errors(client, embedder, repo, tmp_path):
    failed, text = await ask(client, "x", tmp_path / "missing")
    assert failed and "There is no directory at" in text
    (tmp_path / "empty").mkdir()
    failed, text = await ask(client, "x", tmp_path / "empty")
    assert failed and "no source files" in text
    embedder.break_on = " "
    failed, text = await ask(client, "x", repo)
    assert failed and "the fake provider is down" in text


@with_client
async def test_a_question_is_sent_once(client, embedder, repo, monkeypatch):
    """It leaves before anything else is done, and a refusal is not asked for a second time."""
    await ask(client, "total price", repo)
    asked = []

    async def refuse(text):
        asked.append(text)
        raise CocodeError("No.")

    monkeypatch.setattr(embedder, "query", refuse)
    failed, text = await ask(client, "total\0 price", repo)
    assert not failed and "\nNote: No. Until then, results only match words" in text
    assert asked == ["total  price"]
    failed, text = await ask(client, "total price", repo / "missing")
    assert failed and "There is no directory" in text and len(asked) == 2


@with_client
async def test_an_answer_without_the_embedding_service_says_so(client, embedder, repo):
    await ask(client, "total price", repo)
    embedder.offline = True
    failed, text = await ask(client, "total price", repo)
    assert not failed and "def total_price" in text
    assert "\nNote: The fake provider is offline." in text


@with_client
async def test_every_error_names_its_cause(client, repo, monkeypatch):
    await ask(client, "price", repo)
    for error, expected in (
        (asyncpg.ConnectionDoesNotExistError("closed"), "PostgreSQL was lost (closed). Ask"),
        (asyncpg.DiskFullError("no space left"), "DiskFullError: no space left"),
        (asyncpg.UndefinedTableError("no table"), "is being rebuilt. Ask again in a moment"),
        (PermissionError(13, "not allowed", "/x"), "not allowed: '/x'"),
        (KeyError("mystery"), "Cocode has a bug here. KeyError: 'mystery'"),
    ):

        async def fail(*_args, _error=error, **_options):
            raise _error

        with monkeypatch.context() as patched:
            patched.setattr("cocode_mcp.search.Searcher.search", fail)
            failed, text = await ask(client, "price", repo)
        assert failed and expected in text
    assert (await ask(client, "price", repo))[0] is False


async def test_a_database_that_falls_silent(settings, embedder, repo, monkeypatch):
    """As when the way to a database on another computer is cut. No call may wait forever."""
    monkeypatch.setattr("cocode_mcp.db._PATIENCE", 1.0)
    monkeypatch.setattr("cocode_mcp.indexing._COUNTING", 0.5)
    monkeypatch.setattr("cocode_mcp.indexing._LOCK_ROUND", 0.5)
    network = Network(settings.database_url)
    async with network() as url:
        engine = Engine(replace(settings, database_url=url), embedder)
        async with Client(connected(engine)) as client:
            assert (await ask(client, "price", repo))[0] is False
            network.silence()
            failed, text = await asyncio.wait_for(ask(client, "price", repo), timeout=10)
            assert failed and "PostgreSQL does not answer" in text
            network.recover()
            (repo / "new.py").write_text("def added():\n    return 1\n")
            failed, text = await asyncio.wait_for(ask(client, "added", repo), timeout=20)
            assert not failed and "def added()" in text


async def test_closing_never_fails(settings, embedder, repo, monkeypatch):
    """The process is about to end or to start over. Neither may be prevented."""
    monkeypatch.setattr("cocode_mcp.engine._CLOSING", 0.2)
    for problem in (asyncpg.InterfaceError("connection is closed"), None):

        async def close(self, _problem=problem):
            if _problem:
                raise _problem
            await asyncio.sleep(60)  # a database that does not answer any more

        engine = Engine(settings, embedder)
        with monkeypatch.context() as patched:
            async with Client(connected(engine)) as client:
                assert (await ask(client, "price", repo))[0] is False
                patched.setattr(asyncpg.Pool, "close", close)


async def test_tidying_up_is_no_reason_to_fail(settings, embedder, repo, monkeypatch):
    async def fail(_self):
        raise PermissionError(13, "not allowed")

    monkeypatch.setattr("cocode_mcp.indexing.Indexer.forget_old_projects", fail)
    async with Client(connected(Engine(settings, embedder))) as client:
        assert (await ask(client, "price", repo))[0] is False


async def test_recovers_once_postgres_is_back(settings, embedder, repo):
    engine = Engine(
        Settings(database_url="postgresql://localhost:1/cocode", home=settings.home), embedder
    )
    async with Client(connected(engine)) as client:
        failed, text = await ask(client, "price", repo)
        assert failed and "PostgreSQL is not running at localhost:1/cocode" in text
        engine._settings = settings
        failed, _ = await ask(client, "price", repo)
        assert not failed


async def test_leaving_in_the_middle_of_an_update(settings, repo):
    """CocoIndex's threads would keep the process alive for 5 s, and could even crash it."""
    for number in range(300):
        (repo / f"m{number}.py").write_text(f"def task_{number}():\n    return {number}\n")
    call = {"name": "codebase_retrieval_full", "arguments": {"query": "x", "path": str(repo)}}
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call}
    for attempt in range(6):
        process = await asyncio.create_subprocess_exec(
            *(sys.executable, Path(__file__).with_name("busy_server.py")),
            *(settings.database_url, settings.home, "0.2"),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        process.stdin.write(json.dumps(message).encode() + b"\n")
        await process.stdin.drain()
        await asyncio.sleep(0.35 + attempt / 20)
        left = time.monotonic()
        process.stdin.close()
        await asyncio.wait_for(process.communicate(), timeout=10)
        assert process.returncode == 0 and time.monotonic() - left < 2


async def test_the_installed_command_over_stdio(tmp_path):
    """The real process: no key, no database, yet it starts and explains itself."""
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env |= {
        "COCODE_HOME": str(tmp_path),
        "COCOINDEX_DATABASE_URL": "postgresql://localhost:1/none",  # never the one in .env
        "EMBEDDING_PROVIDER": "google",
        "GOOGLE_API_KEY": "",
        "GEMINI_API_KEY": "",
    }
    command = Path(sys.executable).with_name("cocode")
    async with Client(
        StdioServerParameters(command=str(command), env=env, cwd=str(tmp_path))
    ) as client:
        assert len((await client.list_tools()).tools) == 2
        failed, text = await ask(client, "anything", tmp_path)
        assert failed and "No API key for Google. Set GOOGLE_API_KEY or GEMINI_API_KEY" in text
