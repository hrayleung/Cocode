"""The server as an agent sees it."""

import asyncio
import functools
import inspect
import os
import re
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

from cocode_mcp.config import Settings
from cocode_mcp.indexing import IndexStatus
from cocode_mcp.search import FileResult, Hit
from cocode_mcp.server import Engine, create_server, render


def with_client(test):
    """Open the client inside the test: its connection must be closed by the task that opened it."""

    @functools.wraps(test)
    async def run(settings, embedder, **fixtures):
        if "embedder" in inspect.signature(test).parameters:
            fixtures["embedder"] = embedder
        server = create_server(Engine(settings, embedder))
        async with Client(server, raise_exceptions=True) as client:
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
    assert "ctx" not in search.input_schema["properties"]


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
async def test_an_answer_without_the_embedding_service_says_so(client, embedder, repo):
    await ask(client, "total price", repo)
    embedder.offline = True
    failed, text = await ask(client, "total price", repo)
    assert not failed and "def total_price" in text
    assert "\nNote: The fake provider is offline." in text


async def test_recovers_once_postgres_is_back(settings, embedder, repo):
    engine = Engine(
        Settings(database_url="postgresql://localhost:1/cocode", home=settings.home), embedder
    )
    async with Client(create_server(engine), raise_exceptions=True) as client:
        failed, text = await ask(client, "price", repo)
        assert failed and "PostgreSQL is not running at localhost:1/cocode" in text
        engine._settings = settings
        failed, _ = await ask(client, "price", repo)
        assert not failed


async def test_the_installed_command_over_stdio(tmp_path):
    """The real process: no key, no database, yet it starts and explains itself."""
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env |= {
        "COCODE_HOME": str(tmp_path),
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
