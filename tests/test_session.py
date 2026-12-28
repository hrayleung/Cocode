"""The protocol, checked with the official SDK's types and client, and with real processes."""

import asyncio
import inspect
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters
from mcp_types import CallToolResult, DiscoverResult, InitializeResult, ListToolsResult

from cocode_mcp import session
from cocode_mcp.engine import Engine, ToolError
from cocode_mcp.server import TOOLS, receive

from .wire import MemoryWire, connected

MODERN = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {},
}
SEARCH = "codebase_retrieval_full"


def request(method, params=None, number=1, meta=None):
    params = dict(params or {})
    if meta:
        params["_meta"] = meta
    message = {"jsonrpc": "2.0", "id": number, "method": method, "params": params}
    return json.dumps(message).encode() + b"\n"


def reply_to(*args, **options):
    return receive(request(*args, **options))[1]


# --- What can be said without any work --------------------------------------------------------


def test_modern_clients():
    found = DiscoverResult.model_validate(reply_to("server/discover", meta=MODERN)["result"])
    assert found.supported_versions == ["2026-07-28"]
    assert found.capabilities.tools and not found.capabilities.prompts
    assert "Use grep when you already have the exact name" in found.instructions
    listed = reply_to("tools/list", meta=MODERN)["result"]
    assert [tool.name for tool in ListToolsResult.model_validate(listed).tools] == [
        "codebase_retrieval_full",
        "clear_index",
    ]
    assert listed["resultType"] == "complete" and listed["ttlMs"] > 0


@pytest.mark.parametrize(
    ("asked", "agreed"),
    [("2024-11-05", "2024-11-05"), ("2025-11-25", "2025-11-25"), ("1999-01-01", "2025-11-25")],
)
def test_older_clients(asked, agreed):
    result = reply_to("initialize", {"protocolVersion": asked})["result"]
    assert InitializeResult.model_validate(result).protocol_version == agreed
    assert set(result) == {"protocolVersion", "serverInfo", "capabilities", "instructions"}
    assert set(reply_to("tools/list")["result"]) == {"tools"}
    assert reply_to("ping")["result"] == {}


def test_what_cannot_be_served():
    """The codes are those of the specification."""
    future = {**MODERN, "io.modelcontextprotocol/protocolVersion": "2031-01-01"}
    error = reply_to("tools/list", meta=future)["error"]
    assert error["code"] == -32022
    assert error["data"] == {"supported": ["2026-07-28"], "requested": "2031-01-01"}
    version_only = {k: v for k, v in MODERN.items() if k.endswith("Version")}
    for reply, code in (
        (reply_to("tools/list", meta=version_only), -32602),
        (reply_to("server/discover"), -32602),
        (reply_to("resources/list"), -32601),
        (reply_to("tools/call", {"name": "format_disk"}), -32602),
        (reply_to("tools/call", {"name": SEARCH, "arguments": [1]}), -32602),
        (receive(b"{not json}\n")[1], -32700),
        (receive(b"[" * 100_000 + b"\n")[1], -32700),
        (receive(b"\xff\n")[1], -32700),
        (receive(b"[]\n")[1], -32600),
        (receive(b'{"jsonrpc": "2.0", "id": null, "method": "ping"}\n')[1], -32600),
    ):
        assert reply["error"]["code"] == code and "result" not in reply


def test_what_needs_nothing():
    for line in (
        b"\n",
        b'{"jsonrpc": "2.0", "method": "notifications/initialized"}\n',
        b'{"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "clear_index"}}\n',  # no id
        b'{"jsonrpc": "2.0", "id": 7, "result": {}}\n',  # to something we never asked
        b"{}\n",
    ):
        assert receive(line) == ({}, None)


def test_a_waiting_server_has_loaded_next_to_nothing():
    """It runs in every session, even if nobody ever asks. Each of these takes megabytes."""
    code = "import sys, cocode_mcp.server; print(*sys.modules)"
    loaded = subprocess.check_output([sys.executable, "-c", code], text=True).split()
    heavy = {"asyncio", "typing", "dataclasses", "inspect", "ssl", "asyncpg", "httpx2", "dotenv"}
    heavy |= {"cocoindex", "numpy", "tree_sitter", "pathspec", "mcp", "pydantic", "logging"}
    assert heavy.isdisjoint(loaded)


# --- Arguments --------------------------------------------------------------------------------


def test_arguments_as_models_send_them():
    given = {"query": "q", "top_k": "5", "identifiers": '["a", "b"]', "include_tests": "true"}
    found = {"query": "q", "top_k": 5, "identifiers": ["a", "b"], "include_tests": True}
    assert session.check(SEARCH, given) == found
    assert session.check(SEARCH, {"query": "5", "identifiers": "one"}) == {
        "query": "5",
        "identifiers": ["one"],
    }
    assert session.check(SEARCH, {"query": "q", "path": None, "top_k": 5.0, "limit": 3}) == {
        "query": "q",
        "top_k": 5,
    }


@pytest.mark.parametrize(
    ("given", "problem"),
    [
        ({}, "query is missing"),
        ({"query": ""}, "query does not fit"),
        ({"query": "x" * 10_001}, "query does not fit"),
        ({"query": 5}, "query does not fit"),
        ({"query": "q", "top_k": 31}, r'top_k does not fit \{"type": "integer", "minimum": 1'),
        ({"query": "q", "top_k": True}, "top_k does not fit"),
        ({"query": "q", "top_k": "many"}, "top_k does not fit"),
        ({"query": "q", "identifiers": [1]}, "identifiers does not fit"),
        ({"query": "q", "top_k": "[" * 100_000}, "top_k does not fit"),
        ({"query": "q", "include_tests": 1}, "include_tests does not fit"),
    ],
)
def test_arguments_that_do_not_fit(given, problem):
    with pytest.raises(ToolError, match=problem):
        session.check(SEARCH, given)


def test_the_engine_knows_the_defaults_that_are_promised():
    knows = inspect.signature(Engine._search).parameters
    for name, rule in TOOLS[0]["inputSchema"]["properties"].items():
        assert knows[name].default == rule.get("default", knows[name].default)


# --- Calls ------------------------------------------------------------------------------------


class SlowEngine:
    """Takes as many seconds as the question says."""

    def __init__(self):
        self.busy = False
        self.stopped = []

    async def run(self, tool, arguments, report):
        await report("starting")
        try:
            await asyncio.sleep(float(arguments["query"]))  # not every question is a number
        except asyncio.CancelledError:
            self.stopped.append(arguments["query"])
            raise
        return f"slept {arguments['query']}"

    async def close(self):
        self.stopped.append("engine")


async def finish(wire, server):
    wire.input.put(b"")
    return await asyncio.wait_for(server, timeout=5)


async def test_calls_run_side_by_side_and_can_be_cancelled():
    wire, engine = MemoryWire(), SlowEngine()
    server = asyncio.create_task(session.work(wire, engine))
    for number, seconds in enumerate(("0.5", "0", "9", "8")):
        call = {"name": SEARCH, "arguments": {"query": seconds}}
        wire.input.put(request("tools/call", call, number, meta=MODERN))
    await asyncio.sleep(0.2)
    cancel = {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 2}}
    unclear = ({"requestId": "2"}, {"requestId": [2]}, {"requestId": 1}, {}, None)
    for message in (cancel, *({**cancel, "params": params} for params in unclear)):
        wire.input.put(json.dumps(message).encode())
    wire.input.put(request("ping", number="p", meta=MODERN))
    await asyncio.sleep(0.6)
    assert [message["id"] for message in wire.sent] == [1, "p", 0]  # and nothing about 2
    result = CallToolResult.model_validate(wire.sent[0]["result"])
    assert (result.is_error, result.content[0].text) == (False, "slept 0")
    assert engine.stopped == ["9"]
    assert await finish(wire, server) is False
    assert engine.stopped == ["9", "8", "engine"]


async def test_progress_is_only_sent_to_those_who_ask():
    wire = MemoryWire()
    server = asyncio.create_task(session.work(wire, SlowEngine()))
    call = {"name": SEARCH, "arguments": {"query": "0"}}
    wire.input.put(request("tools/call", call, 1, meta={**MODERN, "progressToken": "t"}))
    wire.input.put(request("tools/call", call, 2, meta=MODERN))
    await asyncio.sleep(0.3)
    await finish(wire, server)
    progress = {"progressToken": "t", "progress": 1, "message": "starting"}
    notifications = [m for m in wire.sent if "id" not in m]
    assert notifications == [
        {"jsonrpc": "2.0", "method": "notifications/progress", "params": progress}
    ]
    assert wire.sent.index(notifications[0]) < [m.get("id") for m in wire.sent].index(1)


async def test_every_call_gets_an_answer():
    """Even if something fails that nobody thought of."""
    wire = MemoryWire()
    server = asyncio.create_task(session.work(wire, SlowEngine()))
    wire.input.put(request("tools/call", {"name": SEARCH, "arguments": {"query": "never"}}))
    await asyncio.sleep(0.3)
    await finish(wire, server)
    result = wire.sent[0]["result"]
    assert result["isError"] is True and "bug here. ValueError" in result["content"][0]["text"]


async def test_no_rest_while_there_is_work(monkeypatch):
    monkeypatch.setattr(session, "REST_AFTER", 0.05)
    wire, engine = MemoryWire(), SlowEngine()
    engine.busy = True  # an index is updated in the background
    server = asyncio.create_task(session.work(wire, engine))
    await asyncio.sleep(0.3)
    assert not server.done()
    engine.busy = False
    call = {"name": SEARCH, "arguments": {"query": "0.3"}}
    wire.input.put(request("tools/call", call))
    assert await asyncio.wait_for(server, timeout=5) is True
    assert wire.sent[0]["result"]["content"][0]["text"] == "slept 0.3"


@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_both_generations_of_clients(mode):
    async with Client(connected(SlowEngine()), mode=mode) as client:
        assert len((await client.list_tools()).tools) == 2
        result = await client.call_tool(SEARCH, {"query": "0"})
        assert (result.is_error, result.content[0].text) == (False, "slept 0")
        result = await client.call_tool(SEARCH, {"query": "0", "top_k": 99})
        assert result.is_error and "top_k does not fit" in result.content[0].text


# --- Real processes ---------------------------------------------------------------------------

RESTLESS = Path(__file__).with_name("restless_server.py")


@pytest.mark.skipif(sys.platform == "win32", reason="a process cannot replace itself there")
@pytest.mark.parametrize(("extra", "expected"), [((), 1), (("broken",), 3)])
async def test_a_rest_gives_back_the_memory_unnoticed(extra, expected):
    """The process stays the same for the client, but starts all over. Or goes on if it cannot."""
    command = StdioServerParameters(command=sys.executable, args=[str(RESTLESS), "0.5", *extra])
    async with Client(command) as client:

        async def call():
            result = await client.call_tool(SEARCH, {"query": "anything"})
            return tuple(map(int, result.content[0].text.split()))

        process, calls = await call()
        assert calls == 1 and await call() == (process, 2)
        await asyncio.sleep(1.5)
        assert await call() == (process, expected)
        assert len((await client.list_tools()).tools) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="a process cannot replace itself there")
async def test_no_rest_while_the_code_is_broken(tmp_path):
    """As when the server runs from a checkout that somebody is working on."""
    package = shutil.copytree(Path(session.__file__).parent, tmp_path / "cocode_mcp")
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    command = StdioServerParameters(command=sys.executable, args=[str(RESTLESS), "0.4"], env=env)
    async with Client(command) as client:

        async def call():
            result = await client.call_tool(SEARCH, {"query": "anything"})
            return int(result.content[0].text.split()[1])

        assert await call() == 1
        code = (package / "session.py").read_text()
        (package / "session.py").write_text("this is not Python\n")
        await asyncio.sleep(1.5)
        assert await call() == 2  # still the same process
        (package / "session.py").write_text(code)
        await asyncio.sleep(1.5)
        assert await call() == 1


async def test_messages_in_pieces():
    """Pipes do not keep messages apart, and nothing else may get into them."""
    process = await asyncio.create_subprocess_exec(
        *(sys.executable, RESTLESS, "0.3"),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    long = {"name": SEARCH, "arguments": {"query": "é" * 9_000}}
    data = b"".join(
        [
            request("ping", number=1),
            request("tools/call", long, number=2),
            request("tools/call", long, number=3),
            request("ping", number=4).rstrip(b"\n"),  # the last one ends with the connection
        ]
    )
    for start in range(0, len(data), 40_000):
        process.stdin.write(data[start : start + 40_000])
        await process.stdin.drain()
        await asyncio.sleep(0.5)  # longer than it takes to rest
    process.stdin.close()
    output, log = await asyncio.wait_for(process.communicate(), timeout=10)
    assert process.returncode == 0
    replies = [json.loads(line) for line in output.splitlines()]
    assert [reply["id"] for reply in replies] == [1, 2, 3, 4] or {2, 3} == {
        reply["id"] for reply in replies[1:3]
    }
    assert len(replies) == 4 and "noise" not in output.decode()
    assert "noise" in log.decode()
