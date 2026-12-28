"""Leads the client of the official SDK straight to our server, without a process in between."""

import asyncio
import contextlib
import json
import math
import queue

import anyio
from mcp.shared.message import SessionMessage
from mcp_types import jsonrpc_message_adapter

from cocode_mcp.session import work


class MemoryWire:
    """Stands in for stdin and stdout."""

    def __init__(self, deliver=lambda message: None):
        self.input: queue.Queue[bytes] = queue.Queue()
        self.sent: list[dict] = []
        self._deliver = deliver

    def read(self, patience=None):
        try:
            return self.input.get(timeout=patience)
        except queue.Empty:
            return None

    def send(self, message):
        message = json.loads(json.dumps(message))
        self.sent.append(message)
        self._deliver(message)


@contextlib.asynccontextmanager
async def connected(engine):
    """A transport for mcp.Client."""
    loop = asyncio.get_running_loop()
    replies, client_reads = anyio.create_memory_object_stream(math.inf)
    client_writes, requests = anyio.create_memory_object_stream(0)

    def deliver(message):
        parsed = jsonrpc_message_adapter.validate_python(message, by_name=False)
        loop.call_soon_threadsafe(replies.send_nowait, SessionMessage(parsed))

    wire = MemoryWire(deliver)

    async def forward():
        async for request in requests:
            text = request.message.model_dump_json(by_alias=True, exclude_unset=True)
            wire.input.put(text.encode() + b"\n")

    server, forwarder = asyncio.create_task(work(wire, engine)), asyncio.create_task(forward())
    try:
        yield client_reads, client_writes
    finally:
        wire.input.put(b"")  # the client has left
        forwarder.cancel()
        await asyncio.wait_for(server, timeout=10)
        for stream in (replies, client_reads, client_writes, requests):
            stream.close()
