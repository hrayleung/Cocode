"""The server at work: runs tool calls side by side until the client leaves or falls silent."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sys
import threading
from typing import Any

from .engine import Engine, ToolError
from .server import TOOLS, Wire, meta, receive, success

logger = logging.getLogger(__name__)

# Seconds without a message after which the memory is given back. Loading everything again takes
# 0.2 s. On Windows, a process cannot replace itself
REST_AFTER = None if sys.platform == "win32" else 300

_TYPES = {"string": str, "integer": int, "boolean": bool, "array": list}


def serve(wire: Wire, request: dict) -> bool:
    """Carry out a tool call, and all that follow. Returns whether the client is still there."""
    # stdout carries the protocol, so logs go to stderr
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, format="%(name)s: %(message)s")
    return asyncio.run(work(wire, Engine(), request))


async def work(wire: Wire, engine: Engine, request: dict | None = None) -> bool:
    loop = asyncio.get_running_loop()
    inbox: asyncio.Queue[bytes | None] = asyncio.Queue()
    running: dict[str | int, asyncio.Task[None]] = {}
    # Held by the thread that writes. A lock of asyncio would be released if the call is cancelled,
    # and the next message would end up in the middle of this one
    writing = threading.Lock()

    def write(message: dict) -> None:
        with writing, contextlib.suppress(OSError):  # the client is gone, as reading will tell
            wire.send(message)

    async def send(message: dict) -> None:
        await asyncio.to_thread(write, message)

    async def call(request: dict) -> None:
        params, token, ticks = request["params"], meta(request).get("progressToken"), 0

        async def report(message: str) -> None:
            nonlocal ticks
            ticks += 1  # must grow with every report, even while one file is slow
            if token is not None:
                progress = {"progressToken": token, "progress": ticks, "message": message}
                await send(
                    {"jsonrpc": "2.0", "method": "notifications/progress", "params": progress}
                )

        try:
            arguments = check(params["name"], params.get("arguments") or {})
            text, failed = await engine.run(params["name"], arguments, report), False
        except ToolError as error:
            text, failed = str(error), True
        except Exception as error:  # a call must never remain without an answer
            logger.exception("Unexpected error")
            text, failed = f"Cocode has a bug here. {type(error).__name__}: {error}", True
        content = [{"type": "text", "text": text}]
        await send(success(request, content=content, isError=failed))

    def start(request: dict) -> None:
        task = running[request["id"]] = asyncio.create_task(call(request))
        task.add_done_callback(lambda _: running.pop(request["id"], None))

    def listen() -> None:
        with contextlib.suppress(RuntimeError):  # the loop has ended, and the process is about to
            while line := wire.read(REST_AFTER):
                loop.call_soon_threadsafe(inbox.put_nowait, line)
            loop.call_soon_threadsafe(inbox.put_nowait, line)

    def start_listening() -> None:
        # Not a thread of asyncio: it would be waited for at the end, and may wait for ever itself
        threading.Thread(target=listen, name="cocode-listener", daemon=True).start()

    if request:
        start(request)
    start_listening()
    try:
        while (line := await inbox.get()) != b"":
            if line is None:
                if running or engine.busy:
                    start_listening()
                    continue
                return True
            message, reply = receive(line)
            if reply:
                await send(reply)
            elif message.get("method") == "tools/call":
                start(message)
            elif message:
                params = message.get("params")
                cancelled = params.get("requestId") if isinstance(params, dict) else None
                if type(cancelled) in {str, int} and (task := running.get(cancelled)):
                    task.cancel()
        return False
    finally:
        tasks = list(running.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await engine.close()


def check(tool: str, given: dict[str, Any]) -> dict[str, Any]:
    """The arguments of a call, if they fit what the tool says about itself."""
    schema = next(t["inputSchema"] for t in TOOLS if t["name"] == tool)
    found = {}
    for name, rule in schema["properties"].items():
        value, kind = given.get(name), rule["type"]
        if value is None:
            if name in schema.get("required", ()):
                raise ToolError(f"The argument {name} is missing.")
            continue
        if isinstance(value, str) and kind != "string":  # models send "8" or '["a", "b"]' at times
            try:
                value = json.loads(value)
            except (ValueError, RecursionError):
                value = [value] if kind == "array" else value
        if kind == "integer" and isinstance(value, float) and value.is_integer():
            value = int(value)
        fits = type(value) is _TYPES[kind]
        if fits and kind == "array":
            fits = all(isinstance(item, str) for item in value)
        if fits and kind == "integer":
            fits = rule["minimum"] <= value <= rule["maximum"]
        if fits and "maxLength" in rule:
            fits = rule["minLength"] <= len(value) <= rule["maxLength"]
        if not fits:
            wanted = {k: v for k, v in rule.items() if k not in {"description", "default"}}
            raise ToolError(f"The argument {name} does not fit {json.dumps(wanted)}.")
        found[name] = value
    return found
