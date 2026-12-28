"""The front of the server: everything a client wants to know before it calls a tool.

Every session of Claude Code starts a server, and most of them are never asked anything. So this
module imports next to nothing: a waiting server takes 7 MB and starts in 0.03 s. The rest is
loaded with the first tool call.

It speaks the Model Context Protocol over stdin and stdout, as much of it as two tools need. The
official SDK would take 56 MB and 0.4 s for that. The tests use its client, so that both agree.
https://modelcontextprotocol.io/specification/2026-07-28/basic
"""

from __future__ import annotations

import json
import os
import select
import sys

from . import __version__

INSTRUCTIONS = """\
Start with codebase_retrieval_full when a task or question describes what code does and you do not \
know yet where that code is: a bug report, "how does login work", "where are failed payments \
retried". One call returns the functions that matter in full, with file paths and line numbers. \
Ask about one thing per call. To follow something through several steps, such as a file that is \
downloaded, stored and shown, make one call per step, all at once: a single question about \
everything mostly finds its main topic. Use grep when you already have the exact name or string, \
or need every occurrence of it."""

_PATH = {
    "type": "string",
    "description": "Folder of the project. Defaults to the current directory.",
}

TOOLS = [
    {
        "name": "codebase_retrieval_full",
        "title": "Search code by meaning",
        "description": """\
Find the code behind a task or question, described in plain words.

The first step when you know what the code does but not where it is, as with a bug report or "how \
does login work". Searches by meaning and by words at once, so there is no need to guess names. \
Returns the best functions in full, grouped by file, with line numbers and the files each one \
imports or is used by. Always matches the files on disk. If you already have an exact name or \
string, use grep.

Finds one thing at a time. For something with several steps, make a call per step, all at once.""",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 10_000,
                    "description": "What the code does, or the task itself, in plain words. One "
                    "topic or step, not a list of them.",
                },
                "path": _PATH,
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 30,
                    "default": 8,
                    "description": "How many files to return.",
                },
                "identifiers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Names that may appear in the code, if you can guess any.",
                },
                "include_tests": {
                    "type": "boolean",
                    "default": False,
                    "description": "Rank tests as high as other code.",
                },
            },
            "required": ["query"],
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "clear_index",
        "title": "Clear a search index",
        "description": """\
Delete a project's search index, so that the next search rebuilds it.

Rarely needed, because every search updates the index. Source files are not touched.""",
        "inputSchema": {"type": "object", "properties": {"path": _PATH}},
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
]

# Since 2026-07-28 every request names the version it uses. Before, "initialize" settled it once
_MODERN = ["2026-07-28"]
_LEGACY = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]

_VERSION = "io.modelcontextprotocol/protocolVersion"
_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
_ME = {"name": "cocode", "version": __version__}
_ABOUT_ME = {"capabilities": {"tools": {}}, "instructions": INSTRUCTIONS}
_CACHING = {"ttlMs": 3_600_000, "cacheScope": "public"}


# --- Messages ---------------------------------------------------------------------------------


def receive(line: bytes) -> tuple[dict, dict | None]:
    """Read one message: gives a tool call or cancellation to act on, or else the reply, if any."""
    try:
        message = json.loads(line)
    except (ValueError, RecursionError):
        return {}, _failure({}, -32700, "This is not JSON.") if line.strip() else None
    if not isinstance(message, dict):
        return {}, _failure({}, -32600, "Every line must hold one message.")
    if "method" not in message:  # an answer, though we never ask
        return {}, None
    if "id" not in message:
        return message if message["method"] == "notifications/cancelled" else {}, None
    if type(message["id"]) not in {str, int}:
        return {}, _failure({}, -32600, "The id of a request must be a string or a number.")
    reply = _reply(message)
    return {} if reply else message, reply


def meta(message: dict) -> dict:
    """What a request says about itself."""
    params = message.get("params")
    found = params.get("_meta") if isinstance(params, dict) else None
    return found if isinstance(found, dict) else {}


def success(request: dict, **result: object) -> dict:
    if _VERSION in meta(request):  # earlier versions do not know these fields
        about = {"io.modelcontextprotocol/serverInfo": _ME}
        result = {"resultType": "complete", **result, "_meta": about}
    return {"jsonrpc": "2.0", "id": request["id"], "result": result}


def _failure(request: dict, code: int, message: str, **data: object) -> dict:
    error = {"code": code, "message": message} | ({"data": data} if data else {})
    return {"jsonrpc": "2.0", "id": request.get("id"), "error": error}


def _reply(request: dict) -> dict | None:
    """The answer to a request, or None if it is a tool call that can be carried out."""
    method, about = request["method"], meta(request)
    params = request.get("params") or {}
    if _VERSION in about or method == "server/discover":
        if missing := [key for key in (_VERSION, _CAPABILITIES) if key not in about]:
            return _failure(request, -32602, f"_meta lacks {' and '.join(missing)}.")
        if about[_VERSION] not in _MODERN:
            details = {"supported": _MODERN, "requested": about[_VERSION]}
            return _failure(request, -32022, "Unsupported protocol version", **details)
    if not isinstance(params, dict):
        return _failure(request, -32602, "params must be an object.")
    match method:
        case "server/discover":
            return success(request, supportedVersions=_MODERN, **_ABOUT_ME, **_CACHING)
        case "initialize":
            wanted = params.get("protocolVersion")
            version = wanted if wanted in _LEGACY else _LEGACY[0]
            return success(request, protocolVersion=version, serverInfo=_ME, **_ABOUT_ME)
        case "tools/list":
            return success(request, tools=TOOLS, **(_CACHING if about.get(_VERSION) else {}))
        case "ping":
            return success(request)
        case "tools/call":
            if params.get("name") not in [tool["name"] for tool in TOOLS]:
                return _failure(request, -32602, f"Unknown tool: {params.get('name')}")
            if not isinstance(params.get("arguments") or {}, dict):
                return _failure(request, -32602, "arguments must be an object.")
            return None
    return _failure(request, -32601, f"Method not found: {method}")


# --- The connection ---------------------------------------------------------------------------


class Wire:
    """The two ends of the connection to the client.

    Nothing else may read or write there. So they get new places, and in the old ones a program
    that is started finds an empty input, and a stray print() ends up in the log.
    """

    def __init__(self) -> None:
        self._input, self._output = os.dup(0), os.dup(1)
        self._rest = b""
        self._hide()

    def _hide(self) -> None:
        nothing = os.open(os.devnull, os.O_RDWR)
        os.dup2(nothing, 0)
        try:
            os.dup2(2, 1)
        except OSError:  # started without stderr
            os.dup2(nothing, 1)
        os.close(nothing)
        sys.stdout.reconfigure(line_buffering=True)  # the process may end without a last flush

    # Python's own readers and writers are not used, because they can crash the process if it ends
    # while a thread is waiting in one of them

    def read(self, patience: float | None = None) -> bytes | None:
        """The next line. Empty when the client is gone, None if it said nothing for so long."""
        while b"\n" not in self._rest:
            waited_for = [self._input]
            if patience is not None and not self._rest:
                waited_for, _, _ = select.select([self._input], [], [], patience)
            if not waited_for:
                return None
            data = os.read(self._input, 65_536)
            if not data:
                line, self._rest = self._rest, b""
                return line
            self._rest += data
        line, end, self._rest = self._rest.partition(b"\n")
        return line + end

    def send(self, message: dict) -> None:
        data = memoryview(json.dumps(message, separators=(",", ":")).encode() + b"\n")
        while data:
            data = data[os.write(self._output, data) :]

    def restart(self) -> None:
        """Replace the process by a fresh one, which gives back all memory.

        The client does not notice, because nothing it said before matters for what comes next.
        Returns only if that is not possible.
        """
        import subprocess

        # The code may have changed since this process began, and may not even work right now
        test = [sys.executable, "-P", "-c", "import cocode_mcp.session"]
        try:
            if self._rest or subprocess.run(test, capture_output=True, timeout=30).returncode:
                return
            os.dup2(self._input, 0)
            os.dup2(self._output, 1)
            os.execv(sys.executable, sys.orig_argv)
        except (OSError, subprocess.SubprocessError):  # such as if cocode was removed
            self._hide()


def main() -> None:
    if len(sys.argv) > 1:
        import argparse

        parser = argparse.ArgumentParser(prog="cocode", description="Finds code by meaning (MCP).")
        parser.add_argument("--version", action="version", version=f"cocode {__version__}")
        parser.parse_args()
    wire = Wire()
    try:
        while line := wire.read():
            message, reply = receive(line)
            if reply:
                wire.send(reply)
            elif message.get("method") == "tools/call":
                from .session import serve  # now it gets serious

                if not serve(wire, message):
                    break
                wire.restart()
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    # CocoIndex's threads may still be at work. Python would wait 5 s for them, and before 3.13 it
    # could crash
    os._exit(0)


if __name__ == "__main__":
    main()
