"""The real server with an engine that needs nothing, and a rest after a moment instead of minutes.

    python restless_server.py SECONDS [broken]

Its tool answers with the number of the process, and how often this copy of it was called.
"""

import asyncio
import os
import sys

from cocode_mcp import server, session

calls = 0


class Engine:
    busy = False

    async def run(self, tool, arguments, report):
        global calls
        calls += 1
        print("noise that must not reach the client")
        child = await asyncio.create_subprocess_exec("cat")
        await child.wait()  # it would take the next request, if it could
        return f"{os.getpid()} {calls}"

    async def close(self):
        pass


session.REST_AFTER = float(sys.argv[1])
session.Engine = Engine
if "broken" in sys.argv:
    sys.executable = "/not/there/any/more"
sys.argv = sys.argv[:1]
server.main()
