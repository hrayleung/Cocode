"""A network between cocode and PostgreSQL that can fall silent without closing any connection."""

import asyncio
import contextlib
from urllib.parse import parse_qs, urlsplit


class Network:
    def __init__(self, url: str) -> None:
        self._target = urlsplit(url)
        self._open = asyncio.Event()
        self._open.set()
        self._tasks: set[asyncio.Task[None]] = set()

    def silence(self) -> None:
        self._open.clear()

    def recover(self) -> None:
        self._open.set()

    async def _connect(self):
        if folder := parse_qs(self._target.query).get("host"):
            return await asyncio.open_unix_connection(f"{folder[0]}/.s.PGSQL.5432")
        return await asyncio.open_connection(self._target.hostname, self._target.port or 5432)

    async def _forward(self, reader, writer) -> None:
        with contextlib.suppress(OSError):
            while data := await reader.read(65_536):
                await self._open.wait()
                writer.write(data)
                await writer.drain()
        writer.close()

    async def _serve(self, reader, writer) -> None:
        await self._open.wait()
        server_reader, server_writer = await self._connect()
        for one, other in ((reader, server_writer), (server_reader, writer)):
            task = asyncio.create_task(self._forward(one, other))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    @contextlib.asynccontextmanager
    async def __call__(self):
        """Gives the address that leads through this network."""
        server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        user = self._target.netloc.rpartition("@")[0]
        try:
            yield f"postgresql://{user}@127.0.0.1:{port}{self._target.path}"
        finally:
            server.close()
            for task in list(self._tasks):
                task.cancel()
