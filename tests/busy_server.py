"""The real server and the real engine, with a fake embedding service that takes its time.

python busy_server.py DATABASE HOME DELAY
"""

import sys
from pathlib import Path

from conftest import FakeEmbedder

from cocode_mcp import server, session
from cocode_mcp.config import Settings
from cocode_mcp.engine import Engine

url, home, delay = sys.argv[1:]
embedder = FakeEmbedder()
embedder.delay = float(delay)
session.Engine = lambda: Engine(Settings(database_url=url, home=Path(home)), embedder)
sys.argv = sys.argv[:1]
server.main()
