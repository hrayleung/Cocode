"""Cocode: an MCP server that finds code by meaning."""

import os
from importlib.metadata import PackageNotFoundError, version

# CocoIndex reports usage at import and on every update. This tool reads private code, so it
# stays quiet unless the user opts in by setting this to 0.
os.environ.setdefault("COCOINDEX_DISABLE_USAGE_TRACKING", "1")

try:
    __version__ = version("cocode-mcp")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0"
