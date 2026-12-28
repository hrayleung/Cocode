"""Cocode: an MCP server that finds code by meaning."""

import os

__version__ = "0.2.0"  # pyproject.toml reads it from here

# CocoIndex reports usage at import and on every update. This tool reads private code, so it
# stays quiet unless the user opts in by setting this to 0.
os.environ.setdefault("COCOINDEX_DISABLE_USAGE_TRACKING", "1")
