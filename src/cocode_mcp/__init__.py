"""Cocode: an MCP server that finds code by meaning."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("cocode-mcp")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0"
