"""Which files belong to a repository, and what kind of file each one is."""

from __future__ import annotations

import contextlib
import os
import re
from functools import lru_cache
from pathlib import Path, PurePath

from cocoindex.resources.file import FilePathMatcher
from pathspec import GitIgnoreSpec

# Files parsed into functions, classes and imports.
AST_LANGUAGES = {
    ".py": "python",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".cc": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
    ".hh": "cpp",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
}

# Files split by CocoIndex's syntax-aware splitter, without symbol names.
TEXT_LANGUAGES = {
    ".cs": "csharp",
    ".java": "java",
    ".kt": "kotlin",
    ".md": "markdown",
    ".mdx": "markdown",
    ".php": "php",
    ".rb": "ruby",
    ".scala": "scala",
    ".sh": "bash",
    ".sql": "sql",
    ".svelte": "svelte",
    ".swift": "swift",
    ".toml": "toml",
    ".vue": "vue",
    ".yaml": "yaml",
    ".yml": "yaml",
}

LANGUAGES = AST_LANGUAGES | TEXT_LANGUAGES

# Never indexed, whatever .gitignore says.
DEFAULT_EXCLUDES = (
    # Version control and agent worktrees, which hold whole copies of the repository
    ".git/",
    ".svn/",
    ".hg/",
    ".claude/worktrees/",
    # Dependencies
    "node_modules/",
    "vendor/",
    "site-packages/",
    "dist-packages/",
    ".venv/",
    "venv/",
    # Build output and caches
    "target/",
    "dist/",
    "build/",
    "out/",
    "__pycache__/",
    "*.egg-info/",
    ".eggs/",
    ".tox/",
    ".nox/",
    ".cache/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    ".next/",
    # Generated files
    "*.min.js",
    "pnpm-lock.yaml",
)

_CATEGORY_PATTERNS = {
    category: re.compile("|".join(patterns), re.IGNORECASE)
    for category, patterns in {
        "test": (
            r"(^|/)test_[^/]*\.py$",
            r"_test\.(py|go|rs)$",
            r"(^|/)conftest\.py$",
            r"\.(test|spec)\.[cm]?[jt]sx?$",
            r"(^|/)(tests?|__tests__|spec)/",
            r"_spec\.rb$",
            r"Test\.java$",
            r"Tests?\.cs$",
        ),
        "documentation": (
            r"\.(md|mdx|rst)$",
            r"(^|/)(README|CHANGELOG|CONTRIBUTING|LICENSE)",
            r"(^|/)docs?/",
        ),
        "config": (
            r"\.(ya?ml|toml|json)$",
            r"(^|/)\.[^/]*rc$",
            r"(^|/)\.env",
            r"(^|/)(Makefile$|Dockerfile|docker-compose)",
        ),
    }.items()
}


@lru_cache(maxsize=10_000)
def categorize_file(filename: str) -> str:
    """Return 'test', 'documentation', 'config' or 'implementation'."""
    path = filename.replace("\\", "/")
    for category, pattern in _CATEGORY_PATTERNS.items():
        if pattern.search(path):
            return category
    return "implementation"


def get_language_from_file(filename: str) -> str | None:
    """Return the tree-sitter language for a file, or None when it is not parsed."""
    return AST_LANGUAGES.get(PurePath(filename).suffix.lower())


class RepoMatcher(FilePathMatcher):
    """Selects source files, following the repository's own ignore rules.

    Reads every .gitignore from the root down, plus .git/info/exclude. As in Git, the file
    closest to the path decides, and '!' brings a path back.
    """

    def __init__(self, root: Path, max_file_bytes: int) -> None:
        self._root = root
        self._max_file_bytes = max_file_bytes
        self._defaults = GitIgnoreSpec.from_lines(DEFAULT_EXCLUDES)
        self._local = self._read(root / ".git" / "info" / "exclude")
        self._specs: dict[str, GitIgnoreSpec | None] = {}

    @staticmethod
    def _read(path: Path) -> GitIgnoreSpec | None:
        try:
            return GitIgnoreSpec.from_lines(path.read_text(encoding="utf-8").splitlines())
        except (OSError, UnicodeDecodeError):
            return None

    def _ignored(self, path: str) -> bool:
        """Whether a path is ignored. Folders end with a slash."""
        if self._defaults.match_file(path):
            return True
        cut = len(path) - 1
        while cut > 0:  # nearest .gitignore first
            cut = path.rfind("/", 0, cut) + 1
            folder = path[:cut]
            if folder not in self._specs:
                self._specs[folder] = self._read(self._root / folder / ".gitignore")
            if spec := self._specs[folder]:
                verdict = spec.check_file(path[cut:]).include
                if verdict is not None:
                    return verdict
            cut -= 1
        return bool(self._local and self._local.match_file(path))

    def is_dir_included(self, path: PurePath) -> bool:
        return path == PurePath(".") or not self._ignored(f"{path.as_posix()}/")

    def is_file_included(self, path: PurePath) -> bool:
        if path.suffix.lower() not in LANGUAGES or self._ignored(path.as_posix()):
            return False
        try:
            return (self._root / path).stat().st_size <= self._max_file_bytes
        except OSError:
            return False

    def snapshot(self) -> dict[str, tuple[int, int, int]]:
        """Every source file with its times and size. If two are equal, nothing changed.

        Sees the same files as CocoIndex's walk, including those behind links to folders.
        """
        found: dict[str, tuple[int, int, int]] = {}
        folders: list[tuple[str, frozenset[tuple[int, int]]]] = [("", frozenset())]
        while folders:
            folder, above = folders.pop()
            with contextlib.suppress(OSError):  # a folder that is gone or may not be read
                here = os.stat(self._root / folder)
                if (here.st_dev, here.st_ino) in above:  # a link back to where we came from
                    continue
                above |= {(here.st_dev, here.st_ino)}
                with os.scandir(self._root / folder) as entries:
                    for entry in entries:
                        path = folder + entry.name
                        if entry.is_dir():
                            if not self._ignored(f"{path}/"):
                                folders.append((f"{path}/", above))
                        elif self.is_file_included(PurePath(path)) and entry.is_file():
                            stat = entry.stat()
                            found[path] = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
        return found
