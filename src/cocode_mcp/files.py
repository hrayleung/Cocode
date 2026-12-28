"""Which files belong to a repository, and what kind of file each one is."""

from __future__ import annotations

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
        self._specs: dict[PurePath, GitIgnoreSpec | None] = {}

    @staticmethod
    def _read(path: Path) -> GitIgnoreSpec | None:
        try:
            return GitIgnoreSpec.from_lines(path.read_text(encoding="utf-8").splitlines())
        except (OSError, UnicodeDecodeError):
            return None

    def _spec(self, directory: PurePath) -> GitIgnoreSpec | None:
        if directory not in self._specs:
            self._specs[directory] = self._read(self._root / directory / ".gitignore")
        return self._specs[directory]

    def _ignored(self, path: PurePath, *, is_dir: bool) -> bool:
        suffix = "/" if is_dir else ""
        if self._defaults.match_file(path.as_posix() + suffix):
            return True
        for directory in path.parents:  # nearest first
            if spec := self._spec(directory):
                verdict = spec.check_file(path.relative_to(directory).as_posix() + suffix).include
                if verdict is not None:
                    return verdict
        return bool(self._local and self._local.match_file(path.as_posix() + suffix))

    def is_dir_included(self, path: PurePath) -> bool:
        return path == PurePath(".") or not self._ignored(path, is_dir=True)

    def is_file_included(self, path: PurePath) -> bool:
        if path.suffix.lower() not in LANGUAGES or self._ignored(path, is_dir=False):
            return False
        try:
            return (self._root / path).stat().st_size <= self._max_file_bytes
        except OSError:
            return False
