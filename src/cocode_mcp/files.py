"""Which files belong to a project, and what kind of file each one is."""

from __future__ import annotations

import logging
import os
import re
import stat
import subprocess
import sys
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from .config import CocodeError

if TYPE_CHECKING:
    from pathspec import GitIgnoreSpec

logger = logging.getLogger(__name__)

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
    ".swift": "swift",
}

# Files split as plain text, without symbol names.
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
    ".toml": "toml",
    ".vue": "vue",
    ".yaml": "yaml",
    ".yml": "yaml",
}

LANGUAGES = AST_LANGUAGES | TEXT_LANGUAGES

# Folders that are never searched: version control, dependencies and bundles.
_NEVER = frozenset({".git", ".svn", ".hg", "node_modules", "vendor", "dist"})
# Folders with build output and caches. If Git tracks files in one, it is ordinary source code that
# happens to have such a name: Next.js keeps its compiler in "build", CPython has a module "venv".
_UNLESS_TRACKED = frozenset(
    {
        *("target", "build", "out", "__pycache__", ".next", ".eggs"),
        *(".venv", "venv", "site-packages", "dist-packages", ".tox", ".nox"),
        *(".cache", ".pytest_cache", ".mypy_cache", ".ruff_cache"),
    }
)
_GENERATED = (".min.js", "pnpm-lock.yaml")

_ME = os.getuid() if sys.platform != "win32" else -1

# Would make Git look at another repository than the one it is asked about
_GIT_OVERRIDES = {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_PREFIX"}

# Modification time, change time and size. Changes whenever a file does.
Stamp = tuple[int, int, int]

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
            r"(?-i:Tests?)\.swift$",  # but not Latest.swift
            r"(?-i:Tests)/.*\.swift$",
        ),
        "documentation": (
            r"\.(md|mdx|rst)$",
            r"(^|/)(README|CHANGELOG|CONTRIBUTING|LICENSE)[^/.]*$",
            r"(^|/)docs?/",
        ),
        "config": (
            r"\.(ya?ml|toml|json)$",
            r"(^|/)\.[^/]*rc$",
            r"(^|/)\.env",
            r"(^|/)(Makefile|Dockerfile|docker-compose)$",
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
    return AST_LANGUAGES.get(os.path.splitext(filename)[1].lower())


def list_files(root: Path, max_bytes: int) -> dict[str, Stamp]:
    """Every source file of a project, as a path relative to root with its stamp.

    In a Git repository, Git decides what is ignored. Links are not followed: they lead to files
    that are listed anyway, or out of the project.
    """
    in_git = any(os.path.exists(folder / ".git") for folder in (root, *root.parents))
    listed = list(_git_files(root) if in_git else _plain_files(root))
    source = {folder for path, tracked in listed if tracked for folder in _output_folders(path)}
    found: dict[str, Stamp] = {}
    for path, _ in listed:
        if (
            os.path.splitext(path)[1].lower() not in LANGUAGES
            or path.endswith(_GENERATED)
            or not _NEVER.isdisjoint(path.split("/")[:-1])
            or not source.issuperset(_output_folders(path))
        ):
            continue
        try:
            path.encode()  # PostgreSQL cannot store names that are not valid text
            status = os.lstat(f"{root}/{path}")
        except (OSError, UnicodeEncodeError):  # OSError: tracked by Git, but deleted
            continue
        if stat.S_ISREG(status.st_mode) and status.st_size <= max_bytes:
            # Asking the system about every file would take longer than all the rest
            mine = status.st_uid == _ME and status.st_mode & stat.S_IRUSR
            if mine or os.access(f"{root}/{path}", os.R_OK):
                found[path] = (status.st_mtime_ns, status.st_ctime_ns, status.st_size)
    return found


def _output_folders(path: str) -> list[str]:
    """The folders above a file that are named like build output."""
    parts = path.split("/")[:-1]
    return ["/".join(parts[: i + 1]) for i, part in enumerate(parts) if part in _UNLESS_TRACKED]


def _git_files(root: Path, inside: str = "") -> Iterator[tuple[str, bool]]:
    """Files that Git does not ignore, and whether it tracks them. Includes submodules."""
    folder = root / inside
    command = ["git", "-C", str(folder), "-c", "core.fsmonitor=false", "ls-files", "-z", "-t"]
    try:
        result = subprocess.run(
            [*command, "--stage", "--others", "--exclude-standard"],
            capture_output=True,
            env={name: value for name, value in os.environ.items() if name not in _GIT_OVERRIDES},
        )
    except FileNotFoundError:
        raise CocodeError(f"{folder} is in a Git repository, but git is not installed.") from None
    if result.returncode:
        problem = result.stderr.decode(errors="replace").strip()
        raise CocodeError(f"Git could not list the files in {folder}: {problem}")
    for entry in filter(None, result.stdout.split(b"\0")):
        # "? path" for a file Git does not know, "H mode object stage<tab>path" for one it tracks
        tracked = not entry.startswith(b"?")
        details, _, name = entry[2:].partition(b"\t") if tracked else (b"", b"", entry[2:])
        path = inside + os.fsdecode(name)
        if details.startswith(b"160000") or path.endswith("/"):  # a repository of its own
            path = path.rstrip("/")
            if _belongs_to_project(root / path):
                yield from _nested_files(root, f"{path}/")
        else:
            yield path, tracked


def _nested_files(root: Path, inside: str) -> Iterator[tuple[str, bool]]:
    """Files of a repository inside the project. Without it, the rest can still be searched."""
    try:
        yield from _git_files(root, inside)
    except CocodeError as error:  # such as a worktree whose main repository was deleted
        logger.warning("Left out. %s", error)


def _belongs_to_project(folder: Path) -> bool:
    """Whether a repository inside another one is searched with it.

    Not if it is a submodule that was never fetched, or a worktree, which is a copy of a project.
    """
    marker = folder / ".git"
    try:
        # Submodules of a worktree have a path that goes on after the name of the worktree
        return marker.is_dir() or not re.search(r"/worktrees/[^/]+\s*$", marker.read_text())
    except (OSError, UnicodeDecodeError):
        return False


def _plain_files(root: Path) -> Iterator[tuple[str, bool]]:
    """Files of a folder outside Git, without those its .gitignore files name.

    It may hold repositories, for which Git is asked.
    """
    rules: dict[str, GitIgnoreSpec] = {}

    def ignored(path: str) -> bool:
        """Folders end with a slash. The nearest .gitignore decides."""
        cut = len(path) - 1
        while cut > 0:
            cut = path.rfind("/", 0, cut) + 1
            if spec := rules.get(path[:cut]):
                verdict = spec.check_file(path[cut:]).include
                if verdict is not None:
                    return verdict
            cut -= 1
        return False

    folders = [""]
    while folders:
        folder = folders.pop()
        try:
            with os.scandir(root / folder) as found:
                entries = list(found)
            if any(entry.name == ".gitignore" for entry in entries):
                text = (root / folder / ".gitignore").read_text("utf-8-sig", errors="replace")
                rules[folder] = _ignore_rules(text)
        except OSError:
            continue
        for entry in entries:
            path = folder + entry.name
            if entry.is_dir(follow_symlinks=False):
                if entry.name in _NEVER | _UNLESS_TRACKED or ignored(f"{path}/"):
                    continue
                if os.path.exists(root / path / ".git"):
                    yield from _nested_files(root, f"{path}/")
                else:
                    folders.append(f"{path}/")
            elif not ignored(path):
                yield path, False


def _ignore_rules(text: str) -> GitIgnoreSpec:
    from pathspec import GitIgnoreSpec  # takes 2 MB, and most projects use Git

    def is_rule(line: str) -> bool:
        """Git skips lines that make no sense, such as a lone '!'."""
        try:
            GitIgnoreSpec.from_lines([line])
        except ValueError:
            return False
        return True

    return GitIgnoreSpec.from_lines(filter(is_rule, text.splitlines()))
