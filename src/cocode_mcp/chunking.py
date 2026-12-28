"""Cuts a file into the pieces that are embedded, searched and shown.

Code becomes whole functions, plus an outline of each class and whatever sits between them.
Documentation becomes sections. Whatever is too long is split at blank lines and the like.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import islice, pairwise, takewhile
from pathlib import PurePath

from cocoindex.ops.text import RecursiveSplitter

from .files import AST_LANGUAGES, LANGUAGES
from .parsing import Symbol, read_code

_CONTAINERS = {"class", "interface", "enum", "type", "extension"}
_MIN_RUN = 40  # smaller scraps of module-level code are gathered into one chunk
_MIN_SECTION = 400  # shorter documentation sections are joined with the next one

# Images, fonts and the like, written into the source as text. Nobody searches for their content
_BLOB_SIZE = 400
_BLOB = re.compile(rf"[\w+/=\\.,:%#-]{{{_BLOB_SIZE},}}", re.ASCII)

# Only used for plain text. Its grammars for programming languages run native code that can end the
# whole process, as some Ruby files showed, and the results are not better with them
_splitter = RecursiveSplitter()


@dataclass(frozen=True)
class Chunk:
    """One searchable piece. Lines are 1-based and inclusive."""

    kind: str  # function, method, class, ... or module, section, text
    symbol: str  # 'Class.method', a heading, or empty
    signature: str
    start_line: int
    end_line: int
    content: str
    is_test: bool = False


@dataclass
class _Unit:
    symbol: Symbol
    start: int
    end: int


@dataclass
class _Draft:
    """A chunk before its size is checked. rows[i] is the source line of lines[i].

    folded holds the last source line of each member that is reduced to its first one.
    """

    kind: str
    lines: list[str]
    rows: list[int]
    folded: dict[int, int] = field(default_factory=dict)
    symbol: str = ""
    signature: str = ""
    is_test: bool = False


def chunk_file(path: str, text: str, max_chars: int) -> tuple[list[Chunk], list[str]]:
    """The pieces of a file, none longer than max_chars, and the names of what it imports."""
    suffix = PurePath(path).suffix.lower()
    language = LANGUAGES[suffix]
    imports: list[str] = []
    lines = text.split("\n")
    if len(max(lines, key=len)) >= _BLOB_SIZE:  # few files have such lines, and searching is slow
        text = _BLOB.sub(lambda blob: f"{blob[0][:60]}...", text)
        lines = text.split("\n")
    if suffix in AST_LANGUAGES:
        symbols, imports = read_code(text, language, path)
        drafts: Iterable[_Draft] = _code(lines, symbols, language)
    elif language == "markdown":
        drafts = _sections(lines)
    else:
        drafts = [_Draft("text", lines, list(range(1, len(lines) + 1)))]
    return [chunk for draft in drafts for chunk in _fit(draft, max_chars)], imports


def _code(lines: list[str], symbols: list[Symbol], language: str) -> Iterator[_Draft]:
    units = _units(lines, symbols, language)
    covered: set[int] = set()
    for position, unit in enumerate(units, 1):
        covered.update(range(unit.start, unit.end + 1))
        symbol = unit.symbol
        members: list[_Unit] = []
        if symbol.symbol_type in _CONTAINERS:
            later = islice(units, position, None)
            inside = takewhile(lambda member, end=unit.end: member.start <= end, later)
            # A class on a single line stays as it is
            members = [m for m in inside if m.symbol.line_start > symbol.line_start]
        text, rows = _outline(lines, unit, members)
        name = symbol.symbol_name
        yield _Draft(
            kind=symbol.symbol_type,
            lines=text,
            rows=rows,
            folded={member.symbol.line_start: member.end for member in members},
            symbol=f"{symbol.parent_symbol}.{name}" if symbol.parent_symbol else name,
            signature=symbol.signature,
            is_test=symbol.category == "test",
        )
    yield from _module_code(lines, covered)


def _units(lines: list[str], symbols: list[Symbol], language: str) -> list[_Unit]:
    """Keep symbols that are not inside another function, and attach the comments above them."""
    comment = ("#",) if language == "python" else ("//", "/*", "*")
    units: list[_Unit] = []
    function_end = 0
    for symbol in symbols:
        if symbol.line_start <= function_end:
            continue
        start = symbol.line_start
        while start - 1 > function_end and lines[start - 2].strip().startswith(comment):
            start -= 1
        units.append(_Unit(symbol, start, symbol.line_end))
        if symbol.symbol_type not in _CONTAINERS:
            function_end = symbol.line_end
    return units


def _outline(lines: list[str], unit: _Unit, members: list[_Unit]) -> tuple[list[str], list[int]]:
    """The unit's lines, with each member reduced to its signature.

    Members are methods and nested classes, which become chunks of their own.
    """
    text: list[str] = []
    rows: list[int] = []

    def copy(start: int, end: int) -> None:
        text.extend(lines[start - 1 : end])
        rows.extend(range(start, end + 1))

    row = unit.start
    for member in members:
        if member.start < row:  # inside a nested class that is already summarised
            continue
        copy(row, member.start - 1)
        first = lines[member.symbol.line_start - 1]
        text.append(first[: len(first) - len(first.lstrip())] + member.symbol.signature)
        rows.append(member.symbol.line_start)
        row = member.end + 1
    copy(row, unit.end)
    return text, rows


def _module_code(lines: list[str], covered: set[int]) -> Iterator[_Draft]:
    """Code outside functions and classes: imports, constants, scripts."""
    runs: list[list[int]] = []
    for row, line in enumerate(lines, 1):
        if row in covered:
            continue
        if runs and runs[-1][-1] == row - 1:
            runs[-1].append(row)
        elif line.strip():
            runs.append([row])
    scraps = _Draft("module", [], [])
    for run in runs:
        while not lines[run[-1] - 1].strip():
            run.pop()
        text = [lines[row - 1] for row in run]
        joined = "".join(text)
        if len(re.sub(r"\s", "", joined)) >= _MIN_RUN:
            yield _Draft("module", text, run)
        elif re.search(r"\w{3}", joined):  # skip closing braces and the like
            if scraps.lines:
                scraps.lines.append("...")
                scraps.rows.append(scraps.rows[-1])
            scraps.lines += text
            scraps.rows += run
    if scraps.lines:
        yield scraps


def _sections(lines: list[str]) -> Iterator[_Draft]:
    """Markdown split at headings, ignoring '#' lines inside code fences."""
    headings: list[tuple[int, str]] = [(1, "")]
    fence = ""
    for row, line in enumerate(lines, 1):
        stripped = line.strip()
        if marker := re.match(r"(`{3,})[^`]*$|(~{3,})", stripped):
            if not fence:
                fence = marker[1] or marker[2]
            elif stripped.startswith(fence):
                fence = ""
        elif not fence and (heading := re.match(r"#{1,6}\s+(.+?)\s*#*$", line)):
            headings.append((row, heading[1]))
    headings.append((len(lines) + 1, ""))

    first, title = 1, ""
    for (_, heading_text), (end, _) in pairwise(headings):
        title = title or heading_text
        text = lines[first - 1 : end - 1]
        if sum(map(len, text)) < _MIN_SECTION and end <= len(lines):
            continue  # too short to stand alone: join it with the next section
        yield _Draft("section", text, list(range(first, end)), symbol=title)
        first, title = end, ""


def _fit(draft: _Draft, max_chars: int) -> Iterator[Chunk]:
    """Trim blank edges, and split a piece that is too long to embed well."""
    filled = [i for i, line in enumerate(draft.lines) if line.strip()]
    if not filled:
        return
    lines = draft.lines[filled[0] : filled[-1] + 1]
    rows = draft.rows[filled[0] : filled[-1] + 1]
    content = "\n".join(lines)
    if len(content) <= max_chars:
        parts = [(0, content)]
    else:
        parts = [
            (part.start.line - 1, part.text)
            for part in _splitter.split(content, chunk_size=max_chars, chunk_overlap=0)
        ]
    for first, text in parts:
        for start in range(0, len(text), max_chars):  # once, unless there is no place to split
            piece = text[start : start + max_chars]
            row = first + text.count("\n", 0, start)
            end = rows[row + piece.count("\n")]
            yield Chunk(
                kind=draft.kind,
                symbol=draft.symbol,
                signature=draft.signature,
                start_line=rows[row],
                end_line=draft.folded.get(end, end),
                content=piece,
                is_test=draft.is_test,
            )
