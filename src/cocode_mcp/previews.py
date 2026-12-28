"""Tells in one line what is in a piece of code, for places where the code itself is not shown."""

from __future__ import annotations

import re

# Lines that name or describe something, in most languages
_TELLS = re.compile(
    r"""(?:[^\s"'=(]+\s+)*?(?:func?|def|fn|function|sub|class|struct|enum|actor|protocol|interface
        |trait|object|record|extension|module|namespace|impl|type|typealias)\s+[\w`$]+(?!,$|[\w`$])
    |(?:public|private|protected|internal|static|abstract|override|virtual|final)\s[^=;]*\(
    |[\w:-]+\s*\(\)\s*\{
    |(?i:create|alter)\s+\w+\s+\w
    |(?:\"{3}|'{3})\w""",
    re.VERBOSE,
)
# Lines that hardly ever help: imports, comments, brackets, and names from a list of imports
_REMARK = re.compile(r"\#(?!\s*define)|//|/\*|\*|--|<!--")
_DULL = re.compile(
    rf"""(?:import|using|package|use|require(?:_\w+)?|include(?:_once)?|from|return|break|continue|else
        |default|case|end|if\ TYPE_CHECKING)\b
    |{_REMARK.pattern}|<\?|@[\w.]+$|[\W_]*$|(?:type\ )?[^\W\d][\w\s.,-]*,$""",
    re.VERBOSE,
)
_LICENCE = re.compile(r"copyright|licen[cs]e|created by", re.IGNORECASE)
_COMMON = re.compile(
    r"and|are|can|does|for|from|has|have|how|into|its|not|our|that|the|their|them|then|this|was|what"
    r"|when|where|which|who|why|will|with|you|your"
)


def says_nothing(content: str) -> bool:
    """Whether a piece only has imports, a licence and the like. A longer comment says something."""
    lines = _lines(content)
    if any(_TELLS.match(line) or not _DULL.match(line) for line in lines):
        return False
    remarks = " ".join(line for line in lines if _REMARK.match(line))
    return len(words(remarks)) < 8 or bool(_LICENCE.search(remarks))


def telling_line(content: str, wanted: set[str]) -> str:
    """Of the lines that name or describe something, the one that has most to do with the question.

    If none has, any other line may. The first one wins if several are as good.
    """

    def value(line: str) -> tuple[int, int]:
        shared = len(wanted & words(line))
        if _TELLS.match(line):
            return 4 if shared else 2, shared
        return 0 if _DULL.match(line) else 3 if shared else 1, shared

    return max(_lines(content), key=value, default="")


def words(text: str) -> set[str]:
    """Roughly the words that the search compares: parts of names, without their endings."""
    parts = re.findall(r"[A-Z]?[a-z]{2,}|[A-Z]{3,}(?![a-z])", text)
    found = {part.lower() for part in parts if len(part) > 2}
    return {
        re.sub(r"y$", "i", re.sub(r"(?:ing|ed|es|s|e)$", "", word))
        for word in found
        if not _COMMON.fullmatch(word)
    }


def _lines(content: str) -> list[str]:
    return [line for line in map(str.strip, content.split("\n")) if line]
