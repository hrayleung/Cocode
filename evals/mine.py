"""Turns a repository's later commits into questions about an earlier snapshot of it.

A commit message says in plain words what a change is about, and the commit itself says which
files that concerned. So for a snapshot of a project, every later commit is a question with a
known answer that nobody wrote with a search engine in mind.

    python evals/mine.py CLONE SNAPSHOT..LATEST [--limit 30]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from cocode_mcp.files import AST_LANGUAGES, categorize_file

MAX_FILES = 5  # a commit that touches more is rarely about one thing

# Housekeeping: nothing to find, or the answer is not in the code
_SKIP = re.compile(
    r"^(chore|docs?|tests?|ci|build|style|release|revert|types|refactor)\b"
    r"|\b(document(s|ed|ing)?|bump|deps|dependenc\w+|changelog|typos?|lint\w*|format(ting)?|readme|go\.mod"
    r"|release notes|copyright|upgrade|update .* (to )?v?\d)\b",
    re.IGNORECASE,
)
_PULL_REQUEST = re.compile(
    r"\s*\(((close|fixe?|resolve)[sd]? |refs? )?#\d+(, #\d+)*\)", re.IGNORECASE
)
_PREFIX = re.compile(r"^[\w./,\- ]+(\([^)]*\))?!?:\s+")
# `quoted`, snake_case, dotted.names, paths/, camelCase, PascalCase, call()
_CODE = re.compile(r"`[^`]*`|\S*(?:[_/=<>@$]|\w\.\w|\w\(|::|[a-z][A-Z]|[A-Z]{2}[a-z]{2})\S*")


def without_names(message: str) -> str:
    """The message as somebody would put it who does not know what anything is called."""
    text = _CODE.sub(" ", _PREFIX.sub("", message))
    return re.sub(r"\s+", " ", text).strip(" .,:;-")


def mine(clone: Path, span: str, limit: int) -> list[dict]:
    def git(*command: str) -> str:
        return subprocess.run(
            ["git", "-C", str(clone), *command], check=True, capture_output=True, text=True
        ).stdout

    snapshot = span.split("..")[0]
    existing = set(git("ls-tree", "-r", "--name-only", snapshot).splitlines())
    log = git("log", "--no-merges", "--reverse", "--name-only", "--format=%x00%h%x01%s", span)
    questions: list[dict] = []
    for entry in log.split("\0")[1:]:
        head, *paths = entry.strip().split("\n")
        commit, subject = head.split("\1")
        message = _PULL_REQUEST.sub("", subject).strip()
        code = [
            path
            for path in paths
            if Path(path).suffix in AST_LANGUAGES and categorize_file(path) == "implementation"
        ]
        known = sorted(set(code) & existing)
        plain = without_names(message)
        enough = len(re.findall(r"[A-Za-z]{3,}", plain)) >= 5
        if _SKIP.search(message) or not known or len(code) > MAX_FILES or not enough:
            continue
        questions.append({"id": commit, "question": message, "plain": plain, "files": known})
    step = max(1.0, len(questions) / limit)  # spread evenly over time
    return [questions[int(i * step)] for i in range(min(limit, len(questions)))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clone", type=Path)
    parser.add_argument("span")
    parser.add_argument("--limit", type=int, default=30)
    arguments = parser.parse_args()
    for question in mine(arguments.clone, arguments.span, arguments.limit):
        print(json.dumps({"repo": arguments.clone.name, **question}))
