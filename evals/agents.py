"""Gives Claude the same tasks with and without cocode, and compares the answers and the effort.

    python evals/agents.py --limit 2                      # a few cents with the default model
    python evals/agents.py --model claude-sonnet-5-6

Every task is a commit message from the held-out half of questions.jsonl, without names from the
code. The agent has to say which files the commit changed. It runs through the `claude` command,
which must be logged in, may only read files, and ignores your own settings and MCP servers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

from run import DATABASE, FOLDER, REPOS, Question, checkout, home, questions

SEARCH = "mcp__cocode__codebase_retrieval_full"
PROMPT = """\
Which source files in this project would have to change to do the following? Find them in the code. \
Do not edit anything.

"{task}"

End your answer with one line of JSON: a list of at most 3 file paths relative to the project \
folder, most likely first."""


async def attempt(q: Question, with_cocode: bool, arguments: argparse.Namespace) -> dict:
    """Run one task. Returns what was found and what it took."""
    server = {
        "command": str(Path(sys.executable).with_name("cocode")),
        "env": {
            "COCOINDEX_DATABASE_URL": arguments.database,
            "COCODE_HOME": str(home(arguments.folder, arguments.database)),
        },
    }
    options = {
        "--model": arguments.model,
        "--output-format": "stream-json",
        "--mcp-config": json.dumps({"mcpServers": {"cocode": server} if with_cocode else {}}),
        "--tools": "Read,Grep,Glob",
        "--allowedTools": f"Read,Grep,Glob{',' + SEARCH if with_cocode else ''}",
        "--setting-sources": "",
        "--max-budget-usd": "0.6",
    }
    # A session started from inside Claude Code would otherwise inherit its settings
    env = {name: value for name, value in os.environ.items() if not name.startswith("CLAUDE")}
    started = time.monotonic()
    process = await asyncio.create_subprocess_exec(
        "claude",
        *("-p", PROMPT.format(task=q.plain), "--verbose"),
        *("--strict-mcp-config", "--no-session-persistence"),
        *(part for option in options.items() for part in option),
        cwd=checkout(q.repo, arguments.folder),
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    output, errors = await process.communicate()
    events = [json.loads(line) for line in output.decode().splitlines() if line.startswith("{")]
    result = next((event for event in events if event.get("type") == "result"), None)
    if result is None:
        raise SystemExit(f"claude failed: {errors.decode()[-500:]}")
    calls = [
        part["name"]
        for event in events
        if event.get("type") == "assistant"
        for part in event["message"]["content"]
        if part.get("type") == "tool_use"
    ]
    lists = re.findall(r"\[[^\[\]]*\]", result.get("result") or "")
    try:
        named = [str(path).removeprefix("./") for path in json.loads(lists[-1])] if lists else []
    except ValueError:
        named = []
    return {
        "right file named first": float(named[:1] != [] and named[0] in q.files),
        "right file named": float(bool(set(named) & set(q.files))),
        "turns": result["num_turns"],
        "seconds": time.monotonic() - started,
        "tokens": sum(value for name, value in result["usage"].items() if name.endswith("_tokens")),
        "cost in cents": 100 * result["total_cost_usd"],
        "used cocode": float(SEARCH in calls),
    }


async def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--limit", type=int, default=1_000, help="tasks per project")
    parser.add_argument("--database", default=DATABASE, help="where evals/run.py keeps its index")
    parser.add_argument("--folder", type=Path, default=FOLDER)
    arguments = parser.parse_args()

    mined = [q for q in questions(list(REPOS)) if q.held_out and q.group == "mined from commits"]
    tasks = [q for repo in REPOS for q in [q for q in mined if q.repo == repo][: arguments.limit]]
    slots = asyncio.Semaphore(6)

    async def both(q: Question) -> tuple[dict, dict]:
        async with slots:
            return await attempt(q, False, arguments), await attempt(q, True, arguments)

    pairs = await asyncio.gather(*(both(q) for q in tasks))
    print(f"| {len(tasks)} tasks, {arguments.model} | without | with cocode |\n|---|---|---|")
    for name in pairs[0][0]:
        without, with_ = (statistics.mean(pair[side][name] for pair in pairs) for side in (0, 1))
        print(f"| {name} | {without:,.2f} | {with_:,.2f} |")


if __name__ == "__main__":
    asyncio.run(main())
