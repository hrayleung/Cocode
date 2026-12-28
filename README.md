# Cocode

An MCP server that finds code by what it does. Ask "where are failed payments retried" and your
agent gets the functions that do it, with file paths and line numbers, without having to guess
what anything is called.

- **Whole functions.** Code is split into functions, methods and class outlines. Only very long
  ones are divided.
- **Meaning and words together.** Vector search finds what you mean, BM25 finds what you name.
- **Always current.** Every search first picks up edits, new files, deletions and branch switches.
  Only changed functions are sent to the embedding service.
- **Light.** A server that waits for questions takes 7 MB of memory. There is nothing to compile, you
  only need Python, PostgreSQL and an API key.

## Does it help?

Yes, moderately. Claude Haiku 5.5 got the same 42 tasks with and without cocode, such as "treat a
path below a regular file as not found", and had to name the files to change.

| Average of 42 tasks | Without cocode | With cocode |
|---|---|---|
| A right file among the answers | 83% | 88% |
| A right file named first | 79% | 76% |
| Steps | 6.0 | 4.0 |
| Time | 16 s | 11 s |
| Tokens | 43,700 | 34,900 |
| Cost | 0.28 cents | 0.25 cents |

It found the right files about as often, in a third fewer steps. The three projects are well known
and well named, which probably favours grep.

The search on its own answers 114 questions about four projects. How often is the right file first?

| | 0.1.2 | 0.1.2 with Cohere reranking | 0.2 | 0.2, in the first five |
|---|---|---|---|---|
| Questions written by hand | 21% | 67% | **83%** | 100% |
| Commit messages | 56% | 62% | **74%** | 94% |
| Commit messages without names from the code | 46% | 54% | **56%** | 81% |

[evals/](https://github.com/hrayleung/Cocode/blob/master/evals/README.md) has the method, the details and the limits of these numbers.

## Quick start

**1. PostgreSQL with pgvector**

```bash
# macOS
brew install postgresql@18 pgvector
brew services start postgresql@18
$(brew --prefix postgresql@18)/bin/createdb cocode

# or anywhere with Docker
docker run -d --name cocode-db -p 127.0.0.1:5432:5432 -v cocode-db:/var/lib/postgresql \
  -e POSTGRES_USER=$USER -e POSTGRES_DB=cocode -e POSTGRES_HOST_AUTH_METHOD=trust \
  pgvector/pgvector:pg18
```

Homebrew's pgvector works with PostgreSQL 18 and newer only.

**2. An API key** for one embedding service. Google is the default
([get a key](https://aistudio.google.com/apikey)).

```bash
mkdir -p ~/.cocode && echo "GOOGLE_API_KEY=your-key" >> ~/.cocode/.env
```

> **Your code is sent to the service you choose.** On Google's free tier, Google may use it to
> improve its products. On the paid tier it does not. Check this before you index private code.

**3. Cocode itself**, with [uv](https://docs.astral.sh/uv/), and your agent. For Claude Code:

```bash
uv tool install cocode-mcp
claude mcp add --scope user cocode -- cocode
```

For other clients, add this to their MCP configuration:

```json
{
  "mcpServers": {
    "cocode": { "command": "cocode" }
  }
}
```

If a client cannot find the command, give it the full path that `which cocode` prints. Without
installing, `uvx --from cocode-mcp cocode` works as well, but keeps a second process with 32 MB in
every session.

The first search in a project builds its index: a few seconds for 100 files, a few minutes for
several thousand. If it takes longer than 50 seconds, the agent gets what is ready so far, and the
rest continues in the background.

## Tools

**`codebase_retrieval_full`** finds code.

| Input | |
|---|---|
| `query` | What the code does, or the task itself, in plain words |
| `path` | Project folder. Default: the current directory |
| `identifiers` | Names that may appear in the code, if any come to mind |
| `include_tests` | Rank tests as high as other code. Default: no |
| `top_k` | Files to return. Default: 8 |

One question finds one thing. If something has several steps, such as how an image is downloaded,
stored and shown, agents are told to ask about each step. For six such questions, a call per step
found 85% of the files involved. A single call found 67%, with less than half as much text to read.

The answer shows the best functions of the first two files in full and lists the other files with
their best matches:

````
Searched 94 files in /work/shop.

## app/payments/retry.py
imports app/payments/gateway.py, app/db.py | used by app/worker.py

L41-78 function retry_failed_payments
```python
def retry_failed_payments(now):
    ...
```

## app/worker.py
- L12-30 function run_jobs: `def run_jobs(queue)`
````

**`clear_index`** deletes a project's index. You should rarely need it.

## Embedding services

| `EMBEDDING_PROVIDER` | Model | Key | Price per million tokens | MRR in our evals |
|---|---|---|---|---|
| `google` (default) | `gemini-embedding-2` | `GOOGLE_API_KEY` | $0.20 | 0.80 |
| `mistral` | `codestral-embed` | `MISTRAL_API_KEY` | $0.15 | 0.80 |
| `cohere` | `embed-v5.0-pro` | `COHERE_API_KEY` | $0.12 | 0.78 |
| `openai` | `text-embedding-3-small` | `OPENAI_API_KEY` | $0.02 | 0.80 |

The differences are within the margin of error, so choose by price and terms. With Google, indexing
costs about $0.05 per million characters of code: 17 cents for Scrapy (460 files), $1.20 for Django
(3,000 files). Vectors are cached, so a branch switch, another worktree or a rebuild is free.

If the service is down, search continues with words only, and the answer says so. Cocode never
switches to another service by itself, because vectors of different models cannot be compared.

## Settings

Put them in `~/.cocode/.env`, or in the environment, which wins. A key that a shell profile exports
is used even if the file has a newer one.
[.env.example](https://github.com/hrayleung/Cocode/blob/master/.env.example) lists all of them with their defaults. The ones you may need:

| | |
|---|---|
| `COCOINDEX_DATABASE_URL` | Default: `postgresql://localhost:5432/cocode` |
| `EMBEDDING_PROVIDER` | See above. Changing it rebuilds the index at the next search |
| `ENABLE_RERANKER` | Let Cohere's `rerank-v5.0-pro` weigh in on the order. It raises MRR by 0.02, adds half a second and sends the best matches to Cohere. Default: off |
| `MAX_OUTPUT_CHARS` | Longest answer. Default: 20,000 |

## Which files are searched

Python, JavaScript, TypeScript, Go, Rust, Swift, C and C++ are split into functions and classes with
tree-sitter, and their imports are followed. Swift files see each other without imports, so there it
is the types they use. C#, Java, Kotlin, PHP, Ruby, Scala, shell, SQL, Svelte, Vue, TOML and YAML are
split at blank lines, and Markdown by heading.

**What Git ignores is never read or sent.** Cocode asks Git itself which files those are, so your
global rules count too. In folders outside Git, it follows their `.gitignore` files. Also skipped are
dependencies, build output that Git does not track, links, and files over 500 KB. A folder that holds
several repositories can be searched as a whole.

## How it works

1. **Changes.** [CocoIndex](https://cocoindex.io) keeps track of every file and processes only what
   is new, changed or gone. It is only loaded if there is something to do.
2. **Pieces.** Each function becomes one piece, and each class an outline of its methods. The code
   in between, such as imports and constants, becomes pieces too.
3. **Storage.** Pieces, vectors and a word index live in PostgreSQL, in one schema per project.
   Sessions that work on the same project share it.
4. **Search.** The question is compared with every vector, and its words are ranked with BM25, where
   a word in a function's name counts four times. Each search votes for its best 50 pieces. Tests,
   docs and configuration count less, unless the question is about them.
5. **Answer.** A file with several good matches ranks above one with a single match.

## What it takes

Measured with Django (3,025 files, 43,199 pieces) on a laptop with an Apple M2 Pro:

| | |
|---|---|
| A server that waits for questions | 7 MB of memory, ready in 0.03 s |
| The same after some questions | 40 MB, or 75 MB if it built the index. Given back after five quiet minutes |
| Checking all files for changes | 0.1 s |
| Updating the index after an edit | 0.2 s |
| Building the index | 5 s and 150 MB of memory, plus the time of the embedding service |
| An answer | About 0.1 s longer than the embedding service takes for the question, which is often 0.4 s |
| Disk space | 117 MB for cocode, mostly CocoIndex and NumPy, and 210 MB for the index |

## Upgrading from 0.1

- Indexes are rebuilt once. The old ones stay in the database until you delete them. If nothing
  else is in there: `dropdb cocode && createdb cocode`.
- Jina is no longer supported. Set `EMBEDDING_PROVIDER` to one of the services above.
- The tool names are the same. Of the inputs, `query`, `path` and `top_k` remain. The answer is text
  instead of JSON, about half as long.
- Python 3.11 or newer is required. The settings for weights, graph and chunk overlap are gone.

## Development

```bash
uv sync
uv run pytest            # starts its own PostgreSQL, no keys needed
uv run ruff check . && uv run ruff format .
uv run python evals/run.py --help
```

The tests use a local PostgreSQL installation that has pgvector, or the server in
`COCODE_TEST_DATABASE_URL`. [AGENTS.md](https://github.com/hrayleung/Cocode/blob/master/AGENTS.md) explains how the code is organised.

MIT licensed.
