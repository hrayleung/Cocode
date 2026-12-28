# Working on cocode

Cocode is an MCP server that finds code by meaning and by words. [README.md](README.md) explains
what it does for its users.

## Commands

```bash
uv sync                                        # set up .venv
uv run pytest                                  # all tests, about a minute, no keys or network
uv run pytest tests/test_search.py -k tests    # some of them
uv run ruff check . && uv run ruff format .
uv run cocode                                  # the server, speaking MCP over stdin and stdout
uv run python evals/run.py --repos cocode      # search quality. Needs a key and costs a few cents
```

Tests start a throwaway PostgreSQL from a local installation that has pgvector, or use the server in
`COCODE_TEST_DATABASE_URL`, where they create and drop their own databases.

## Layout

| `src/cocode_mcp/` | |
|---|---|
| `server.py` | The two tools, and the text of the answers |
| `config.py` | Settings, and `CocodeError` |
| `db.py` | Connecting, shared tables, schema names |
| `files.py` | Which files count (Git decides), their language and category |
| `parsing.py` | tree-sitter: source to symbols and imports |
| `chunking.py` | Symbols to searchable pieces with exact line numbers |
| `embeddings.py` | Embedding services, retries, and the cache of vectors |
| `indexing.py` | Keeps an index current with CocoIndex |
| `search.py` | Both searches and the ranking |
| `imports.py` | Which file an import means |
| `rerank.py` | Optional Cohere reranker |

A tool call goes `server` → `indexing.refresh()` → `search.search()` → `server.render()`.

Shared tables are in the PostgreSQL schema `cocode`. Each project has its own schema,
`cocode_<name>_<hash>`, with the tables `chunks` and `files`. CocoIndex's records for it are in
`~/.cocode/state/`. If the two do not match, the index is rebuilt.

## Easy to break

- **Versions.** Raise `CHUNKING_VERSION` when pieces change and `INDEX_VERSION` when tables change.
  Otherwise existing indexes keep the old form.
- **Vectors of different models cannot be compared.** Never fall back to another service. The model
  and size are part of each index's fingerprint.
- **Google merges several texts in one request into one vector.** Send one request per text, in a
  batch. A test checks this.
- **Nothing may block the event loop,** or other questions wait. Use `asyncio.to_thread`.
- **stdout belongs to the protocol.** Log to stderr.
- **`CocodeError` messages reach the agent as they are.** Say what to fix, and never include a
  password or key.
- **Never send a file that Git ignores.** `files.py` asks Git. Do not go back to reading
  `.gitignore` files: five subtle cases leaked files that way.
- **CocoIndex's records may only be open while the lock of the index is held.** On macOS, if a process
  is killed while another one has them open, that one waits forever.
- **The lock has a connection of its own.** With one from the pool, eight projects at once used up
  the pool and waited for each other.
- **Everything about the table must exist before the first file is indexed,** because questions are
  answered during a first index. CocoIndex runs attached SQL last.
- **CocoIndex only logs failures in single files.** `indexing.py` collects them with an exception
  handler. A batch of texts belongs to many files, so one refused text must not fail the batch.
- **Do not give the splitter a language.** Its grammars run native code, and some Ruby files made it
  end the whole process.
- **Sort keys before writing to shared tables.** Sessions that lock the same rows in another order
  deadlock.
- **Ranking constants come from measurements.** Change them only with `evals/`: tune with
  `--half tuning`, then look at `--half held-out` once.

## Style

- Python 3.11, type hints, 100 columns, formatted by ruff.
- Comments say why. Names and tests say what.
- Tests use real PostgreSQL and CocoIndex with a fake embedding service. Prefer them to mocks.

## Commits and pull requests

- Conventional Commits in the imperative: `feat:`, `fix:`, `perf:`, `refactor:`, `docs:`, `test:`,
  `chore:`.
- Update `README.md` and `.env.example` when settings or tools change.
- Never commit `.env`.
