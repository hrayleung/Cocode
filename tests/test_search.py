"""Finding code by words and by meaning."""

import json

import httpx2
import pytest

from cocode_mcp.rerank import Reranker
from cocode_mcp.search import Hit, Searcher, _best_files


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "service"
    files = {
        "app/callbacks.py": '''from app.state import store


class CallbackHandler:
    """Receives provider callbacks."""

    def update_state(self, event):
        store.write(event.status)


def unrelated():
    return "nothing"
''',
        "app/state.py": "def write(status):\n    ''' Persist the state of a callback. '''\n\n\nstore = None\n",
        "app/noise.py": "\n".join(f"def show_{n}(value):\n    return value\n" for n in range(40)),
        "tests/test_callbacks.py": "from app.callbacks import CallbackHandler\n\n\ndef test_callback_handler_updates_state():\n    CallbackHandler().update_state(None)\n",
        "docs/callbacks.md": "# Callback handler\n\nHow the callback handler updates state.\n",
        "app/httpClient.ts": "export class HTTPClient {\n  getUserById(id: string) { return fetch(id); }\n}\n",
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


@pytest.fixture
async def ask(settings, pool, embedder, indexer, project):
    status = await indexer.refresh(project)
    searcher = Searcher(settings, pool, embedder)

    async def ask(question, **options):
        return (await searcher.search(status, question, **options)).files

    return ask


async def test_content_words_decide(ask):
    """0.1 dropped 'callback', 'handler', 'update' and 'state', and searched for '%how%'."""
    files = await ask("how does the callback handler update state")
    assert files[0].path == "app/callbacks.py"
    assert files[0].hits[0].symbol == "CallbackHandler.update_state"
    assert "app/noise.py" not in [file.path for file in files[:3]]


@pytest.mark.parametrize("question", ["get user by id", "getUserById", "http client", "user_by_id"])
async def test_identifiers_are_found_in_parts_or_whole(ask, question):
    files = await ask(question)
    assert files[0].path == "app/httpClient.ts"


async def test_tests_and_docs_rank_lower_unless_asked_for(ask):
    order = [file.path for file in await ask("callback handler state")]
    assert order[0] == "app/callbacks.py"
    assert order.index("tests/test_callbacks.py") > order.index("docs/callbacks.md")
    for question, options in (
        ("which test covers the callback handler state", {}),
        ("callback handler updates state", {"include_tests": True}),
    ):
        order = [file.path for file in await ask(question, **options)]
        assert order.index("tests/test_callbacks.py") < 2


async def test_extra_identifiers_help(ask):
    files = await ask("where is it stored", identifiers=["HTTPClient"])
    assert "app/httpClient.ts" in [file.path for file in files[:2]]


async def test_no_file_is_listed_twice(ask):
    files = await ask("callback handler update state", include_tests=True)
    assert len({file.path for file in files}) == len(files)
    for file in files:
        near = [*file.imports, *file.used_by]
        assert len(set(near)) == len(near) and file.path not in near


async def test_limit_and_neighbours(ask):
    (only,) = await ask("callback handler update state", limit=1)
    assert only.imports == ["app/state.py"] and only.used_by == []
    (tested,) = await ask("callback handler update state", limit=1, include_tests=True)
    assert "tests/test_callbacks.py" in [tested.path, *tested.used_by]


@pytest.mark.parametrize(
    "question",
    [
        "the of and",
        "???",
        "'; DROP TABLE x; --",
        "c:\\temp\\x 'quoted' & | ! ( )",
        "日本語",
        "nul\0byte",
        "half of an emoji \ud83d",  # agents cut them in two at times
    ],
)
async def test_odd_questions_do_not_fail(ask, question):
    assert len(await ask(question, identifiers=[question])) <= 8


async def test_new_files_appear_in_the_graph(settings, pool, embedder, indexer, project):
    searcher = Searcher(settings, pool, embedder)
    await searcher.search(await indexer.refresh(project), "callback")
    (project / "app" / "extra.py").write_text(
        "from app.callbacks import CallbackHandler\nVALUE = CallbackHandler()\n"
    )
    answer = await searcher.search(await indexer.refresh(project), "callback handler", limit=1)
    assert answer.files[0].used_by == ["app/extra.py"]


async def test_words_still_work_without_the_embedding_service(
    settings, pool, embedder, indexer, project
):
    status = await indexer.refresh(project)
    searcher = Searcher(settings, pool, embedder)
    embedder.offline = True
    answer = await searcher.search(status, "how does the callback handler update state")
    assert answer.files[0].path == "app/callbacks.py"
    assert answer.note.startswith("The fake provider is offline. Until then, results only match")
    embedder.offline = False
    assert (await searcher.search(status, "callback handler")).note == ""


@pytest.mark.parametrize("offline", [False, True])
async def test_imports_find_a_file_but_are_not_shown(
    settings, pool, embedder, indexer, project, monkeypatch, offline
):
    """They match by the name of the file, and say nothing about it."""
    (project / "app" / "zebra.py").write_text(
        "import quagga\n\n\ndef paint(stripes):\n    return stripes\n\n\n"
        "def feed(animal):\n    return animal.eat()\n"
    )
    (project / "app" / "only.py").write_text("import okapi\n")
    status = await indexer.refresh(project)
    searcher = Searcher(settings, pool, embedder)
    embedder.offline = offline
    monkeypatch.setattr("cocode_mcp.search.CANDIDATES", 1)  # so that only the import is found
    (file,) = (await searcher.search(status, "quagga", limit=1)).files
    assert file.path == "app/zebra.py"
    assert {hit.symbol for hit in file.hits} == {"paint", "feed"}
    if not offline:
        (file,) = (await searcher.search(status, "quagga feed animal eat", limit=1)).files
        assert file.hits[0].symbol == "feed"
    (file,) = (await searcher.search(status, "okapi", limit=1)).files
    assert [hit.content for hit in file.hits] == ["import okapi"]  # there is nothing else


async def test_reranker_has_one_vote_and_may_fail(settings, pool, embedder, indexer, project):
    status = await indexer.refresh(project)
    down = False

    def handler(request):
        if down:
            return httpx2.Response(500)
        documents = json.loads(request.content)["documents"]
        scores = [float("show_7" in text) for text in documents]
        results = [{"index": i, "relevance_score": score} for i, score in enumerate(scores)]
        return httpx2.Response(200, json={"results": results})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    reranked = Searcher(settings, pool, embedder, Reranker("key", "rerank", client))
    question = "callback handler state"

    async def order(searcher):
        return [file.path for file in (await searcher.search(status, question)).files]

    before, after = await order(Searcher(settings, pool, embedder)), await order(reranked)
    assert after.index("app/noise.py") < before.index("app/noise.py")
    assert after[0] == before[0] == "app/callbacks.py"  # one vote does not overrule the other two
    down = True
    assert await order(reranked) == before


def test_several_good_matches_beat_a_single_one():
    def hit(path, score):
        return Hit(0, path, "implementation", "python", "function", "f", "", 1, 2, "", score)

    hits = [hit("one.py", 0.030), hit("many.py", 0.029), hit("many.py", 0.028), hit("low.py", 0.01)]
    assert [file.path for file in _best_files(hits, limit=2)] == ["many.py", "one.py"]
    # A crowd of weak matches does not: each one counts for less than the one before
    crowd = [hit("strong.py", 0.030), *[hit("crowd.py", 0.015)] * 40]
    assert _best_files(crowd, limit=1)[0].path == "strong.py"
