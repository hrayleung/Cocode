"""The embedding client: one vector per text, no silent fallback, clear errors."""

import asyncio
import json
import struct

import httpx2
import pytest

from cocode_mcp.config import CocodeError, Settings
from cocode_mcp.embeddings import PROVIDERS, Embedder, LastingError, VectorCache

KEYS = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "MISTRAL_API_KEY", "OPENAI_API_KEY", "COHERE_API_KEY")


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    """Record waits between attempts instead of sitting through them."""
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr("cocode_mcp.embeddings.asyncio.sleep", sleep)
    return waits


def client_for(handler):
    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def google(handler, dimensions=4):
    return Embedder(
        PROVIDERS["google"], "secret", dimensions=dimensions, client=client_for(handler)
    )


def google_reply(request: httpx2.Request) -> httpx2.Response:
    """One vector per request entry, as the real endpoint does. Its first number is the length."""
    items = json.loads(request.content)["requests"]
    texts = [item["content"]["parts"][0]["text"] for item in items]
    size = items[0]["outputDimensionality"]
    return httpx2.Response(
        200, json={"embeddings": [{"values": [len(t)] + [0] * (size - 1)} for t in texts]}
    )


def numbers(vector: bytes) -> tuple[float, ...]:
    """What a vector looks like before it is packed for PostgreSQL."""
    size, _ = struct.unpack_from(">2H", vector)
    return struct.unpack_from(f">{size}e", vector, 4)


async def test_every_text_gets_its_own_vector_in_order():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content)["requests"])
        return google_reply(request)

    embedder = google(handler)
    batches = list(embedder.batches(["x" * n for n in range(1, 251)]))
    assert [len(batch) for batch in batches] == [100, 100, 50]  # Google allows 100 per batch
    vectors = [vector for batch in batches for vector in await embedder.documents(batch)]
    assert [numbers(vector)[0] for vector in vectors] == list(range(1, 251))
    assert all(len(item["content"]["parts"]) == 1 for batch in seen for item in batch)


async def test_a_merged_vector_is_rejected():
    """What Google returns when several texts are sent the obvious way."""
    embedder = google(
        lambda _request: httpx2.Response(200, json={"embeddings": [{"values": [1, 0, 0, 0]}]})
    )
    with pytest.raises(CocodeError, match="for 2 texts"):
        await embedder.documents(["a", "b"])


async def test_google_prompts():
    seen = []

    def handler(request):
        seen.extend(
            i["content"]["parts"][0]["text"] for i in json.loads(request.content)["requests"]
        )
        return google_reply(request)

    embedder = google(handler)
    await embedder.documents([embedder.document("a.py > run", "def run(): {}")])
    await embedder.query("how does it run?")
    await embedder.query("how does it run?")  # remembered
    assert seen == [
        "title: a.py > run | text: def run(): {}",
        "task: code retrieval | query: how does it run?",
    ]


@pytest.mark.parametrize("name", ["mistral", "openai", "cohere"])
async def test_other_providers(name):
    def handler(request):
        body = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer secret"
        texts = body.get("input") or body["texts"]
        rows = [[len(text), 0.0] for text in texts]
        if name == "cohere":
            assert body["input_type"] in {"search_document", "search_query"}
            return httpx2.Response(200, json={"embeddings": {"float": rows}})
        data = [{"index": i, "embedding": row} for i, row in enumerate(rows)]
        return httpx2.Response(200, json={"data": data[::-1]})  # order is not guaranteed

    embedder = Embedder(PROVIDERS[name], "secret", dimensions=2, client=client_for(handler))
    assert [numbers(v)[0] for v in await embedder.documents(["a", "bbb"])] == [1, 3]
    assert numbers(await embedder.query("cc"))[0] == 2


async def test_temporary_errors_are_retried(no_waiting):
    replies = [
        httpx2.Response(503),
        httpx2.Response(429, headers={"retry-after": "7"}),
        httpx2.Response(429, json={"error": {"details": [{"retryDelay": "23s"}]}}),
    ]

    def handler(request):
        return replies.pop(0) if replies else google_reply(request)

    await google(handler).documents(["a"])
    assert [int(wait) for wait in no_waiting] == [1, 7, 23]


async def test_a_wrong_setting_does_not_cause_a_request_per_text():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx2.Response(400, json={"error": {"message": "no such setting"}})

    embedder = google(handler)
    for _ in range(100):  # a batch that is refused is halved, down to single texts
        with pytest.raises(LastingError, match="no such setting"):
            await embedder.documents(["a"])
    assert len(calls) == 2  # the text, and a harmless one to find out what the problem is


async def test_bad_texts_do_not_count_against_the_settings():
    calls = []

    def handler(request):
        calls.append(1)
        if b"bad" in request.content:
            return httpx2.Response(400, json={"error": {"message": "too long"}})
        return google_reply(request)

    embedder = google(handler)
    for _ in range(20):  # even if a new project begins with them
        with pytest.raises(CocodeError, match="too long"):
            await embedder.documents(["bad"])
    assert embedder.failure is None and len(calls) == 21
    assert len(await embedder.documents(["good"])) == 1


async def test_an_outage_ends_with_the_right_error():
    """Errors of both kinds in a row used to end in 'AssertionError: unreachable'."""
    replies = [httpx2.Response(503)] * 3

    def handler(request):
        if replies:
            return replies.pop()
        raise httpx2.ReadTimeout("too slow")

    with pytest.raises(LastingError, match=r"Could not reach Google \(ReadTimeout\)"):
        await google(handler).documents(["a"])
    with pytest.raises(LastingError, match=r"Google returned an error \(503\)"):
        await google(lambda _: httpx2.Response(503)).documents(["a"])


async def test_questions_do_not_queue_behind_indexing():
    release = asyncio.Event()

    async def handler(request):
        if b"task: code retrieval" not in request.content:
            await release.wait()
        return google_reply(request)

    embedder = google(handler)
    indexing = [asyncio.create_task(embedder.documents([str(n)])) for n in range(8)]
    await asyncio.wait_for(embedder.query("anything"), timeout=2)
    release.set()
    await asyncio.gather(*indexing)


@pytest.mark.parametrize(
    ("value", "problem"), [("secret\n", None), ("  secret ", None), ("se cret", "unusual")]
)
def test_keys_with_stray_characters(monkeypatch, value, problem):
    """The HTTP client's own error would show the key."""
    monkeypatch.setenv("GOOGLE_API_KEY", value)
    if problem is None:
        assert Embedder.from_settings(Settings())._headers == {"x-goog-api-key": "secret"}
        return
    with pytest.raises(CocodeError, match=problem) as error:
        Embedder.from_settings(Settings())
    assert "cret" not in str(error.value)


async def test_the_provider_explains_a_refused_key():
    message = "Generative Language API has not been used in project 1. Enable it for secret."
    embedder = google(lambda _: httpx2.Response(403, json={"error": {"message": message}}))
    with pytest.raises(LastingError, match=r"KEY and restart cocode\. Gen.* for \.\.\.\."):
        await embedder.documents(["a"])


async def test_a_rejected_key_stops_everything_at_once():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx2.Response(400, json={"error": {"details": [{"reason": "API_KEY_INVALID"}]}})

    embedder = google(handler)
    for _ in range(5):
        with pytest.raises(CocodeError, match="Google rejected the API key. Correct GOOGLE_API"):
            await embedder.documents(["a", "b"])
    assert len(calls) == 1


async def test_an_empty_account_is_not_retried(no_waiting):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx2.Response(429, json={"error": {"type": "insufficient_quota"}})

    embedder = Embedder(PROVIDERS["openai"], "secret", client=client_for(handler))
    with pytest.raises(CocodeError, match="OPENAI_API_KEY has no credit left"):
        await embedder.documents(["a", "b"])
    assert len(calls) == 1 and not no_waiting


async def test_a_question_does_not_wait_long(no_waiting):
    limited = google(lambda _: httpx2.Response(429, headers={"retry-after": "60"}))
    with pytest.raises(CocodeError, match="rate limit"):
        await limited.query("anything")
    assert len(no_waiting) == 1 and no_waiting[0] < 3


async def test_a_failed_question_does_not_stop_an_index_in_progress():
    replies = [httpx2.Response(429), httpx2.Response(429)]
    embedder = google(lambda request: replies.pop() if replies else google_reply(request))
    with pytest.raises(CocodeError, match="rate limit"):
        await embedder.query("anything")
    assert numbers((await embedder.documents(["abc"]))[0])[0] == 3


async def test_a_connection_that_went_stale_costs_no_wait(no_waiting):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx2.ReadError("connection reset by peer")
        return google_reply(request)

    assert numbers(await google(handler).query("anything"))
    assert len(calls) == 2 and no_waiting == []


async def test_an_outage_never_switches_provider():
    """0.1 fell back to OpenAI after one timeout, then compared vectors of different models."""
    hosts = set()

    def handler(request):
        hosts.add(request.url.host)
        raise httpx2.ConnectTimeout("no route")

    with pytest.raises(CocodeError, match="Could not reach Google"):
        await google(handler).query("anything")
    assert hosts == {"generativelanguage.googleapis.com"}


def test_configuration_errors(monkeypatch):
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(CocodeError, match="Set GOOGLE_API_KEY or GEMINI_API_KEY"):
        Embedder.from_settings(Settings())
    with pytest.raises(CocodeError, match="'jina', which is not supported. Use one of: google"):
        Embedder.from_settings(Settings(embedding_provider="jina"))
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert Embedder.from_settings(Settings()).identity == "google:gemini-embedding-2:768"


async def test_every_text_is_sent_once(pool, embedder):
    cache = VectorCache(pool, embedder)
    texts = ["def a(): pass", "def b(): pass", "def a(): pass"]
    first = await cache.ensure(texts)
    assert embedder.sent == ["def a(): pass", "def b(): pass"]
    second = await cache.ensure([*texts, "def c(): pass"])
    assert embedder.sent[2:] == ["def c(): pass"]
    assert second[:3] == first and len(set(second)) == 3
    for text, key in zip([*texts, "def c(): pass"], second, strict=True):
        stored = await pool.fetchval(
            "SELECT embedding FROM cocode.embedding_cache WHERE key = $1", key
        )
        assert stored == await embedder.query(text)


async def test_cache_with_simultaneous_requests(pool, embedder):
    cache = VectorCache(pool, embedder)
    results = await asyncio.gather(*(cache.ensure(["same text"]) for _ in range(8)))
    assert len(results) == 8
    assert await pool.fetchval("SELECT count(*) FROM cocode.embedding_cache") == 1


async def test_vectors_that_were_paid_for_are_kept(pool, embedder):
    """If one of several requests fails, the others still count."""
    embedder.refuse = "bad"
    texts = [f"text {n}" for n in range(250)] + ["bad"]
    with pytest.raises(CocodeError, match="refuses a text"):
        await VectorCache(pool, embedder).ensure(texts)
    assert await pool.fetchval("SELECT count(*) FROM cocode.embedding_cache") == 200


async def test_sessions_with_the_same_code_do_not_deadlock(pool, embedder):
    """As when two worktrees of one project are indexed at the same time."""
    await pool.execute(
        """
        CREATE FUNCTION dawdle() RETURNS trigger LANGUAGE plpgsql AS
        $$ BEGIN PERFORM pg_sleep(0.002); RETURN NEW; END $$;
        CREATE TRIGGER dawdle BEFORE INSERT OR UPDATE ON cocode.embedding_cache
        FOR EACH ROW EXECUTE FUNCTION dawdle();
        """
    )
    texts = [f"text {n}" for n in range(60)]
    for _ in range(2):  # first the vectors are new, then they only have to be marked as used
        both = (VectorCache(pool, embedder).ensure(order) for order in (texts, texts[::-1]))
        assert [len(keys) for keys in await asyncio.gather(*both)] == [60, 60]
        await pool.execute("UPDATE cocode.embedding_cache SET used_on = used_on - 1")
