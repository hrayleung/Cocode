"""Embedding providers behind one HTTP client, and a cache of vectors already paid for."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import random
import re
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import asyncpg
import httpx2

from .config import CocodeError, Settings, api_key, overruled_key
from .db import halfvec

# Attempts, seconds per attempt, longest wait in between. Indexing can sit out a rate limit. With a
# question somebody is waiting, and a search by words is still possible.
_PATIENCE_INDEXING = (6, 60, 60)
_PATIENCE_QUESTION = (2, 10, 2)
_ATTEMPTS_OFFLINE = 3
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}
_MAX_CONCURRENT = 4

# Seconds to keep an unused connection. A new one costs 0.2 s or more, and an agent usually asks
# its next question within this time. The library's default is 5
KEEP_ALIVE = httpx2.Limits(keepalive_expiry=120)


@dataclass(frozen=True)
class Provider:
    """How one company's embedding API is called."""

    label: str
    key_names: tuple[str, ...]
    model: str
    dimensions: int
    url: str
    header: str
    body: Callable[[str, int, list[str], bool], dict[str, Any]]
    vectors: Callable[[dict[str, Any]], list[list[float]]]
    max_items: int  # per request
    max_chars: int  # per request, a cautious stand-in for the token limit
    document: str = "{title}\n{text}"
    query: str = "{text}"


def _google_body(model: str, dimensions: int, texts: list[str], _query: bool) -> dict[str, Any]:
    # One request per text: several texts in one request come back as a single merged vector.
    return {
        "requests": [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": text}]},
                "outputDimensionality": dimensions,
            }
            for text in texts
        ]
    }


def _cohere_body(model: str, dimensions: int, texts: list[str], query: bool) -> dict[str, Any]:
    return {
        "model": model,
        "texts": texts,
        "input_type": "search_query" if query else "search_document",
        "embedding_types": ["float"],
        "output_dimension": dimensions,
    }


def _by_index(reply: dict[str, Any]) -> list[list[float]]:
    return [item["embedding"] for item in sorted(reply["data"], key=lambda item: item["index"])]


PROVIDERS = {
    "google": Provider(
        label="Google",
        key_names=("GOOGLE_API_KEY", "GEMINI_API_KEY"),
        model="gemini-embedding-2",
        dimensions=768,
        url="https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents",
        header="x-goog-api-key",
        body=_google_body,
        vectors=lambda reply: [item["values"] for item in reply["embeddings"]],
        max_items=100,
        max_chars=400_000,
        document="title: {title} | text: {text}",
        query="task: code retrieval | query: {text}",
    ),
    "mistral": Provider(
        label="Mistral",
        key_names=("MISTRAL_API_KEY",),
        model="codestral-embed",
        dimensions=1024,
        url="https://api.mistral.ai/v1/embeddings",
        header="Authorization",
        body=lambda model, dimensions, texts, _query: {
            "model": model,
            "input": texts,
            "output_dimension": dimensions,
        },
        vectors=_by_index,
        max_items=128,
        max_chars=40_000,
    ),
    "openai": Provider(
        label="OpenAI",
        key_names=("OPENAI_API_KEY",),
        model="text-embedding-3-large",
        dimensions=1024,
        url="https://api.openai.com/v1/embeddings",
        header="Authorization",
        body=lambda model, dimensions, texts, _query: {
            "model": model,
            "input": texts,
            "dimensions": dimensions,
        },
        vectors=_by_index,
        max_items=256,
        max_chars=600_000,
    ),
    "cohere": Provider(
        label="Cohere",
        key_names=("COHERE_API_KEY",),
        model="embed-v5.0-pro",
        dimensions=1024,
        url="https://api.cohere.com/v2/embed",
        header="Authorization",
        body=_cohere_body,
        vectors=lambda reply: reply["embeddings"]["float"],
        max_items=96,
        max_chars=300_000,
    ),
}


class LastingError(CocodeError):
    """An error that would repeat for every request, such as a rejected key."""


class Embedder:
    """Turns text into vectors with one provider and one model.

    It never falls back to another provider: vectors from different models cannot be compared,
    and a silent switch would return confident nonsense.
    """

    def __init__(
        self,
        provider: Provider,
        key: str,
        model: str = "",
        dimensions: int = 0,
        client: httpx2.AsyncClient | None = None,
    ) -> None:
        self._provider = provider
        self._model = model or provider.model
        self.dimensions = dimensions or provider.dimensions
        self.identity = f"{provider.label}:{self._model}:{self.dimensions}".lower()
        self._headers = {
            provider.header: f"Bearer {key}" if provider.header == "Authorization" else key
        }
        self._key = key
        self._client = client or httpx2.AsyncClient(limits=KEEP_ALIVE)
        self._slots = asyncio.Semaphore(_MAX_CONCURRENT)  # for indexing. Questions do not queue
        self._queries: OrderedDict[str, bytes] = OrderedDict()
        # Set while indexing by the first lasting error, so that the remaining files fail at once
        self.failure: CocodeError | None = None
        self.trouble = ""  # why a request is being repeated right now
        self._proven = False  # whether these settings have ever worked

    @classmethod
    def from_settings(cls, settings: Settings) -> Embedder:
        provider = PROVIDERS.get(settings.embedding_provider)
        if provider is None:
            raise CocodeError(
                f"EMBEDDING_PROVIDER is {settings.embedding_provider!r}, which is not supported. "
                f"Use one of: {', '.join(PROVIDERS)}."
            )
        key = api_key(*provider.key_names)
        if not key:
            raise CocodeError(
                f"No API key for {provider.label}. Set {' or '.join(provider.key_names)} in the "
                f"environment or in {settings.home / '.env'}, or choose another "
                f"EMBEDDING_PROVIDER.{overruled_key(*provider.key_names)}"
            )
        return cls(provider, key, settings.embedding_model, settings.embedding_dimensions)

    def document(self, title: str, text: str) -> str:
        """The exact text sent for a piece of code."""
        return self._provider.document.format(title=title, text=text)

    def begin(self, *, proven: bool) -> None:
        """Prepare for another round of indexing. proven: these settings have worked before."""
        self.failure = None
        self._proven = self._proven or proven

    def batches(self, texts: Sequence[str]) -> Iterator[list[str]]:
        """Split texts into groups that fit into one request each."""
        batch: list[str] = []
        size = 0
        for text in texts:
            full = len(batch) == self._provider.max_items
            if batch and (full or size + len(text) > self._provider.max_chars):
                yield batch
                batch, size = [], 0
            batch.append(text)
            size += len(text)
        if batch:
            yield batch

    async def documents(self, batch: Sequence[str]) -> list[bytes]:
        """Embed one batch of texts made by document(). Returns their vectors, in order.

        A plain CocodeError means that one of the texts is the problem.
        """
        if self.failure:
            raise self.failure
        try:
            vectors = await self._request(list(batch), query=False)
        except LastingError as error:
            self.failure = error
            raise
        except CocodeError:
            if not self._proven:
                await self._check_settings()
            raise
        self._proven = True
        return vectors

    async def _check_settings(self) -> None:
        """Find out whether a refusal is about the text, or would repeat for every text."""
        try:
            await self._request(["print('hello')"], query=False)
        except CocodeError as error:
            self.failure = LastingError(str(error))
            raise self.failure from error
        self._proven = True

    async def query(self, text: str) -> bytes:
        """Embed a question. Recent questions are remembered."""
        if text in self._queries:
            self._queries.move_to_end(text)
            return self._queries[text]
        (vector,) = await self._request([self._provider.query.format(text=text)], query=True)
        self._queries[text] = vector
        if len(self._queries) > 256:
            self._queries.popitem(last=False)
        return vector

    async def close(self) -> None:
        await self._client.aclose()

    async def _request(self, texts: list[str], *, query: bool) -> list[bytes]:
        body = self._provider.body(self._model, self.dimensions, texts, query)
        async with contextlib.nullcontext() if query else self._slots:
            reply = await self._post(body, _PATIENCE_QUESTION if query else _PATIENCE_INDEXING)
        if reply.status_code != 200:
            raise self._error(reply)
        vectors = self._provider.vectors(reply.json())
        sizes = {len(vector) for vector in vectors}
        if len(vectors) != len(texts) or sizes != {self.dimensions}:
            raise LastingError(
                f"{self._provider.label} returned {len(vectors)} vectors of {sizes} numbers for "
                f"{len(texts)} texts, instead of one of {self.dimensions} for each. Check "
                "EMBEDDING_MODEL and EMBEDDING_DIMENSIONS."
            )
        return [halfvec(vector) for vector in vectors]

    async def _post(self, body: dict[str, Any], patience: tuple[int, int, int]) -> httpx2.Response:
        url = self._provider.url.format(model=self._model)
        attempts, timeout, longest_wait = patience
        for attempt in range(1, attempts + 1):
            try:
                reply = await self._client.post(
                    url, headers=self._headers, json=body, timeout=timeout
                )
            except httpx2.TransportError as error:
                if attempt >= min(attempts, _ATTEMPTS_OFFLINE):
                    raise LastingError(
                        f"Could not reach {self._provider.label} ({type(error).__name__}). "
                        "Check the network connection."
                    ) from error
                self.trouble = f"{self._provider.label} cannot be reached"
                if attempt == 1:  # often just a connection that was not used for a while
                    continue
                wait = 0.0
            else:
                self.trouble = ""
                final = attempt == attempts or _is_out_of_credit(reply)
                if final or reply.status_code not in _RETRY_STATUS:
                    return reply
                wait = _requested_wait(reply)
                self.trouble = f"{self._provider.label} is overloaded or limits our requests"
            pause = min(longest_wait, wait or 2 ** (attempt - 1))
            await asyncio.sleep(pause + random.random() / 2)
        raise AssertionError("unreachable")

    def _error(self, reply: httpx2.Response) -> CocodeError:
        label = self._provider.label
        names = " or ".join(self._provider.key_names)
        text = reply.text.replace(self._key, "...")
        stated = re.search(r'"message":\s*"((?:[^"\\]|\\.)+)"', text)
        message = re.sub(r"\s+", " ", stated[1] if stated else text)[:300]
        if _is_key_error(reply):
            return LastingError(
                f"{label} rejected the API key. Correct {names} and restart cocode."
                f"{overruled_key(*self._provider.key_names)} {message}"
            )
        if _is_out_of_credit(reply):
            return LastingError(
                f"The {label} account behind {names} has no credit left. Add credit, or choose "
                f"another EMBEDDING_PROVIDER.{overruled_key(*self._provider.key_names)}"
            )
        if reply.status_code == 429:
            return LastingError(
                f"{label}'s rate limit or quota was reached. Files indexed so far are kept, so "
                f"asking again later continues from there. {message}"
            )
        if reply.status_code == 404:
            return LastingError(f"{label} has no model called {self._model!r}.")
        kind = LastingError if reply.status_code in _RETRY_STATUS else CocodeError
        return kind(f"{label} returned an error ({reply.status_code}): {message}")


def _is_key_error(reply: httpx2.Response) -> bool:
    # Google reports a bad key as a plain 400
    return reply.status_code in {401, 403} or "API_KEY_INVALID" in reply.text


def _is_out_of_credit(reply: httpx2.Response) -> bool:
    # OpenAI reports this with the status of a rate limit, but waiting does not help
    return reply.status_code == 402 or (
        reply.status_code == 429 and "insufficient_quota" in reply.text
    )


def _requested_wait(reply: httpx2.Response) -> float:
    """Seconds the provider asks us to wait, or 0."""
    header = reply.headers.get("retry-after", "")
    if re.fullmatch(r"\d+(\.\d+)?", header):
        return float(header)
    delay = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', reply.text)  # Google
    return float(delay[1]) if delay else 0.0


class VectorCache:
    """Vectors by model and text, shared by every index.

    Switching branches, adding a worktree or rebuilding an index asks for text that was embedded
    before. Those vectors come from here instead of the provider.
    """

    def __init__(self, pool: asyncpg.Pool, embedder: Embedder) -> None:
        self._pool = pool
        self._embedder = embedder

    def _key(self, text: str) -> bytes:
        return hashlib.sha256(f"{self._embedder.identity}\0{text}".encode()).digest()

    async def ensure(self, texts: Sequence[str]) -> list[bytes]:
        """Make sure that the cache has a vector for every text. Returns their keys."""
        keys = [self._key(text) for text in texts]
        missing = dict(zip(keys, texts, strict=True))
        rows = await self._pool.fetch(
            "SELECT key, used_on < current_date AS old FROM cocode.embedding_cache "
            "WHERE key = ANY($1::bytea[])",
            list(missing),
        )
        for row in rows:
            del missing[row["key"]]
        if old := [row["key"] for row in rows if row["old"]]:
            # Remember that they are in use. Rows that another session is marking are skipped
            await self._pool.execute(
                """
                UPDATE cocode.embedding_cache SET used_on = current_date WHERE key IN (
                    SELECT key FROM cocode.embedding_cache WHERE key = ANY($1::bytea[])
                    FOR UPDATE SKIP LOCKED
                )
                """,
                old,
            )
        names = {text: key for key, text in missing.items()}

        async def fetch(batch: list[str]) -> None:
            vectors = await self._embedder.documents(batch)
            fresh = zip((names[text] for text in batch), vectors, strict=True)
            # In sorted order, so that sessions adding the same texts cannot wait for each other
            await self._pool.execute(
                """
                INSERT INTO cocode.embedding_cache (key, embedding)
                SELECT * FROM unnest($1::bytea[], $2::halfvec[]) ON CONFLICT (key) DO NOTHING
                """,
                *map(list, zip(*sorted(fresh), strict=True)),
            )

        # Let every request finish and keep its vectors, even if another one fails
        batches = self._embedder.batches(list(names))
        results = await asyncio.gather(*map(fetch, batches), return_exceptions=True)
        if error := next((r for r in results if isinstance(r, BaseException)), None):
            raise error
        return keys
