"""Optional second opinion on the best results, from Cohere's reranker."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import httpx2

from .config import CocodeError, Settings, api_key
from .embeddings import KEEP_ALIVE

logger = logging.getLogger(__name__)

_URL = "https://api.cohere.com/v2/rerank"


class Reranker:
    def __init__(self, key: str, model: str, client: httpx2.AsyncClient | None = None) -> None:
        self._headers = {"Authorization": f"Bearer {key}"}
        self._model = model
        self._client = client or httpx2.AsyncClient(timeout=15, limits=KEEP_ALIVE)

    @classmethod
    def from_settings(cls, settings: Settings) -> Reranker | None:
        if not settings.rerank:
            return None
        key = api_key("COHERE_API_KEY")
        if not key:
            raise CocodeError("ENABLE_RERANKER is on, but COHERE_API_KEY is not set.")
        return cls(key, settings.rerank_model)

    async def scores(self, question: str, documents: Sequence[str]) -> list[float] | None:
        """Relevance of each document from 0 to 1, or None if the service is unavailable."""
        body = {"model": self._model, "query": question, "documents": list(documents)}
        try:
            reply = await self._client.post(_URL, headers=self._headers, json=body)
            reply.raise_for_status()
            found = {item["index"]: item["relevance_score"] for item in reply.json()["results"]}
        except (httpx2.HTTPError, KeyError, ValueError) as error:
            logger.warning("Reranking failed, keeping the original order: %s", error)
            return None
        return [found.get(index, 0.0) for index in range(len(documents))]

    async def close(self) -> None:
        await self._client.aclose()
