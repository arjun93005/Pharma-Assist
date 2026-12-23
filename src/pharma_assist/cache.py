"""Answer cache: exact matches first, then questions that mean the same thing."""

import hashlib
import json
import logging
import re
import time
from collections import OrderedDict
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)

# Words that reverse a question while leaving its embedding almost unchanged.
_CRITICAL_WORDS = frozenset(
    {
        *("not", "no", "never", "without", "except", "with", "first", "last", "start", "stop"),
        *("below", "above", "before", "after", "minimum", "maximum", "min", "max"),
    }
)


class CacheStore(Protocol):
    async def get(self, key: str) -> str | None: ...
    async def set(self, key: str, value: str, ttl_s: int) -> None: ...
    async def values(self, prefix: str) -> list[str]: ...


class MemoryStore:
    """Least-recently-used store for a single process."""

    def __init__(self, max_items: int = 500) -> None:
        self._items: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._max_items = max_items

    async def get(self, key: str) -> str | None:
        expires, value = self._items.get(key, (0.0, ""))
        if expires < time.monotonic():
            self._items.pop(key, None)
            return None
        self._items.move_to_end(key)
        return value

    async def set(self, key: str, value: str, ttl_s: int) -> None:
        self._items[key] = (time.monotonic() + ttl_s, value)
        self._items.move_to_end(key)
        while len(self._items) > self._max_items:
            self._items.popitem(last=False)

    async def values(self, prefix: str) -> list[str]:
        now = time.monotonic()
        return [v for k, (exp, v) in self._items.items() if k.startswith(prefix) and exp >= now]


class RedisStore:
    """Shared store, so several copies of the API reuse each other's answers."""

    def __init__(self, client: Any) -> None:
        self._client = client

    async def get(self, key: str) -> str | None:
        return await self._client.get(key)

    async def set(self, key: str, value: str, ttl_s: int) -> None:
        await self._client.set(key, value, ex=ttl_s)

    async def values(self, prefix: str) -> list[str]:
        keys = [key async for key in self._client.scan_iter(match=f"{prefix}*", count=200)]
        return [v for v in await self._client.mget(keys) if v] if keys else []


def critical_terms(question: str, names: frozenset[str]) -> frozenset[str]:
    """Terms that must match exactly before a cached answer is reused.

    "Maximum dose of Velortin" and "maximum dose of Corvantel" have very similar embeddings.
    Serving one answer for the other would be dangerous, so similarity alone is not enough.
    """
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?", question.lower())
    return frozenset(w for w in words if w[0].isdigit() or w in names or w in _CRITICAL_WORDS)


class AnswerCache:
    """A cache failure never fails a request: it is logged and treated as a miss."""

    def __init__(self, store: CacheStore, ttl_s: int, threshold: float) -> None:
        self._store = store
        self._ttl_s = ttl_s
        self._threshold = threshold

    @staticmethod
    def _key(namespace: str, question: str) -> str:
        normalised = " ".join(question.lower().split()).rstrip("?!. ")
        return f"{namespace}:{hashlib.sha256(normalised.encode()).hexdigest()}"

    async def get_exact(self, namespace: str, question: str) -> dict[str, Any] | None:
        try:
            entry = await self._store.get(self._key(namespace, question))
            return json.loads(entry)["answer"] if entry else None
        except Exception:
            logger.warning("Cache read failed", exc_info=True)
            return None

    async def get_similar(
        self, namespace: str, vector: list[float], terms: frozenset[str]
    ) -> dict[str, Any] | None:
        try:
            entries = [json.loads(value) for value in await self._store.values(f"{namespace}:")]
        except Exception:
            logger.warning("Cache read failed", exc_info=True)
            return None
        entries = [entry for entry in entries if frozenset(entry["terms"]) == terms]
        if not entries:
            return None
        matrix, query = np.array([entry["vector"] for entry in entries]), np.array(vector)
        norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
        scores = matrix @ query / np.maximum(norms, 1e-12)
        best = int(scores.argmax())
        return entries[best]["answer"] if scores[best] >= self._threshold else None

    async def set(
        self,
        namespace: str,
        question: str,
        vector: list[float],
        terms: frozenset[str],
        answer: dict[str, Any],
    ) -> None:
        entry = json.dumps({"vector": vector, "terms": sorted(terms), "answer": answer})
        try:
            await self._store.set(self._key(namespace, question), entry, self._ttl_s)
        except Exception:
            logger.warning("Cache write failed", exc_info=True)
