"""One polite way to call public web APIs: cached, rate limited, retried, with clear errors."""

import asyncio
import json
import time
from functools import lru_cache
from typing import Any

import httpx

from pharma_assist.config import get_settings
from pharma_assist.disk_cache import DiskCache

ATTEMPTS = 3


class WebError(Exception):
    """The service failed. The message is safe to show to a model or a user."""


class NotFoundError(WebError):
    """The service works, but has nothing for this request."""


class WebClient:
    def __init__(
        self,
        name: str,
        requests_per_second: float,
        cache: DiskCache | None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._name = name
        self._interval = 1 / requests_per_second
        self._cache = cache
        self._transport = transport
        self._next_slot = 0.0

    async def _wait_for_slot(self) -> None:
        now = time.monotonic()
        slot = max(now, self._next_slot)
        self._next_slot = slot + self._interval
        await asyncio.sleep(slot - now)

    async def get(self, url: str, params: dict[str, Any]) -> str:
        # Access keys do not change the answer, so they are left out and never stored.
        public = {name: value for name, value in params.items() if name != "api_key"}
        key = DiskCache.key(url, public)
        cached = await asyncio.to_thread(self._cache.get, key) if self._cache else None
        if cached is None:
            cached = await self._fetch(url, params)
            if self._cache:
                await asyncio.to_thread(self._cache.set, key, cached)
        saved = json.loads(cached)
        if saved["status"] == 404:
            raise NotFoundError(f"{self._name} has no record for this.")
        return saved["body"]

    async def _fetch(self, url: str, params: dict[str, Any]) -> str:
        problem = ""
        for attempt in range(ATTEMPTS):
            if attempt:
                await asyncio.sleep(2**attempt)
            await self._wait_for_slot()
            try:
                async with httpx.AsyncClient(transport=self._transport, timeout=20) as client:
                    response = await client.get(url, params=params)
            except httpx.HTTPError as exc:
                problem = type(exc).__name__
                continue
            if response.is_success or response.status_code == 404:
                return json.dumps({"status": response.status_code, "body": response.text})
            problem = f"status {response.status_code}"
            if response.status_code != 429 and response.status_code < 500:
                break  # the request itself is wrong, so trying again would not help
        raise WebError(f"{self._name} is not available right now ({problem}).")


@lru_cache
def shared_cache() -> DiskCache:
    return DiskCache(get_settings().state_dir / "web_cache.db")
