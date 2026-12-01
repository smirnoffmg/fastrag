"""External source over the MediaWiki API: Wikipedia, RuWiki and other MediaWiki sites.

Only the user's question leaves the system; local fragments never do.
Responses are cached by query so that an evaluation run can be repeated
against a fixed snapshot.
"""

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import aiohttp

from fastrag.domain import Passage
from fastrag.sources.base import SourceUnavailable
from fastrag.sources.breaker import CircuitBreaker

RETRYABLE = {429, 500, 502, 503, 504}


class _Retryable(Exception):
    pass


class MediaWikiSource:
    def __init__(
        self,
        name: str,
        session: aiohttp.ClientSession,
        api_url: str,
        breaker: CircuitBreaker,
        *,
        user_agent: str,
        cache_dir: Path,
        timeout_s: float,
        retries: int,
        backoff_s: float,
        limit: int,
    ) -> None:
        self.name = name
        # Wikimedia rejects automated clients whose User-Agent has no contact (HTTP 403).
        self.user_agent = user_agent
        self.session = session
        self.api_url = api_url
        self.breaker = breaker
        self.cache_dir = cache_dir
        self.timeout = aiohttp.ClientTimeout(total=timeout_s)
        self.retries = retries
        self.backoff_s = backoff_s
        self.limit = limit

    def _cache_path(self, query: str) -> Path:
        key = hashlib.sha256(f"{self.api_url}\n{query}".encode()).hexdigest()
        return self.cache_dir / f"{key}.json"

    async def search(self, query: str, k: int) -> list[Passage]:
        cached = self._cache_path(query)
        if cached.exists():
            payload = json.loads(cached.read_text(encoding="utf-8"))
        else:
            payload = await self._fetch(query)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return self._passages(payload)[:k]

    async def _fetch(self, query: str) -> Any:
        if not self.breaker.allow():
            raise SourceUnavailable("circuit open")
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": str(self.limit),
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "exlimit": str(self.limit),
            "format": "json",
            "formatversion": "2",
        }
        delay = self.backoff_s
        for attempt in range(self.retries + 1):
            try:
                payload = await self._get(params)
            except (_Retryable, aiohttp.ClientError, TimeoutError) as e:
                timeout = isinstance(e, TimeoutError)
                if attempt == self.retries:
                    self.breaker.record_failure(timeout=timeout)
                    raise SourceUnavailable(f"{type(e).__name__}: {e}") from e
                await asyncio.sleep(delay)
                delay *= 2
                continue
            self.breaker.record_success()
            return payload
        raise AssertionError("unreachable")

    async def _get(self, params: dict[str, str]) -> Any:
        async with self.session.get(
            self.api_url,
            params=params,
            timeout=self.timeout,
            headers={"User-Agent": self.user_agent},
        ) as resp:
            if resp.status in RETRYABLE:
                raise _Retryable(f"HTTP {resp.status}")
            resp.raise_for_status()
            return await resp.json()

    def _passages(self, payload: Any) -> list[Passage]:
        pages = sorted(payload.get("query", {}).get("pages", []), key=lambda p: p.get("index", 0))
        base = self.api_url.removesuffix("/w/api.php")
        return [
            Passage(
                chunk_id=f"{self.name}:{p['pageid']}",
                doc_id=f"{self.name}:{p['pageid']}",
                title=p["title"],
                locator=f"{base}/wiki/{p['title'].replace(' ', '_')}",
                text=p.get("extract", ""),
                origin="external",
                score=0.0,
            )
            for p in pages
            if p.get("extract")
        ]
