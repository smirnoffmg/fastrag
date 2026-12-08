"""External source over the MediaWiki API: Wikipedia, RuWiki and other MediaWiki sites.

Only the user's question leaves the system; local fragments never do.
Responses are cached by query so that an evaluation run can be repeated
against a fixed snapshot.
"""

import asyncio
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import aiohttp

from fastrag.domain import Passage
from fastrag.sources.base import SourceUnavailable
from fastrag.sources.breaker import CircuitBreaker
from fastrag.sources.query import search_expression

RETRYABLE = {429, 500, 502, 503, 504}


class _Retryable(Exception):
    pass


class _Failed(Exception):
    """Not worth repeating: the same request would get the same answer."""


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
        terms = search_expression(query)
        cached = self._cache_path(terms)
        payload = self._read_cache(cached)
        if payload is None:
            payload = await self._fetch(terms)
            self._write_cache(cached, payload)
        return self._passages(payload)[:k]

    @staticmethod
    def _read_cache(path: Path) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except ValueError:
            path.unlink(missing_ok=True)
            return None

    def _write_cache(self, path: Path, payload: Any) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.cache_dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    async def _fetch(self, terms: str) -> Any:
        if not self.breaker.allow():
            raise SourceUnavailable("circuit open")
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": terms,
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
            except (_Failed, aiohttp.ClientResponseError, ValueError) as e:
                self.breaker.record_failure(timeout=False)
                raise SourceUnavailable(f"{type(e).__name__}: {e}") from e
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
            payload = await resp.json()
        # The API reports its errors (maxlag, ratelimited, bad parameters) in the
        # body of an HTTP 200 reply, under "error" or "errors".
        if not isinstance(payload, dict):
            raise _Failed(f"unexpected reply {payload!r:.200}")
        error = payload.get("error") or payload.get("errors")
        if error:
            raise _Failed(f"API error: {error!r:.200}")
        return payload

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
