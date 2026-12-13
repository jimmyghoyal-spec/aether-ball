"""Shared rate-limited reader for the MLB Stats API.

One place that knows how to issue a request to statsapi.mlb.com, so the
2 req/s ceiling in CLAUDE.md is enforced once rather than remembered three
times. The limiter is per-client, so a caller that wants parallel adapters
must share one client rather than making several.
"""

import json
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.ingest.base import RateLimiter, RawArchive
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

BASE_URL = "https://statsapi.mlb.com"
SOURCE = "mlb_stats_api"


def _is_retryable(exc: BaseException) -> bool:
    """Retry transport failures and 5xx, never a 4xx.

    A 404 for a game pk means the game does not exist, and retrying it four
    times just burns the rate limit before failing anyway.
    """
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500
    return False


class MLBStatsClient:
    """Rate-limited HTTP access plus the raw archive, shared by all adapters."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        """Build a client.

        Args:
            settings: Settings override.
            client: Injected HTTP client. Tests pass a mock transport so the
                suite never reaches the network.
        """
        self.settings = settings or get_settings()
        self.limiter = RateLimiter(requests_per_second=self.settings.mlb_stats_api_rps, name=SOURCE)
        self.archive = RawArchive(SOURCE, self.settings)
        self._client = client or httpx.Client(
            timeout=60.0,
            headers={"Accept": "application/json"},
            follow_redirects=True,
        )
        self._owns_client = client is None

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        reraise=True,
    )
    def _request(self, path: str, params: dict[str, str]) -> bytes:
        """Issue one rate-limited GET, retrying transport failures and 5xx."""
        self.limiter.acquire()
        url = f"{BASE_URL}{path}"
        response = self._client.get(url, params=params)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if not _is_retryable(exc):
                log.error("request_failed", url=url, status=response.status_code)
                raise
            raise
        return response.content

    def get(self, path: str, params: dict[str, str] | None = None) -> bytes:
        """Fetch a path and return the raw body."""
        return self._request(path, params or {})

    def get_json(self, path: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        """Fetch a path and parse it as JSON."""
        return json.loads(self.get(path, params))  # type: ignore[no-any-return]

    def close(self) -> None:
        """Close the HTTP client if this object created it."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "MLBStatsClient":
        """Enter a context manager."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close on exit."""
        self.close()
