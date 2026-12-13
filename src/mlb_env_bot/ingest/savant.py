"""Baseball Savant Statcast ingest.

Savant is the source for everything GUMBO does not carry: the expected-stat
models, barrel classification, fielding alignment, run and win expectancy,
and bat tracking.

Three constraints from CLAUDE.md shape this adapter:

  * **30,000 rows per query.** A full slate is about 5,000 pitches, so a
    single day is comfortably inside it, but a response close to the cap is
    silently truncated -- there is no error, just missing pitches. Every
    response is checked against the cap and refuses to be archived if it is
    near it.
  * **Rate limit 1 req/s**, half the MLB Stats API's.
  * **Dtypes are inconsistent**, so nothing is inferred. See
    parse/statcast_schema.py.

Responses are archived as gzipped CSV exactly as received (rule 6).
"""

import gzip
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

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

BASE_URL = "https://baseballsavant.mlb.com/statcast_search/csv"
SOURCE = "baseball_savant"
DATASET = "statcast"

ROW_CAP = 30_000
"""Savant's hard row cap per query.

A response at the cap has been truncated, and nothing in it says so. The
missing pitches would simply never appear, which is worse than an error.
"""

CAP_WARNING_FRACTION = 0.9
"""Refuse to archive a response this close to the cap.

Below this a day is safely complete. Above it, the day must be split further
before it can be trusted, and archiving it would put a silently truncated file
into an immutable store.
"""


@dataclass(frozen=True, slots=True)
class DayResult:
    """Outcome of fetching one day.

    Attributes:
        day: Calendar date.
        rows: Data rows in the response, excluding the header.
        cached: True when an archived copy was reused.
        fetched: True when a request was issued.
        truncated: True when the response was at or near the row cap and was
            therefore not archived.
        bytes_stored: Compressed size written.
    """

    day: date
    rows: int
    cached: bool
    fetched: bool
    truncated: bool
    bytes_stored: int


@dataclass(frozen=True, slots=True)
class BackfillSummary:
    """Totals for a Statcast backfill run."""

    days: int
    fetched: int
    cached: int
    truncated: int
    rows: int
    bytes_stored: int

    def describe(self) -> str:
        """One-line human summary."""
        tail = f", {self.truncated} TRUNCATED" if self.truncated else ""
        return (
            f"{self.days} days: {self.fetched} fetched, {self.cached} cached, "
            f"{self.rows:,} rows, {self.bytes_stored / 1e6:.1f} MB{tail}"
        )


def count_data_rows(body: bytes) -> int:
    """Count CSV data rows without parsing the whole file.

    Counts newlines rather than running the CSV through pandas, because this
    is called on every response purely to check the row cap.
    """
    text = body.decode("utf-8", errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]
    return max(0, len(lines) - 1)


class SavantIngest:
    """Rate-limited reader for the Statcast search export."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        """Build the adapter.

        Args:
            settings: Settings override.
            client: Injected HTTP client. Tests pass a mock transport so the
                suite never reaches the network.
        """
        self.settings = settings or get_settings()
        self.limiter = RateLimiter(
            requests_per_second=self.settings.baseball_savant_rps, name=SOURCE
        )
        self.archive = RawArchive(SOURCE, self.settings, suffix=".csv")
        self._client = client or httpx.Client(
            timeout=180.0,
            headers={"Accept": "text/csv"},
            follow_redirects=True,
        )
        self._owns_client = client is None

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        reraise=True,
    )
    def _get_day(self, day: date, season: int) -> bytes:
        """Issue one rate-limited request for a single day."""
        self.limiter.acquire()
        params = {
            "all": "true",
            "type": "details",
            "game_date_gt": day.isoformat(),
            "game_date_lt": day.isoformat(),
            "hfSea": f"{season}|",
            "player_type": "pitcher",
        }
        response = self._client.get(BASE_URL, params=params)
        response.raise_for_status()
        return response.content

    def fetch_day(
        self, day: date, season: int | None = None, *, refresh: bool = False
    ) -> DayResult:
        """Fetch and archive one day of Statcast.

        Args:
            day: Calendar date.
            season: Season filter, defaulting to the day's year.
            refresh: Refetch even if archived.

        Returns:
            What happened. A response at or near the row cap is reported with
            ``truncated=True`` and is NOT archived, because a truncated file in
            an immutable store is a silent, permanent hole in the data.
        """
        key = day.isoformat()
        partition = str(day.year)

        if not refresh and self.archive.exists(DATASET, key, partition):
            body = self.archive.read(DATASET, key, partition)
            return DayResult(day, count_data_rows(body), True, False, False, 0)

        body = self._get_day(day, season or day.year)
        rows = count_data_rows(body)

        if rows >= ROW_CAP * CAP_WARNING_FRACTION:
            log.error(
                "savant_response_near_row_cap",
                day=key,
                rows=rows,
                cap=ROW_CAP,
                detail="not archived; split the query further",
            )
            return DayResult(day, rows, False, True, True, 0)

        record = self.archive.write(DATASET, key, body, partition, overwrite=refresh)
        return DayResult(day, rows, record.already_present, True, False, record.bytes_written)

    def backfill(
        self,
        days: Iterable[date],
        season: int | None = None,
        *,
        refresh: bool = False,
        on_progress: object = None,
    ) -> BackfillSummary:
        """Fetch a range of days.

        Args:
            days: Dates to fetch.
            season: Season filter.
            refresh: Refetch archived days.
            on_progress: Optional callable taking each :class:`DayResult`.

        Returns:
            Run totals.
        """
        count = fetched = cached = truncated = rows = stored = 0
        for day in days:
            count += 1
            result = self.fetch_day(day, season, refresh=refresh)
            fetched += int(result.fetched and not result.truncated)
            cached += int(result.cached)
            truncated += int(result.truncated)
            rows += result.rows
            stored += result.bytes_stored
            if callable(on_progress):
                on_progress(result)

        summary = BackfillSummary(count, fetched, cached, truncated, rows, stored)
        log.info("savant_backfill_complete", **asdict(summary))
        return summary

    def read_archived(self, day: date) -> bytes:
        """Read one archived day back as raw CSV bytes.

        Raises:
            FileNotFoundError: If the day was never archived.
        """
        return self.archive.read(DATASET, day.isoformat(), str(day.year))

    def iter_archived(self, season: int | None = None) -> Iterator[tuple[str, bytes]]:
        """Walk every archived day, yielding ``(date, csv_bytes)``."""
        root = self.settings.raw / SOURCE / DATASET
        if season is not None:
            root = root / str(season)
        if not root.exists():
            return

        for path in sorted(root.rglob("*.csv.gz")):
            try:
                yield path.name.split(".")[0], gzip.decompress(path.read_bytes())
            except OSError as exc:
                log.error("archived_statcast_unreadable", path=str(path), error=str(exc))

    def archived_days(self, season: int | None = None) -> list[str]:
        """Dates already archived, as ISO strings."""
        root = self.settings.raw / SOURCE / DATASET
        if season is not None:
            root = root / str(season)
        if not root.exists():
            return []
        return sorted(p.name.split(".")[0] for p in root.rglob("*.csv.gz"))

    def path_for(self, day: date) -> Path:
        """Where a day's response is archived."""
        return self.archive.path_for(DATASET, day.isoformat(), str(day.year))

    def close(self) -> None:
        """Close the HTTP client if this object created it."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "SavantIngest":
        """Enter a context manager."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close on exit."""
        self.close()
