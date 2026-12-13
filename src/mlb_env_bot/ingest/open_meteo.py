"""Open-Meteo weather ingest.

Two endpoints, same schema, and the difference between them is the whole
reason this module is careful:

``archive``
    What the weather actually was. Reanalysis, published after the fact.

``forecast``
    What the weather was *predicted* to be, as of before the game. Open-Meteo
    archives its own past forecasts, so this is recoverable years later.

CLAUDE.md: *use forecast data when backtesting pre-game predictions, not
observations.* Grading a pre-game prediction against the observation scores
the model on information it did not have, and the resulting accuracy is
fiction. The two really do differ -- at Coors Field on 2026-08-12 the archive
says 91.7°F with 3.4 mph from 049, the forecast said 89.5°F with 6.4 mph from
039 -- so the distinction is not academic.

Both are fetched, both are archived, and every row carries ``is_forecast`` so
nothing downstream can confuse them.

Historical weather is immutable, so an archived park-season is never refetched.
One request covers a whole season for one park, which makes a full backfill
about 70 requests at the 1 req/s ceiling.
"""

import gzip
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.ingest.base import RateLimiter, RawArchive
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

SOURCE = "open_meteo"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
FORECAST_FIRST_SEASON = 2018
"""The first season the historical forecast endpoint holds values for.

Measured, not documented: the endpoint accepts dates from 2016-01-01 and
refuses anything earlier with a 400, but every hour it returns before
2018-01-01 is null. A season before this one has observations and no forecast,
so it can train a batted-ball model and cannot back a pre-game flag.
"""
LIVE_URL = "https://api.open-meteo.com/v1/forecast"
"""The forecast for weather that has not happened yet.

Distinct from FORECAST_URL, which serves the forecast as it stood on a past
date -- that is what a backtest needs and it is useless for a game tomorrow.
This one is the only endpoint here that can answer about the future, and it is
the only one whose answer changes when you ask again, so a response is
archived under the date it was FETCHED rather than the season it describes.
"""

WeatherKind = Literal["archive", "forecast", "live"]

_ENDPOINTS: dict[str, str] = {
    "archive": ARCHIVE_URL,
    "forecast": FORECAST_URL,
    "live": LIVE_URL,
}

HOURLY_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "surface_pressure",
    "pressure_msl",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "precipitation",
    "cloud_cover",
)
"""Hourly fields requested from both endpoints.

``surface_pressure`` is the one that matters and the one that is easy to get
wrong. It is station pressure. ``pressure_msl`` is the sea-level-adjusted
figure, and at Coors Field the two differ by 160 hPa -- using the wrong one
overstates air density by about 19% and erases the elevation effect entirely.
Both are fetched so the mistake is visible rather than possible.
"""


WEIGHTED_CALLS_PER_HOUR = 4_500.0
"""The pace the archive endpoints are held to, in Open-Meteo's weighted calls.

The free tier allows 600 a minute, 5,000 an hour and 10,000 a day, and it counts
a request by its size: up to ten variables over two weeks is one call, and a
March-to-November season of the ten variables fetched here is about nineteen.
Pacing by count at one a second ran into the minute limit inside a minute. This
is the hourly ceiling with a margin; the daily one still bounds how many
seasons fit in a day.
"""


def request_weight(start: str, end: str, variables: int = len(HOURLY_VARIABLES)) -> float:
    """How many calls Open-Meteo counts one request as."""
    try:
        days = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
    except ValueError:
        return 1.0
    return max(1.0, variables / 10.0) * max(1.0, days / 14.0)


class _RetryableError(Exception):
    """Raised on a 5xx so tenacity retries, where a 4xx must not."""


class _RateLimitedError(_RetryableError):
    """A 429: the one client error that is worth repeating.

    The free tier caps requests per minute, weighted by size, and a whole
    season of hourly data is a heavy request. The reason it returns says to try
    again in a minute, so the retry waits that long rather than backing off
    from two seconds and spending its attempts inside the same minute.
    """


_EXPONENTIAL = wait_exponential(multiplier=2, min=2, max=60)


def _backoff(state: RetryCallState) -> float:
    """Sixty-five seconds after a 429; exponential from two after anything else."""
    outcome = state.outcome
    if outcome is not None and isinstance(outcome.exception(), _RateLimitedError):
        return 65.0
    return float(_EXPONENTIAL(state))


@dataclass(frozen=True, slots=True)
class WeatherFetch:
    """Outcome of fetching one park-season from one endpoint.

    Attributes:
        park_id: Park the request was for.
        season: Season fetched.
        kind: ``archive`` or ``forecast``.
        hours: Hourly records returned.
        cached: True when an archived copy was reused.
        fetched: True when a request was issued.
        bytes_stored: Compressed size written.
    """

    park_id: str
    season: int
    kind: WeatherKind
    hours: int
    cached: bool
    fetched: bool
    bytes_stored: int


@dataclass(frozen=True, slots=True)
class BackfillSummary:
    """Totals for a weather backfill run."""

    requests: int
    fetched: int
    cached: int
    skipped_no_coordinates: int
    hours: int
    bytes_stored: int

    def describe(self) -> str:
        """One-line human summary."""
        tail = (
            f", {self.skipped_no_coordinates} parks skipped for want of coordinates"
            if self.skipped_no_coordinates
            else ""
        )
        return (
            f"{self.requests} park-seasons: {self.fetched} fetched, "
            f"{self.cached} cached, {self.hours:,} hours, "
            f"{self.bytes_stored / 1e6:.1f} MB{tail}"
        )


class OpenMeteoIngest:
    """Rate-limited reader for the archive and historical-forecast endpoints."""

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
        self.limiter = RateLimiter(requests_per_second=self.settings.open_meteo_rps, name=SOURCE)
        self.budget = RateLimiter(
            requests_per_second=WEIGHTED_CALLS_PER_HOUR / 3600.0, name=f"{SOURCE}-weighted"
        )
        self.archive = RawArchive(SOURCE, self.settings)
        self._client = client or httpx.Client(
            timeout=120.0, headers={"Accept": "application/json"}, follow_redirects=True
        )
        self._owns_client = client is None

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, _RetryableError)),
        stop=stop_after_attempt(6),
        wait=_backoff,
        reraise=True,
    )
    def _request(
        self, kind: WeatherKind, latitude: float, longitude: float, start: str, end: str
    ) -> bytes:
        """Issue one rate-limited request.

        A 4xx is not retried. Open-Meteo answers a bad range with a 400 and a
        readable reason, and retrying it four times burns the rate limit before
        failing with the same message.

        Raises:
            httpx.HTTPStatusError: On a 4xx, after surfacing the reason.
            _RetryableError: On a 5xx, so tenacity backs off and tries again.
        """
        self.limiter.acquire()
        if kind != "live":
            self.budget.acquire(request_weight(start, end))
        response = self._client.get(
            _ENDPOINTS[kind],
            params={
                "latitude": f"{latitude:.6f}",
                "longitude": f"{longitude:.6f}",
                "start_date": start,
                "end_date": end,
                "hourly": ",".join(HOURLY_VARIABLES),
                "timezone": "UTC",
                "temperature_unit": "fahrenheit",
                "wind_speed_unit": "mph",
                "precipitation_unit": "mm",
            },
        )

        if response.status_code >= 500:
            raise _RetryableError(f"{response.status_code} from {kind}")
        if response.status_code == 429:
            log.warning(
                "open_meteo_rate_limited", kind=kind, reason=_error_reason(response.content)
            )
            raise _RateLimitedError(f"429 from {kind}")
        if response.status_code >= 400:
            log.error(
                "open_meteo_rejected",
                kind=kind,
                status=response.status_code,
                reason=_error_reason(response.content),
                start=start,
                end=end,
            )
        response.raise_for_status()
        return response.content

    def fetch_park_season(
        self,
        park_id: str,
        latitude: float,
        longitude: float,
        season: int,
        kind: WeatherKind,
        start: str,
        end: str,
        *,
        refresh: bool = False,
    ) -> WeatherFetch:
        """Fetch one park's whole season from one endpoint.

        Args:
            park_id: Park identifier, used as the archive key.
            latitude: Park latitude.
            longitude: Park longitude, positive east.
            season: Season year.
            kind: ``archive`` or ``forecast``.
            start: First date, ISO.
            end: Last date, ISO.
            refresh: Refetch even if archived. Historical weather is immutable,
                so this should almost never be needed.

        Returns:
            What happened.
        """
        partition = str(season)
        if kind == "live":
            key = f"{park_id}-{start}-to-{end}-asof-{datetime.now(UTC).date().isoformat()}"
        else:
            pieces = [] if refresh else self._archived_pieces(park_id, season, kind)
            hours = sum(n for _, _, n in pieces)
            clamped = clamp_end_date(end)
            filled = [v for _, v, _ in pieces if v is not None]
            if any(axis >= end for axis, _, _ in pieces) or (filled and max(filled) >= clamped):
                return WeatherFetch(park_id, season, kind, hours, True, False, 0)
            if filled:
                start = max(start, *filled)
            whole = not pieces and clamped >= end
            key = f"{park_id}-{season}" if whole else f"{park_id}-{season}-{start}-to-{clamped}"
            end = clamped
        body = self._request(kind, latitude, longitude, start, end)
        record = self.archive.write(kind, key, body, partition, overwrite=refresh)
        return WeatherFetch(
            park_id,
            season,
            kind,
            _count_hours(body),
            record.already_present,
            True,
            record.bytes_written,
        )

    def _archived_pieces(
        self, park_id: str, season: int, kind: WeatherKind
    ) -> list[tuple[str, str | None, int]]:
        """Every archived piece of one park-season: how far it reaches.

        A season fetched while it is still being played ends on the day it was
        fetched. Later runs top it up with a new piece covering only what is
        missing, under its own key, so nothing already archived is rewritten.

        Returns:
            ``(last date on the time axis, last date carrying a value, hours)``
            per piece. The two dates differ because the reanalysis lags by a
            few days and its newest hours arrive null; a top-up starts from
            the second so those hours are fetched again once they exist.
        """
        root = self.settings.raw / SOURCE / kind / str(season)
        out: list[tuple[str, str | None, int]] = []
        for path in root.glob(f"{park_id}-{season}*.json.gz"):
            if path.name.split("-", 1)[0] != park_id:
                continue
            try:
                body = gzip.decompress(path.read_bytes())
            except OSError:
                continue
            axis, filled = _coverage(body)
            if axis is not None:
                out.append((axis, filled, _count_hours(body)))
        return out

    def backfill(
        self,
        parks: Iterable[tuple[str, float | None, float | None]],
        season: int,
        start: str,
        end: str,
        *,
        kinds: tuple[WeatherKind, ...] = ("archive", "forecast"),
        refresh: bool = False,
        on_progress: object = None,
    ) -> BackfillSummary:
        """Fetch every park, from every endpoint asked for.

        A park with no sourced coordinates is skipped and counted, never
        fetched against a guessed location (CLAUDE.md rule 1). Those are the
        neutral sites, whose games then carry null weather rather than the
        weather of somewhere else.

        Args:
            parks: ``(park_id, latitude, longitude)`` triples.
            season: Season year.
            start: First date, ISO.
            end: Last date, ISO.
            kinds: Endpoints to fetch.
            refresh: Refetch archived park-seasons.
            on_progress: Optional callable taking each :class:`WeatherFetch`.

        Returns:
            Run totals.
        """
        requests = fetched = cached = skipped = hours = stored = 0

        for park_id, latitude, longitude in parks:
            if latitude is None or longitude is None:
                skipped += 1
                log.warning("weather_park_has_no_coordinates", park_id=park_id)
                continue
            for kind in kinds:
                requests += 1
                result = self.fetch_park_season(
                    park_id,
                    latitude,
                    longitude,
                    season,
                    kind,
                    start,
                    end,
                    refresh=refresh,
                )
                fetched += int(result.fetched)
                cached += int(result.cached)
                hours += result.hours
                stored += result.bytes_stored
                if callable(on_progress):
                    on_progress(result)

        summary = BackfillSummary(requests, fetched, cached, skipped, hours, stored)
        log.info("weather_backfill_complete", **asdict(summary))
        return summary

    def read_archived(self, park_id: str, season: int, kind: WeatherKind) -> dict[str, Any]:
        """Read one archived park-season back as parsed JSON.

        Raises:
            FileNotFoundError: If it was never archived.
        """
        raw = self.archive.read(kind, f"{park_id}-{season}", str(season))
        return json.loads(raw)  # type: ignore[no-any-return]

    def iter_archived(
        self, season: int | None = None, kind: WeatherKind = "archive"
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Walk archived park-seasons, yielding ``(park_id, payload)``.

        A park-season may be several pieces: the first fetch and the top-ups
        that followed it. They are yielded oldest first, so a parser keeping
        the last value for an hour keeps the most recent fetch of it. Park ids
        never contain a hyphen, so the id is everything before the first one.
        """
        root = self.settings.raw / SOURCE / kind
        if season is not None:
            root = root / str(season)
        if not root.exists():
            return

        for path in sorted(root.rglob("*.json.gz"), key=_piece_order):
            park_id = path.name.split("-", 1)[0]
            try:
                yield park_id, json.loads(gzip.decompress(path.read_bytes()))
            except (OSError, ValueError) as exc:
                log.error("archived_weather_unreadable", path=str(path), error=str(exc))

    def close(self) -> None:
        """Close the HTTP client if this object created it."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "OpenMeteoIngest":
        """Enter a context manager."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close on exit."""
        self.close()


def _coverage(body: bytes) -> tuple[str | None, str | None]:
    """The last date on a response's time axis, and the last carrying a value."""
    try:
        hourly = json.loads(body).get("hourly") or {}
    except ValueError:
        return None, None
    times = hourly.get("time") or []
    values = hourly.get("temperature_2m") or []
    if not times:
        return None, None
    filled = next(
        (
            str(stamp)[:10]
            for stamp, value in zip(reversed(times), reversed(values), strict=False)
            if value is not None
        ),
        None,
    )
    return str(times[-1])[:10], filled


def _piece_order(path: Path) -> tuple[str, int, str]:
    """Order archived pieces by park, then first fetch, then top-ups by date."""
    stem = path.name.split(".")[0]
    return (stem.split("-", 1)[0], len(stem), stem)


def clamp_end_date(end: str, today: date | None = None) -> str:
    """Trim a requested end date to what the archive can actually hold.

    A season's scheduled end runs past the last day the reanalysis covers, and
    asking for it returns a 400 for the whole request -- losing the months that
    were available along with the days that were not.

    Args:
        end: Requested last date, ISO.
        today: Override for testing.

    Returns:
        The earlier of the requested date and today.
    """
    limit = today or datetime.now(UTC).date()
    try:
        requested = date.fromisoformat(end)
    except ValueError:
        return end
    if requested <= limit:
        return end
    log.info("weather_end_date_clamped", requested=end, clamped=limit.isoformat())
    return limit.isoformat()


def _error_reason(body: bytes) -> str:
    """Pull Open-Meteo's own explanation out of an error response."""
    try:
        return str(json.loads(body).get("reason", ""))
    except ValueError:
        return body[:200].decode("utf-8", errors="replace")


def _count_hours(body: bytes) -> int:
    """Hourly records in a response, without fully parsing it twice."""
    try:
        payload = json.loads(body)
    except ValueError:
        return 0
    return len(((payload.get("hourly") or {}).get("time")) or [])
