"""MLB Stats API venue ingest -- the source for the stadium reference table.

Reads through the shared :class:`MLBStatsClient`, so the 2 req/s ceiling in
CLAUDE.md is enforced in one place rather than re-implemented per adapter.

The venues endpoint is the authoritative publisher of the one datum this
project cannot do without: ``location.azimuthAngle``, the compass bearing from
home plate toward centre field. Without it, every wind and solar feature in
docs/STATISTICS.md collapses to noise.

Two requests, both rate limited to the 2 req/s ceiling in CLAUDE.md:

    /api/v1/teams?sportId=1&season=YYYY    which venue each club plays in
    /api/v1/venues?sportId=1&hydrate=...   the venue records themselves

Responses land in data/raw/ verbatim and gzipped (CLAUDE.md rule 6). Parsing
is a separate step so a parser bug in month four is a reprocess, not a
re-scrape.
"""

import json
from dataclasses import dataclass
from typing import Any

import httpx

from mlb_env_bot.config import Settings
from mlb_env_bot.ingest.mlb_client import MLBStatsClient
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

VENUES_PATH = "/api/v1/venues"
TEAMS_PATH = "/api/v1/teams"

VENUE_HYDRATION = "location,fieldInfo,timezone"
"""Without this the venues endpoint returns names and ids only. The bearing,
elevation, coordinates, timezone and dimensions all arrive via hydration."""


@dataclass(frozen=True, slots=True)
class VenueFetch:
    """Result of one ingest run.

    Attributes:
        venues_key: Raw archive key for the venues response.
        teams_key: Raw archive key for the teams response.
        season: Season the team-to-venue mapping was taken for.
        from_cache: True when both responses were already archived and no
            request was issued.
    """

    venues_key: str
    teams_key: str
    season: int
    from_cache: bool


class MLBVenueClient:
    """Reader for the venue and team endpoints."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        """Build a client.

        Args:
            settings: Settings override.
            client: Injected HTTP client. Tests pass a mock transport so the
                suite never touches the network.
        """
        self._stats = MLBStatsClient(settings, client=client)
        self._settings = self._stats.settings
        self._archive = self._stats.archive

    def fetch(self, season: int, *, refresh: bool = False) -> VenueFetch:
        """Fetch and archive the venue and team records for a season.

        Venue geometry changes between seasons -- fences move, roofs are
        added, clubs relocate -- so the archive is keyed by season and a
        previous season's file is never reused for a new one.

        Args:
            season: Season to fetch the team-to-venue mapping for.
            refresh: Re-request even when both responses are already archived.
                Off by default, so a repeated run costs nothing.

        Returns:
            The fetch result.
        """
        venues_key = f"venues-{season}"
        teams_key = f"teams-{season}"
        partition = str(season)

        cached = self._archive.exists("venues", venues_key, partition) and self._archive.exists(
            "teams", teams_key, partition
        )
        if cached and not refresh:
            log.info("venues_cached", season=season)
            return VenueFetch(venues_key, teams_key, season, from_cache=True)

        teams_body = self._stats.get(TEAMS_PATH, {"sportId": "1", "season": str(season)})
        self._archive.write("teams", teams_key, teams_body, partition, overwrite=refresh)

        venues_body = self._stats.get(
            VENUES_PATH,
            {"sportId": "1", "season": str(season), "hydrate": VENUE_HYDRATION},
        )
        self._archive.write("venues", venues_key, venues_body, partition, overwrite=refresh)

        return VenueFetch(venues_key, teams_key, season, from_cache=False)

    def read_archived(self, season: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Read back the archived venue and team records for a season.

        Returns:
            ``(venues, teams)`` as parsed JSON lists.

        Raises:
            FileNotFoundError: If the season has not been fetched.
        """
        partition = str(season)
        venues_raw = self._archive.read("venues", f"venues-{season}", partition)
        teams_raw = self._archive.read("teams", f"teams-{season}", partition)
        venues: list[dict[str, Any]] = json.loads(venues_raw).get("venues", [])
        teams: list[dict[str, Any]] = json.loads(teams_raw).get("teams", [])
        return venues, teams

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._stats.close()

    def __enter__(self) -> "MLBVenueClient":
        """Enter a context manager."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close on exit."""
        self.close()
